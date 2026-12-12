"""Optimize the selected residual adapter and checkpoint exact continuation state."""

import json
from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch

from paramimic.benchmark import run_benchmark
from paramimic.data.io import file_sha256
from paramimic.data.portable import PortableDataset
from paramimic.data.sampler import TaskBalancedSampler
from paramimic.geometry.skeleton import Skeleton
from paramimic.models.diffusion import ControlledDiffusion

from .metrics import StepTimer, TrainingMetricsAccumulator
from .run_store import RunStore, digest, restore_rng, rng_state, seed_everything

MOTION_TRAINING_SUBPACKAGES = (
    "backbones",
    "data",
    "geometry",
    "models",
    "tasks",
    "training",
)


def run(config):
    """Own the output directory for the lifetime of one training session."""
    with RunStore.open(config.output, config.resume) as (store, snapshot):
        train(config, store, snapshot)


def train(config, store, snapshot):
    """Construct assets first, then seed independent model and training random streams."""
    if int(config.threads) < 1:
        raise ValueError("threads must be positive")
    if (
        int(config.stage.batch_size) < 1
        or int(config.checkpoint_every) < 1
        or int(config.log_every) < 1
        or float(config.stage.clip) <= 0
    ):
        raise ValueError(
            "batch_size, checkpoint_every, log_every, and stage.clip must be positive"
        )
    torch.set_num_threads(config.threads)
    torch.backends.mha.set_fastpath_enabled(False)
    data = PortableDataset(config.data.roots, config.tasks)
    seed_everything(config.seed)
    bundle = instantiate(config.backbone)
    model = ControlledDiffusion(bundle, config.model).to(config.device)
    skeleton = Skeleton(config.data.assets.skeleton).to(config.device)
    objective = instantiate(config.loss)
    sampler = TaskBalancedSampler(data.groups, config.seed)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config.stage.learning_rate,
        weight_decay=config.stage.weight_decay,
    )
    scheduler = instantiate(
        config.scheduler, optimizer=optimizer, total_steps=config.stage.steps
    )
    window = TrainingMetricsAccumulator()
    timer = StepTimer(config.device)

    # Bind resume to data, model and optimizer settings without recording local asset paths.
    settings = {
        key: OmegaConf.to_container(config[key], resolve=True)
        for key in ("tasks", "model", "loss", "scheduler", "stage", "benchmark")
    }
    backbone_settings = OmegaConf.to_container(config.backbone, resolve=False)
    backbone_settings.pop("checkpoint", None)
    package = Path(__file__).resolve().parents[1]
    implementation = {
        str(path.relative_to(package)): file_sha256(path)
        for subpackage in MOTION_TRAINING_SUBPACKAGES
        for path in sorted((package / subpackage).rglob("*.py"))
    }
    settings.update(
        seed=config.seed,
        device=config.device,
        threads=config.threads,
        log_every=config.log_every,
        bundles=data.bundle_hashes,
        backbone_hash=model.backbone_sha256,
        backbone=backbone_settings,
        implementation=implementation,
    )
    contract = digest(settings)
    step = 0
    best_nmae = float("inf")
    seed_everything(config.seed)
    if snapshot is not None:
        if snapshot["contract"] != contract:
            raise ValueError("Training settings or assets differ from the checkpoint")
        model.load_adapter(snapshot["adapter"])
        optimizer.load_state_dict(snapshot["optimizer"])
        scheduler.load_state_dict(snapshot["scheduler"])
        sampler.load_state_dict(snapshot["sampler"])
        window.load_state_dict(snapshot["training_window"])
        step = snapshot["step"]
        best_nmae = snapshot["best_nmae"]
        restore_rng(snapshot["rng"])
    elif config.initial:
        model.load_adapter(
            torch.load(config.initial, map_location="cpu", weights_only=False)[
                "adapter"
            ]
        )

    store.restore_log(snapshot["metric_bytes"] if snapshot else 0)

    def checkpoint():
        state = dict(
            step=step,
            best_nmae=best_nmae,
            contract=contract,
            adapter=model.adapter_state(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            sampler=sampler.state_dict(),
            rng=rng_state(),
            training_window=window.state_dict(),
        )
        store.checkpoint(state)

    (store.directory / "settings.json").write_text(json.dumps(settings, indent=2))
    if not config.resume:
        checkpoint()
    stop = min(config.stage.steps, config.stop_after or config.stage.steps)
    while step < stop:
        timer.start()
        model.train()
        # The sampler chooses examples independently of random prompt and noise draws.
        batch = data.batch(sampler.batch(config.stage.batch_size), config.device)
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = objective(model, skeleton, batch)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), config.stage.clip, error_if_nonfinite=True
        )
        learning_rate = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        step += 1
        window.update(
            loss,
            metrics,
            batch,
            learning_rate,
            grad_norm,
            config.stage.clip,
            timer.elapsed(),
        )
        if step % config.log_every == 0 or step == config.stage.steps:
            entry = json.dumps(window.flush(step), allow_nan=False)
            store.log(entry)
            print(entry, flush=True)
        interval = config.stage.eval_every
        evaluate = interval > 0 and (step % interval == 0 or step == config.stage.steps)
        if evaluate:
            report = run_benchmark(
                model,
                skeleton,
                data.templates,
                config.tasks,
                config.benchmark,
                store.directory / "benchmark" / f"step_{step:06d}",
            )
            nmae = report["parameter_mean"]["nmae"]
            if nmae < best_nmae:
                best_nmae = nmae
                store.save(
                    "best.pt", dict(step=step, nmae=nmae, adapter=model.adapter_state())
                )
        if evaluate or step % config.checkpoint_every == 0 or step == stop:
            checkpoint()
