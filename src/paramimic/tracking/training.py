"""Train a dynamics model from MuJoCo replay and a tracker by differentiating its rollouts."""

from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from omegaconf import OmegaConf
import torch

from paramimic.g1 import TRACKED_BODY_NAMES
from paramimic.g1.geometry import G1Geometry, build_model

from .collection import ReplayCollector
from .environment import TrackingEnvironment, build_configuration, simulator_state
from .rewards import TrackingAnalyticHeads
from .supermimic.envs.sim_context import SimContext
from .supermimic.imagination.policy_trainer import PolicyTrainer, PolicyTrainerCfg
from .supermimic.kinematics.g1_fk import G1Kinematics
from .supermimic.policy.nets import Critic, CriticCfg, Policy, PolicyCfg
from .supermimic.training.schedule import cosine_lr
from .supermimic.world_model.heads import (
    add_anchor_noise,
    add_observation_noise,
    analytic_observation,
    anchor_relative_obs,
    flatten_history_term_major,
)
from .supermimic.world_model.wm_trainer import WMTrainerCfg, WorldModelTrainer
from .supermimic.world_model.world_model import WorldModel, WorldModelCfg


def cosine_schedule_progress(settings, *, environment_steps):
    """Progress toward the configured environment-step limit.

    Replay warmup delays optimization; it does not warm up the learning rate.
    """
    schedule = settings.lr_schedule
    if not math.isfinite(schedule.final_ratio) or not 0 <= schedule.final_ratio <= 1:
        raise ValueError("lr_schedule.final_ratio must be finite and in [0, 1]")
    if (
        not math.isfinite(schedule.decay_fraction)
        or not 0 < schedule.decay_fraction <= 1
    ):
        raise ValueError("lr_schedule.decay_fraction must be finite and in (0, 1]")
    if not math.isfinite(settings.steps) or settings.steps <= 0:
        raise ValueError("model_based.steps must be positive and finite")
    if not math.isfinite(environment_steps) or environment_steps < 0:
        raise ValueError("environment_steps must be nonnegative and finite")
    return min(environment_steps / settings.steps, 1.0)


def update_training_learning_rates(
    world_model_trainer,
    policy_trainer,
    settings,
    *,
    environment_steps,
):
    """Apply cosine rates before updates, preserving all three base LR ratios."""
    progress = cosine_schedule_progress(
        settings,
        environment_steps=environment_steps,
    )
    factor = cosine_lr(
        progress * settings.steps,
        settings.steps,
        1.0,
        settings.lr_schedule.final_ratio,
        settings.lr_schedule.decay_fraction,
    )
    world_model_lr = world_model_trainer.cfg.lr * factor
    actor_lr = policy_trainer.cfg.lr * factor
    critic_lr = policy_trainer.cfg.critic_lr * factor
    world_model_trainer.set_lr(world_model_lr)
    policy_trainer.set_lr(actor_lr, critic_lr=critic_lr)
    return {
        "world_model_lr": world_model_lr,
        "actor_lr": actor_lr,
        "critic_lr": critic_lr,
        "schedule_progress": progress,
    }


def train(config):
    settings = config.model_based
    steps = config.stop_after if config.stop_after is not None else settings.steps
    if (
        settings.warmup < 0
        or not settings.warmup < steps <= settings.steps
        or not 0 < settings.window < settings.replay_capacity
    ):
        raise ValueError(
            "Training steps must exceed warmup and replay capacity must exceed the window"
        )
    if (
        int(settings.update_every) < 1
        or int(settings.save_every) < 1
        or int(settings.log_every) < 1
    ):
        raise ValueError("update_every, save_every, and log_every must be positive")
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)
    torch.set_float32_matmul_precision("highest")

    model = build_model(config.robot.xml, config.robot.timestep)
    geometry = G1Geometry(model, require_root_first=True)
    environment = TrackingEnvironment(
        cfg=build_configuration(config), device=config.device
    )
    try:
        environment.reset()
        output = Path(config.output).expanduser()
        output.mkdir(parents=True, exist_ok=False)
        OmegaConf.save(config, output / "config.yaml", resolve=True)
        _fit(environment, geometry, config, steps, output)
    finally:
        environment.close()
    return output


def _fit(environment, geometry, config, steps, output):
    settings = config.model_based
    optimization = settings.optimization
    noise = config.environment.observation_noise
    robot = environment.scene["robot"]
    command = environment.command_manager.get_term("motion")
    library = command.library
    foot_geoms = environment.cfg.events["foot_friction"].params["asset_cfg"].geom_names
    context = SimContext(environment, foot_geoms, com_body_name="pelvis")
    replay = ReplayCollector(environment, context, settings.replay_capacity)

    heads = TrackingAnalyticHeads(
        G1Kinematics(geometry.model, environment.device),
        TRACKED_BODY_NAMES,
        "pelvis",
        "pelvis",
        robot.data.soft_joint_pos_limits[0].clone(),
        library.default_joint_pos,
        reward_options=OmegaConf.to_container(config.reward_extension, resolve=True),
    )
    world_model = WorldModel(
        WorldModelCfg(hidden=tuple(settings.world_model_hidden)),
        heads,
        environment.device,
    )
    policy_cfg = PolicyCfg(
        encoder_hidden=tuple(settings.policy_hidden),
        decoder_hidden=tuple(settings.policy_hidden),
        goal_dim=689,
    )
    policy = Policy(policy_cfg).to(environment.device)
    critic = Critic(
        CriticCfg(hidden=tuple(settings.critic_hidden)), pcfg=policy_cfg
    ).to(environment.device)
    world_model_trainer = WorldModelTrainer(
        world_model,
        library,
        WMTrainerCfg(
            window=settings.window,
            batches_per_update=settings.world_model_batches,
            batch_size=settings.world_model_batch_size,
            lr=optimization.world_model.lr,
            weight_decay=optimization.world_model.weight_decay,
            compile=settings.compile,
        ),
    )
    policy_trainer = PolicyTrainer(
        world_model,
        policy,
        critic,
        library,
        PolicyTrainerCfg(
            horizon=settings.horizon,
            batch_size=settings.policy_batch_size,
            critic_epochs=settings.critic_epochs,
            critic_minibatches=settings.critic_minibatches,
            lr=optimization.actor.lr,
            weight_decay=optimization.actor.weight_decay,
            critic_lr=optimization.critic.lr,
            critic_weight_decay=optimization.critic.weight_decay,
            obs_noise=noise,
            compile=settings.compile,
            anchor_obs=True,
        ),
    )

    def save(name, step):
        target = output / name
        temporary = target.with_suffix(".tmp")
        torch.save(
            dict(
                step=step,
                policy=policy.state_dict(),
                critic=critic.state_dict(),
                world_model=world_model.state_dict(),
                policy_cfg=asdict(policy_cfg),
                joint_names=geometry.joint_names,
                physics_timestep=float(config.robot.timestep),
            ),
            temporary,
        )
        temporary.replace(target)

    previous = torch.zeros(environment.num_envs, 29, device=environment.device)

    def observation():
        values = analytic_observation(
            simulator_state(environment),
            previous,
            context.read(),
            library.default_joint_pos,
        )
        return add_observation_noise(values, enabled=noise)

    history = observation()[None].repeat(policy_cfg.history, 1, 1)
    pelvis = library.root_index
    updates = 0
    started = time.monotonic()
    with (output / "metrics.jsonl").open("x") as stream:
        for step in range(1, steps + 1):
            with torch.no_grad():
                target = library.ref(command.time_steps)
                anchor = anchor_relative_obs(
                    robot.data.body_link_pos_w[:, pelvis]
                    - environment.scene.env_origins,
                    robot.data.body_link_quat_w[:, pelvis],
                    target.root_pos_w,
                    target.root_quat_w,
                )
                goal = torch.cat(
                    (
                        library.goal_window(command.time_steps, 10),
                        add_anchor_noise(anchor, enabled=noise),
                    ),
                    dim=-1,
                )
                clean_action = policy(flatten_history_term_major(history), goal)
                ended = replay.step(clean_action)
                previous.copy_(clean_action)
                previous[ended] = 0
                current = observation()
                history = torch.cat((history[1:], current[None]), dim=0)
                history[:, ended] = current[ended][None]

            if (
                step > settings.warmup
                and (step - 1) % settings.update_every == 0
                and replay.buffer.window_mask(settings.window).any()
            ):
                learning_rates = update_training_learning_rates(
                    world_model_trainer,
                    policy_trainer,
                    settings,
                    environment_steps=step,
                )
                model_metrics = world_model_trainer.update(replay.buffer)
                policy_metrics = policy_trainer.update(replay.buffer)
                updates += 1
                metrics = dict(
                    step=step,
                    updates=updates,
                    seconds=time.monotonic() - started,
                    world_model=model_metrics,
                    policy=policy_metrics,
                    learning_rates=learning_rates,
                )
                stream.write(json.dumps(metrics, allow_nan=False) + "\n")
                stream.flush()
                if updates == 1 or updates % settings.log_every == 0:
                    print(json.dumps(metrics), flush=True)
            if step % settings.save_every == 0:
                save(f"step_{step}.pt", step)
    if not updates:
        raise RuntimeError("No replay window was long enough for a training update")
    save("final.pt", steps)
    summary = dict(
        steps=steps, updates=updates, samples_by_task=command.sampling_report()
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
