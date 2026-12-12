# Adapted from SuperMimic-Reproduced (https://github.com/CuboiLeo/SuperMimic-Reproduced, commit ba61053)
# Copyright (c) 2026 Yuxi Liu
# Licensed under the MIT License (see licenses/SuperMimic-Reproduced.txt).

"""World-model fitting on k-step replay windows (paper Eq. 1, Table A.5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from paramimic.tracking.supermimic.data.replay_buffer import ReplayBuffer, WindowBatch
from paramimic.tracking.supermimic.training.distributed import allreduce_grads
from paramimic.tracking.supermimic.world_model.heads import ReferenceFrame
from paramimic.tracking.supermimic.world_model.world_model import WorldModel

if TYPE_CHECKING:
    from paramimic.tracking.supermimic.envs.mdp.motion_library import (
        MotionLibraryProtocol,
    )


@dataclass
class WMTrainerCfg:
    window: int = 8
    batches_per_update: int = 10
    batch_size: int = 2048
    lr: float = 2e-4
    grad_clip: float = 1.0
    weight_decay: float = 0.0
    compile: str | None = "default"


class WorldModelTrainer:
    def __init__(self, wm: WorldModel, lib: MotionLibraryProtocol, cfg: WMTrainerCfg):
        self.wm = wm
        self.lib = lib
        self.cfg = cfg
        self.opt = torch.optim.Adam(
            wm.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        wm.enable_compile(cfg.compile)

    def set_lr(self, lr: float) -> None:
        for g in self.opt.param_groups:
            g["lr"] = lr

    def loss_on(self, w: WindowBatch):
        k, n = w.frame.shape
        # Only the root pose of the references is needed for the termination features.
        # Each label belongs to the state reached by its transition (t + 1).
        transition_frames = w.frame.reshape(-1)
        target_frames = torch.minimum(
            transition_frames + 1, self.lib.last_frame_of(transition_frames)
        )
        r = self.lib.ref(target_frames)
        refs = [
            ReferenceFrame(
                None,
                None,
                None,
                None,
                r.root_pos_w[j * n : (j + 1) * n],
                r.root_quat_w[j * n : (j + 1) * n],
            )
            for j in range(k)
        ]
        return self.wm.window_loss(w.states, w.a_exec, w.xi, w.done, refs)

    def update(self, buffer: ReplayBuffer) -> dict[str, float]:
        agg: dict[str, torch.Tensor] = {}
        for _ in range(self.cfg.batches_per_update):
            w = buffer.sample_windows(self.cfg.batch_size, self.cfg.window)
            loss, m = self.loss_on(w)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            allreduce_grads(self.wm)
            gn = torch.nn.utils.clip_grad_norm_(
                self.wm.parameters(), self.cfg.grad_clip
            )
            self.opt.step()
            m["loss"] = loss.detach()
            m["grad_norm"] = gn.detach()
            for k, v in m.items():
                agg[k] = agg.get(k, 0.0) + v
        # Single host sync per update (keeps the CPU queuing GPU work across minibatches).
        return {k: float(v) / self.cfg.batches_per_update for k, v in agg.items()}

    @torch.no_grad()
    def online_error(
        self, buffer: ReplayBuffer, n: int = 1024, k: int = 8
    ) -> torch.Tensor:
        """k-step open-loop error on (recent) replay windows; (k,) tensor."""
        w = buffer.sample_windows(n, k)
        return self.wm.rollout_error(w.states, w.a_exec, w.xi)
