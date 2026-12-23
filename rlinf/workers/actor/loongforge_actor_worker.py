# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Copyright 2026 The LoongForge Authors.
# SPDX-License-Identifier: Apache-2.0

"""Static RLinf algorithm workers backed by an independent LoongForge engine."""

from __future__ import annotations

import inspect
from typing import Protocol, runtime_checkable

import torch
from loongforge.engines.torch.distributed.checkpoint import CheckpointValue
from loongforge.engines.torch.runner import ModelArgument

from rlinf.hybrid_engines.loongforge.nft import LoongForgeNFTLifecycle
from rlinf.hybrid_engines.loongforge.rlt import LoongForgeRLTCheckpoint
from rlinf.hybrid_engines.loongforge.sac import LoongForgeSACLifecycle
from rlinf.hybrid_engines.loongforge.training import LoongForgeActorRuntime
from rlinf.hybrid_engines.weight_syncer.patch_syncer import PatchWeightSyncer
from rlinf.scheduler.worker.worker import Worker
from rlinf.workers.actor.async_fsdp_dagger_policy_worker import AsyncDAggerMethods
from rlinf.workers.actor.async_fsdp_sac_policy_worker import AsyncSACMethods
from rlinf.workers.actor.async_ppo_fsdp_worker import AsyncPPOMethods
from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedActorMethods
from rlinf.workers.actor.fsdp_actor_worker_pipeline import PipelineMethods
from rlinf.workers.actor.fsdp_dagger_policy_worker import DAggerMethods
from rlinf.workers.actor.fsdp_nft_policy_worker import NFTMethods
from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import (
    AsyncRLTACMethods,
    RLTACLossMixin,
    RLTACMethods,
    RLTACReplayMixin,
)
from rlinf.workers.actor.fsdp_rlt_td3_policy_worker import RLTTD3LossMixin
from rlinf.workers.actor.fsdp_sac_policy_worker import SACMethods


@runtime_checkable
class GlobalStepPolicy(Protocol):
    def set_global_step(self, global_step: int) -> None: ...


class LoongForgeEmbodiedActor(EmbodiedActorMethods, LoongForgeActorRuntime, Worker):
    def _syncer_filters_frozen_params(self) -> bool:
        return (
            isinstance(self.weight_syncer, PatchWeightSyncer)
            and self.weight_syncer.init_sync_enabled
            and self.weight_syncer.init_sync_prefixes is None
        )

    def get_rollout_state_dict(self) -> dict[str, torch.Tensor]:
        export_fn = self.engine.export_weights
        supports_trainable_only = (
            "trainable_only" in inspect.signature(export_fn).parameters
        )
        if supports_trainable_only and self._syncer_filters_frozen_params():
            return export_fn(cpu_offload=False, trainable_only=True)
        return export_fn(cpu_offload=False)

    def set_global_step(self, global_step: int) -> None:
        self.version = global_step
        policy = self.get_policy_model()
        if isinstance(policy, GlobalStepPolicy):
            policy.set_global_step(global_step)


class LoongForgeEmbodiedDaggerActor(DAggerMethods, LoongForgeEmbodiedActor):
    def forward_actor(self, batch: dict[str, ModelArgument]) -> torch.Tensor:
        return DAggerMethods.forward_actor(self, batch).mean()

    def get_dagger_forward_kwargs(self) -> dict[str, bool]:
        return {"use_action_chunk_loss": self.cfg.actor.model.model_type == "openpi"}

    def dagger_optimizer_step(self) -> torch.Tensor:
        gradient_norm, learning_rates = self.optimizer_step()
        self.step_scheduler()
        return torch.tensor(gradient_norm, device=self.device)

    def save_dagger_training_state(self, save_base_path: str, step: int) -> None:
        LoongForgeActorRuntime.save_checkpoint(self, save_base_path, step)

    def load_dagger_training_state(self, load_base_path: str) -> None:
        LoongForgeActorRuntime.load_checkpoint(self, load_base_path)

    def save_checkpoint(self, save_path: str, step: int = 0) -> None:
        with self.checkpoint_context():
            DAggerMethods.save_checkpoint(self, save_path, step)

    def get_algorithm_checkpoint_state(self) -> dict[str, CheckpointValue]:
        state = super().get_algorithm_checkpoint_state()
        state["update_step"] = self.update_step
        if self.enable_online_lerobot:
            state["data_epoch"] = self._data_epoch
            state["next_lerobot_archive_id"] = self._next_lerobot_archive_id
        return state

    def restore_algorithm_checkpoint_state(
        self, state: dict[str, CheckpointValue]
    ) -> None:
        super().restore_algorithm_checkpoint_state(state)
        update_step = state["update_step"]
        if not isinstance(update_step, int):
            raise ValueError("Checkpoint update_step must be an integer.")
        self.update_step = update_step
        if self.enable_online_lerobot:
            data_epoch = state["data_epoch"]
            archive_id = state["next_lerobot_archive_id"]
            if not isinstance(data_epoch, int) or not isinstance(archive_id, int):
                raise ValueError(
                    "Checkpoint LeRobot epoch and archive id must be integers."
                )
            self._data_epoch = data_epoch
            self._next_lerobot_archive_id = archive_id


class LoongForgeEmbodiedNFTActor(
    LoongForgeNFTLifecycle, NFTMethods, LoongForgeEmbodiedActor
):
    pass


class LoongForgeEmbodiedPipelineActor(PipelineMethods, LoongForgeEmbodiedActor):
    pass


class LoongForgeEmbodiedSACActor(
    LoongForgeSACLifecycle, SACMethods, LoongForgeEmbodiedActor
):
    pass


class LoongForgeEmbodiedRLTActor(
    LoongForgeRLTCheckpoint,
    RLTACMethods,
    RLTACLossMixin,
    RLTACReplayMixin,
    LoongForgeEmbodiedSACActor,
):
    pass


class LoongForgeEmbodiedTD3Actor(RLTTD3LossMixin, LoongForgeEmbodiedRLTActor):
    pass


class LoongForgeAsyncDaggerActor(AsyncDAggerMethods, LoongForgeEmbodiedDaggerActor):
    pass


class LoongForgeAsyncSACActor(AsyncSACMethods, LoongForgeEmbodiedSACActor):
    pass


class LoongForgeAsyncPPOActor(AsyncPPOMethods, LoongForgeEmbodiedActor):
    pass


class LoongForgeAsyncRLTActor(
    LoongForgeRLTCheckpoint,
    AsyncRLTACMethods,
    RLTACLossMixin,
    RLTACReplayMixin,
    LoongForgeAsyncSACActor,
):
    pass


class LoongForgeAsyncTD3Actor(RLTTD3LossMixin, LoongForgeAsyncRLTActor):
    pass
