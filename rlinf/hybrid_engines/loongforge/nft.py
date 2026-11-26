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

"""NFT reference, EMA and checkpoint lifecycle on the LoongForge engine."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from loongforge.embodied.engine.engine import CheckpointValue
from omegaconf import DictConfig
from torch import nn

from rlinf.algorithms.diffusion.nft import nft_requires_ema, update_nft_ema
from rlinf.hybrid_engines.loongforge.training import build_role_policy
from rlinf.models.embodiment.loongforge.capabilities import get_policy_owner
from rlinf.scheduler.worker.worker import WorkerMeta


class LoongForgeNFTLifecycle(metaclass=WorkerMeta):
    rollout_model_state_dict: dict[str, torch.Tensor]
    reference_model: nn.Module | None

    def __init__(self, cfg: DictConfig) -> None:
        self.rollout_model_state_dict = {}
        self.reference_model = None
        super().__init__(cfg)

    def get_nft_num_steps(self) -> int:
        num_steps = self.get_policy_model().config.num_steps
        if not isinstance(num_steps, int) or num_steps <= 0:
            raise ValueError("NFT requires a positive model.config.num_steps.")
        return num_steps

    def init_rollout_model(self) -> None:
        self.reference_model = None
        self.rollout_model_state_dict = {}
        if nft_requires_ema(self.cfg.algorithm.get("nft_tau", 1.0)):
            restore_offload = self.is_weight_offloaded
            if restore_offload:
                self.load_param_and_grad(self.device)
            try:
                self.rollout_model_state_dict = {
                    name: tensor.detach().clone()
                    for name, tensor in self.get_model_state_dict(False, True).items()
                }
            finally:
                if restore_offload:
                    self.offload_param_and_grad()

    def get_rollout_state_dict(self) -> dict[str, torch.Tensor]:
        if self._get_current_nft_tau() < 1.0:
            return self.rollout_model_state_dict
        return super().get_rollout_state_dict()

    def soft_update_rollout_model(self) -> None:
        if self.rollout_model_state_dict:
            update_nft_ema(
                self.rollout_model_state_dict,
                self.get_model_state_dict(False, True),
                self._get_current_nft_tau(),
            )

    def offload_param_and_grad(self, offload_grad: bool = False) -> None:
        super().offload_param_and_grad(offload_grad)
        self.rollout_model_state_dict = {
            name: tensor.to("cpu")
            for name, tensor in self.rollout_model_state_dict.items()
        }

    def load_param_and_grad(
        self, device_id: int | torch.device, load_grad: bool = False
    ) -> None:
        super().load_param_and_grad(device_id, load_grad)
        self.rollout_model_state_dict = {
            name: tensor.to(self.device)
            for name, tensor in self.rollout_model_state_dict.items()
        }

    @contextmanager
    def nft_reference_context(self) -> Iterator[nn.Module]:
        """Prepare the NFT reference and restore the training model's residency."""
        tau = self._get_current_nft_tau()
        restore_training_model = False
        try:
            if tau >= 1.0:
                reference_model = self.model
            else:
                restore_training_model = not self.is_weight_offloaded
                if restore_training_model:
                    self.offload_param_and_grad()
                if self.reference_model is None:
                    policy = build_role_policy(
                        self.cfg.actor.reference_model, self.engine.compute_dtype
                    )
                    get_policy_owner(policy).prepare_nft_reference_model()
                    policy.eval()
                    policy.requires_grad_(False)
                    self.reference_model = self.engine.prepare_inference_model(policy)
                reference_model = self.reference_model
            with self.engine.inference_context(reference_model):
                if tau < 1.0:
                    self.engine.load_weights(
                        self.rollout_model_state_dict, model=reference_model
                    )
                yield self.model if tau >= 1.0 else reference_model
        finally:
            if restore_training_model:
                self.load_param_and_grad(self.device)

    def get_algorithm_checkpoint_state(self) -> dict[str, CheckpointValue]:
        state = super().get_algorithm_checkpoint_state()
        state["nft_rollout_weights"] = {
            name: tensor.detach().cpu()
            for name, tensor in self.rollout_model_state_dict.items()
        }
        return state

    def restore_algorithm_checkpoint_state(
        self, state: dict[str, CheckpointValue]
    ) -> None:
        super().restore_algorithm_checkpoint_state(state)
        weights = state["nft_rollout_weights"]
        if not isinstance(weights, dict) or any(
            not isinstance(name, str) or not isinstance(tensor, torch.Tensor)
            for name, tensor in weights.items()
        ):
            raise ValueError("Checkpoint NFT rollout weights must be tensors.")
        if bool(weights) != nft_requires_ema(self.cfg.algorithm.get("nft_tau", 1.0)):
            raise ValueError(
                "Checkpoint NFT EMA state does not match the configured tau schedule."
            )
        expected_weights = self.get_model_state_dict(False, True)
        if weights and set(weights) != set(expected_weights):
            raise ValueError("Checkpoint NFT rollout weights do not match the policy.")
        self.rollout_model_state_dict = {}
        for name, tensor in weights.items():
            expected = expected_weights[name]
            if tensor.shape != expected.shape or tensor.dtype != expected.dtype:
                raise ValueError(
                    f"Checkpoint NFT weight {name!r} has an incompatible shape or dtype."
                )
            self.rollout_model_state_dict[name] = tensor.to(self.device)
