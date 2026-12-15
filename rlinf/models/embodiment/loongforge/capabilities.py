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

"""Check algorithm requirements on the policy that owns model operations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

import torch
from loongforge.models.embodied.rl_interface import SupervisedRequest, TensorBatch
from omegaconf import DictConfig
from torch import nn

from rlinf.models.embodiment.base_policy import BasePolicy
from rlinf.models.embodiment.loongforge.policy import LoongForgePolicy

if TYPE_CHECKING:
    from loongforge.engines.torch.engine import ModelArgument


@runtime_checkable
class NativeNFTPolicy(Protocol):
    def nft_forward(
        self,
        forward_inputs: dict[str, ModelArgument],
        nft_inputs: dict[str, torch.Tensor],
        compute_values: bool = False,
    ) -> dict[str, torch.Tensor | None]: ...


@runtime_checkable
class LeRobotPolicy(Protocol):
    def prepare_lerobot_sft_batch(
        self, batch: dict[str, ModelArgument]
    ) -> TensorBatch | SupervisedRequest: ...


def get_policy_owner(model: nn.Module) -> nn.Module:
    """Return the policy inside an optional owned PEFT transport wrapper."""
    if isinstance(model, BasePolicy):
        return model
    from peft import PeftModel

    if isinstance(model, PeftModel):
        policy = model.get_base_model()
        if isinstance(policy, BasePolicy):
            return policy
    raise ValueError("The model builder must return an embodied BasePolicy.")


def validate_policy_capabilities(model: nn.Module, cfg: DictConfig) -> None:
    """Reject unavailable model operations before entering an algorithm loop."""
    policy = get_policy_owner(model)
    loss_type = cfg.algorithm.loss_type
    if isinstance(policy, LoongForgePolicy):
        capabilities = policy.rl_capabilities
        if capabilities.chunk_only:
            for field in ("logprob_type", "reward_type"):
                if cfg.algorithm.get(field, "chunk_level") != "chunk_level":
                    raise ValueError(
                        f"Action projection PPO requires {field}=chunk_level."
                    )
        if loss_type == "embodied_dagger":
            if not capabilities.supervised:
                raise ValueError(
                    "The selected policy does not support supervised DAgger training."
                )
        elif loss_type == "embodied_nft":
            if not capabilities.nft:
                raise ValueError("The selected policy does not support NFT training.")
        elif loss_type in {"embodied_sac", "rlt_ac", "rlt_td3"}:
            raise ValueError(
                "The selected LF model protocol does not declare a Q-function operation."
            )
        elif not capabilities.sample or not capabilities.replay:
            raise ValueError("The selected policy must support sampling and replay.")
        if cfg.algorithm.get("adv_type") == "gae" and not capabilities.values:
            raise ValueError("GAE requires a policy value head.")
        if (
            cfg.algorithm.get("entropy_bonus", 0.0) > 0
            or cfg.algorithm.get("log_entropy_metrics", False)
        ) and not capabilities.entropy:
            raise ValueError(
                "Entropy computation requires a policy entropy capability."
            )
    elif loss_type == "embodied_dagger":
        if type(policy).prepare_dagger_sft_batch is BasePolicy.prepare_dagger_sft_batch:
            raise ValueError(
                "The selected native policy does not provide DAgger preprocessing."
            )
    elif loss_type == "embodied_nft":
        if not isinstance(policy, NativeNFTPolicy):
            raise ValueError(
                "The selected native policy does not provide NFT velocity prediction."
            )
    elif loss_type in {"embodied_sac", "rlt_ac", "rlt_td3"}:
        if (
            type(policy).sac_forward is BasePolicy.sac_forward
            or type(policy).sac_q_forward is BasePolicy.sac_q_forward
        ):
            raise ValueError(
                "SAC and RLT require native action and Q-function operations."
            )
        if not any("q_head" in name for name, module in policy.named_modules()):
            raise ValueError("SAC and RLT require an initialized policy Q head.")
        if cfg.algorithm.get("q_head_type", "default") == "crossq" and (
            type(policy).crossq_forward is BasePolicy.crossq_forward
            or type(policy).crossq_q_forward is BasePolicy.crossq_q_forward
        ):
            raise ValueError(
                "CrossQ requires native joint action and Q-function operations."
            )
        if loss_type in {"rlt_ac", "rlt_td3"} and (
            cfg.algorithm.get("entropy_tuning", {}).get("alpha_type") != "fixed_alpha"
        ):
            raise ValueError(
                "RLT requires algorithm.entropy_tuning.alpha_type=fixed_alpha."
            )
    if (
        not isinstance(policy, LoongForgePolicy)
        and cfg.algorithm.get("adv_type") == "gae"
        and not any("value_head" in name for name, module in policy.named_modules())
    ):
        raise ValueError("GAE requires an initialized policy value head.")
    if cfg.actor.get("enable_sft_co_train", False) and isinstance(
        policy, LoongForgePolicy
    ):
        if not policy.rl_capabilities.supervised:
            raise ValueError("SFT co-training requires a policy supervised capability.")
    if loss_type == "embodied_dagger" and cfg.algorithm.get("dagger", {}).get(
        "online_lerobot", {}
    ).get("enabled", False):
        if isinstance(policy, LoongForgePolicy):
            if not policy.rl_capabilities.lerobot_supervised:
                raise ValueError(
                    "Online LeRobot DAgger requires a policy LeRobot supervised capability."
                )
        elif not isinstance(policy, LeRobotPolicy):
            raise ValueError(
                "Online LeRobot DAgger requires policy LeRobot preprocessing."
            )
