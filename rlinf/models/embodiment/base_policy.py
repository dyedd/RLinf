# Copyright 2025 The RLinf Authors.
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

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Literal

import torch

TensorBatch = dict[str, torch.Tensor | dict[str, torch.Tensor] | list[str] | str | None]
PredictionKwargs = dict[str, bool | int | float | str]


class ForwardType(Enum):
    DEFAULT = "default"
    SFT = "sft"
    SAC = "sac"
    SAC_Q = "sac_q"
    CROSSQ = "crossq"
    CROSSQ_Q = "crossq_q"
    IQL_ACTOR = "iql_actor"
    IQL_CRITIC = "iql_critic"
    IQL_VALUE = "iql_value"
    NFT = "nft"
    ART = "art"
    SUPERMIMIC_WORLD_MODEL = "supermimic_world_model"
    SUPERMIMIC_ACTOR = "supermimic_actor"
    SUPERMIMIC_CRITIC = "supermimic_critic"
    REFL = "refl"


ForwardArgument = (
    torch.Tensor
    | TensorBatch
    | tuple[TensorBatch, torch.Tensor]
    | ForwardType
    | bool
    | int
    | float
    | str
    | None
)
ForwardResult = (
    torch.Tensor
    | dict[str, torch.Tensor | None]
    | tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor | None, TensorBatch | torch.Tensor | None]
)


class BasePolicy(ABC):
    """
    Base interface for all policies.

    Subclasses must implement:
        - forward
        - default_forward
        - predict_action_batch

    Optional overrides:
        - sft_forward
        - refl_forward
        - sac_forward
        - sac_q_forward
        - crossq_forward
        - crossq_q_forward
        - iql_forward
        - predict_value_batch
        - prepare_dagger_sft_batch
        - prepare_nft_reference_model

    Per-env I/O for heterogeneous runs:
        Models that configure per-env I/O under ``model.envs.<name>`` register a
        ``validate_env_cfg`` hook in :func:`rlinf.models.register_model` and
        accept ``env_name: str | None = None`` in ``predict_action_batch`` and
        their forward methods. Rollout and actor workers isolate batches per
        configured env and pass ``env_name`` automatically.
    """

    compile_block_types: tuple[type[torch.nn.Module], ...] = ()
    rollout_compile_block_types: tuple[type[torch.nn.Module], ...] = ()

    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs):
        if forward_type == ForwardType.DEFAULT:
            return self.default_forward(**kwargs)
        elif forward_type == ForwardType.REFL:
            return self.refl_forward(**kwargs)
        else:
            raise NotImplementedError

    def refl_forward(
        self,
        forward_inputs: dict[str, Any],
        xt_source: str = "rollout",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Return differentiable ``samples`` for a ReFL scorer.

        The model owns time units, state selection, noising, and sample decoding.

        Args:
            forward_inputs: Model-specific sampling conditions or explicit training inputs.
            xt_source: Select a trajectory state or a model-specific resample.
            **kwargs: Additional model-specific generation inputs.

        Returns:
            A dict containing ``samples``, with gradients to trainable policy
            parameters and the layout expected by the configured scorer. Models
            may also return ``forward_inputs`` with prepared scorer context;
            otherwise the scorer receives the original inputs.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support ReFL sample generation."
        )

    def sac_forward(self, **kwargs):
        raise NotImplementedError

    def sac_q_forward(self, **kwargs):
        raise NotImplementedError

    def crossq_forward(self, **kwargs):
        raise NotImplementedError

    def crossq_q_forward(self, **kwargs):
        raise NotImplementedError

    def iql_forward(self, **kwargs):
        raise NotImplementedError

    def prepare_dagger_sft_batch(self, batch):
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support DAgger SFT training."
        )

    def prepare_nft_reference_model(self) -> None:
        """Release state unused by NFT forward on a cached reference model."""

    def predict_action_kwargs(
        self, *, mode: str, default_kwargs: PredictionKwargs
    ) -> PredictionKwargs:
        """Return prediction options for this policy and rollout mode."""
        return default_kwargs

    @abstractmethod
    def default_forward(self, **kwargs): ...

    @abstractmethod
    def predict_action_batch(self, **kwargs): ...

    def supports_value_only_bootstrap(self) -> bool:
        """Return whether this policy instance can run ``predict_value_batch``."""
        return type(self).predict_value_batch is not BasePolicy.predict_value_batch

    def predict_value_batch(self, env_obs):
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support value-only bootstrap; "
            "set rollout.value_only_bootstrap=False."
        )

    def enable_torch_compile(
        self,
        mode: str = "max-autotune-no-cudagraphs",
    ) -> None:
        """Compile policy-selected rollout blocks without replacing the FSDP modules."""
        if not isinstance(self, torch.nn.Module) or not compile_policy_blocks(
            self, mode=mode, role="rollout"
        ):
            raise NotImplementedError(
                "torch compile is not supported for current policy, please set `enable_torch_compile=False` for now"
            )

    def capture_cuda_graph(self, train_batch_size: int, eval_batch_size: int):
        raise NotImplementedError(
            "cuda graph is not supported for current policy, please set `enable_cuda_graph=False` for now"
        )

    def release_cuda_graph(self):
        from rlinf.utils.cuda_graph import CUDAGraphManager

        if self.is_cuda_graph_enabled():
            self.cuda_graph_manager: CUDAGraphManager
            self.cuda_graph_manager.destroy()
            self.cuda_graph_manager = None

    def is_cuda_graph_enabled(self) -> bool:
        return (
            hasattr(self, "cuda_graph_manager") and self.cuda_graph_manager is not None
        )


def _resolve_compile_block_types(
    policy: BasePolicy,
    *,
    role: Literal["actor", "rollout"],
    block_types: tuple[type[torch.nn.Module], ...] | None,
) -> tuple[type[torch.nn.Module], ...]:
    if block_types is not None:
        return block_types
    if role == "rollout":
        if policy.rollout_compile_block_types:
            return policy.rollout_compile_block_types
        inner_policy = getattr(policy, "policy", None)
        inner_rollout_types = getattr(inner_policy, "rollout_compile_block_types", ())
        if inner_rollout_types:
            return tuple(inner_rollout_types)
    return policy.compile_block_types


def compile_policy_blocks(
    policy: torch.nn.Module,
    *,
    mode: str = "default",
    role: Literal["actor", "rollout"] = "actor",
    block_types: tuple[type[torch.nn.Module], ...] | None = None,
) -> bool:
    """Compile selected forwards in place, returning False for whole-model policies."""
    if not isinstance(policy, BasePolicy):
        return False
    if role not in ("actor", "rollout"):
        raise ValueError(f"Expected role 'actor' or 'rollout', got {role!r}.")
    selected_block_types = _resolve_compile_block_types(
        policy, role=role, block_types=block_types
    )
    if not selected_block_types:
        return False
    blocks = [
        module
        for module in policy.modules()
        if isinstance(module, selected_block_types)
    ]
    if not blocks:
        raise ValueError(f"No matching blocks to compile in {type(policy).__name__}.")
    # A shared forward can specialize per block and per train/eval batch shape.
    torch._dynamo.config.cache_size_limit = max(
        torch._dynamo.config.cache_size_limit, max(64, 4 * len(blocks))
    )
    for block in blocks:
        block.forward = torch.compile(block.forward, mode=mode, dynamic=False)
    return True
