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

"""Translate BasePolicy requests for registered LoongForge models."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeAlias

import numpy as np
import torch
from loongforge.engines.torch.utils.lora import (
    inject_lora_adapter,
    load_adapter_into_model,
)
from loongforge.models.embodied.registry import build_rl_model, resolve_model_recipe
from loongforge.models.embodied.rl.interface import (
    FP8Targets,
    ObservationBatch,
    PolicyMode,
    ReplayRequest,
    ReplayResult,
    RLCapabilities,
    RLModelConfig,
    RLPolicyMixin,
    SampleResult,
    SupervisedRequest,
    SupervisedResult,
    TensorBatch,
    VelocityRequest,
    VelocityResult,
)
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator
from torch import nn

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType

from . import get_recipes
from .action_policy import (
    ActionPolicy,
    EnvironmentObservation,
    LeRobotSupervisedBatch,
    PolicyRole,
)
from .builder import build_policy_module

if TYPE_CHECKING:
    from loongforge.data.embodied.dreamzero.builder import (
        DreamZeroPromptTokenizer,
        DreamZeroQ99Stats,
    )
    from loongforge.models.embodied.dreamzero.rl_readout import DreamZeroFlowRLReadout
    from loongforge.models.embodied.rl.readout import FlowRLReadout
    from peft import LoraConfig

PredictionKwargs: TypeAlias = dict[str, bool | int | float | str]
WireValue: TypeAlias = (
    torch.Tensor
    | np.ndarray
    | str
    | int
    | float
    | bool
    | None
    | list[str]
    | dict[str, torch.Tensor]
)
WireBatch: TypeAlias = dict[str, WireValue]
PolicyOutput: TypeAlias = dict[str, torch.Tensor | None] | torch.Tensor
GripperConvention: TypeAlias = Literal["environment", "open_fraction"]
NativeFamilyKind: TypeAlias = Literal["gr00t_n1_6", "gr00t_n1_7", "dreamzero", "other"]

__all__ = [
    "PolicyRole",
    "EnvironmentObservation",
    "LeRobotSupervisedBatch",
    "PolicyConfig",
    "resolve_lora_config",
    "LoongForgePolicy",
    "build_policy",
    "get_model",
]


class PolicyConfig(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    model_type: str
    """Prefixed RLinf model type or a legacy LoongForge policy name."""
    model_path: Path | None = None
    """Model-owned checkpoint path, if supplied separately from the recipe."""
    tokenizer_path: str | None = None
    """Tokenizer or base model path for constructors using training arguments."""
    dataset_statistics_path: str | None = None
    model_options: dict[str, JsonValue] = Field(default_factory=dict)
    """Explicit model configuration overrides."""
    role: PolicyRole
    """Actor trains; rollout, reference, and expert use frozen parameters."""
    device: str
    """Device used for initial model materialization."""
    action_dim: int | None = Field(default=None, gt=0)
    """Decoded environment action width."""
    num_action_chunks: int | None = Field(default=None, gt=0)
    """Action timesteps returned per prediction."""
    denoising_steps: int | None = Field(default=None, gt=0)
    """Optional override for the model's inference transition count."""
    embodiment_tag: str | None = None
    """LF embodiment registration for observation encoding and action decoding."""
    env_type: str
    """Environment action convention."""
    rl_head_config: dict[str, JsonValue] = Field(default_factory=dict)
    """Model-owned RL readout options."""
    is_lora: bool = False
    """Inject an adapter into the complete LF policy."""
    lora_rank: int = Field(default=8, gt=0)
    """Adapter rank for a newly initialized adapter."""
    lora_alpha: int | None = Field(default=None, gt=0)
    """Adapter scaling alpha; None uses the configured rank."""
    lora_dropout: float = Field(default=0.0, ge=0, lt=1)
    """Dropout probability for a newly initialized adapter."""
    lora_target_modules: list[str] | Literal["all-linear"] = "all-linear"
    """PEFT module selection for a newly initialized adapter."""
    lora_path: Path | None = None
    """Optional saved adapter configuration and weights."""
    expected_lora_target_modules: Literal["all-linear"] | None = None
    """Root-derived peer selector checked on the constructed policy before injection."""

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_selector(cls, fields: dict[str, object]) -> dict[str, object]:
        if "loongforge_model_type" in fields:
            if fields.get("model_type", "loongforge") != "loongforge":
                raise ValueError(
                    "Use model_type alone when selecting a LoongForge recipe"
                )
            fields = {**fields, "model_type": fields["loongforge_model_type"]}
        return fields


def resolve_lora_config(options: PolicyConfig) -> LoraConfig:
    """Resolve the adapter configuration used by the owned model builder."""
    from peft import LoraConfig

    if options.lora_path is None:
        configuration = LoraConfig(
            r=options.lora_rank,
            lora_alpha=options.lora_alpha or options.lora_rank,
            lora_dropout=options.lora_dropout,
            target_modules=options.lora_target_modules,
            init_lora_weights="gaussian",
        )
    else:
        configuration = LoraConfig.from_pretrained(str(options.lora_path))
    configuration.inference_mode = False
    return configuration


def _detect_native_family(policy: nn.Module) -> NativeFamilyKind:
    names = {base.__name__ for base in type(policy).__mro__}
    if "GrootN1d6Policy" in names:
        return "gr00t_n1_6"
    if "GrootN1d7Policy" in names:
        return "gr00t_n1_7"
    if "DreamZeroPolicy" in names:
        return "dreamzero"
    return "other"


class LoongForgePolicy(nn.Module, BasePolicy):
    def __init__(
        self,
        policy: nn.Module,
        *,
        env_type: str,
        role: PolicyRole,
        action_noise_scale: float = 0.0,
    ) -> None:
        super().__init__()
        self.policy = policy
        if isinstance(policy, RLPolicyMixin):
            self.compile_block_types: tuple[type[nn.Module], ...] = (
                policy.compile_block_types
            )
            self.rollout_compile_block_types: tuple[type[nn.Module], ...] = (
                policy.rollout_compile_block_types or policy.compile_block_types
            )
        self.env_type: str = env_type
        self.role: PolicyRole = role
        self.global_step: int = 0
        self.action_noise_scale: float = action_noise_scale
        self._native_family: NativeFamilyKind = _detect_native_family(policy)
        self._gripper_convention: GripperConvention = (
            "open_fraction"
            if self._native_family in ("gr00t_n1_6", "gr00t_n1_7")
            else "environment"
        )
        self._dreamzero_state_stats: DreamZeroQ99Stats | None = None
        self._dreamzero_action_stats: DreamZeroQ99Stats | None = None
        self._dreamzero_tokenizer_path: str = ""
        self._dreamzero_tokenizer: DreamZeroPromptTokenizer | None = None
        self._dreamzero_binarize_gripper: bool = True
        self._initialize_host_observation_adapter()

    def _initialize_host_observation_adapter(self) -> None:
        rl_config = self.config
        if rl_config is None:
            return
        if self._native_family == "gr00t_n1_6":
            if getattr(self.policy, "_predict_action_initialized", False):
                return
            ckpt = rl_config.checkpoint_path
            if (ckpt / "statistics.json").exists() or (
                ckpt / "experiment_cfg" / "statistics.json"
            ).exists():
                from loongforge.data.embodied.gr00t_n1_6.transforms.gr00t_collator import (
                    configure_gr00t_n1_6_observation_processor,
                )

                was_training = self.policy.training
                configure_gr00t_n1_6_observation_processor(
                    self.policy,
                    ckpt,
                    embodiment_tag=rl_config.embodiment_tag,
                    use_bf16=rl_config.torch_dtype == torch.bfloat16,
                )
                self.policy.train(was_training)
            return
        if self._native_family == "gr00t_n1_7":
            if getattr(self.policy, "_predict_action_initialized", False):
                return
            from loongforge.data.embodied.gr00t_n1_7.transforms.gr00t_collator import (
                configure_gr00t_n1_7_observation_processor,
                resolve_gr00t_n1_7_processor_directory,
            )

            processor_directory = resolve_gr00t_n1_7_processor_directory(
                rl_config.checkpoint_path
            )
            if (processor_directory / "statistics.json").exists() and (
                processor_directory / "processor_config.json"
            ).exists():
                was_training = self.policy.training
                configure_gr00t_n1_7_observation_processor(
                    self.policy,
                    rl_config.checkpoint_path,
                    embodiment_tag=rl_config.embodiment_tag,
                    use_bf16=rl_config.torch_dtype == torch.bfloat16,
                )
                self.policy.train(was_training)
            return
        if (
            self._native_family == "dreamzero"
            and self._get_dreamzero_readout() is not None
        ):
            self._dreamzero_tokenizer_path = self._resolve_dreamzero_tokenizer_path(
                rl_config
            )
            stats_path = self._resolve_dreamzero_statistics_path(rl_config)
            if stats_path is not None:
                from loongforge.data.embodied.dreamzero.builder import (
                    load_dreamzero_q99_stats,
                )

                (
                    self._dreamzero_state_stats,
                    self._dreamzero_action_stats,
                ) = load_dreamzero_q99_stats(stats_path, rl_config.embodiment_tag)

    def _resolve_dreamzero_tokenizer_path(self, rl_config: RLModelConfig) -> str:
        if rl_config.tokenizer_path:
            return rl_config.tokenizer_path
        env_tokenizer = os.environ.get("TOKENIZER_PATH", "").strip()
        if env_tokenizer:
            return env_tokenizer
        wan22_dir = os.environ.get("WAN22_CKPT_DIR", "").strip()
        if wan22_dir:
            return f"{wan22_dir}/google/umt5-xxl"
        model_cfg = getattr(self.policy, "config", None)
        text_encoder_path = str(
            getattr(model_cfg, "text_encoder_pretrained_path", "") or ""
        ).strip()
        if text_encoder_path:
            candidate = Path(text_encoder_path).parent / "google" / "umt5-xxl"
            if candidate.exists():
                return str(candidate)
        return ""

    def _resolve_dreamzero_statistics_path(
        self, rl_config: RLModelConfig
    ) -> Path | None:
        if rl_config.dataset_statistics_path:
            path = Path(rl_config.dataset_statistics_path)
            if not path.is_file():
                raise FileNotFoundError(
                    f"DreamZero dataset_statistics_path does not exist: {path}"
                )
            return path
        for candidate in (
            rl_config.checkpoint_path / "experiment_cfg" / "metadata.json",
            rl_config.checkpoint_path / "metadata.json",
        ):
            if candidate.is_file():
                return candidate
        return None

    def _get_dreamzero_tokenizer(self) -> DreamZeroPromptTokenizer:
        if self._dreamzero_tokenizer is not None:
            return self._dreamzero_tokenizer
        if not self._dreamzero_tokenizer_path:
            raise FileNotFoundError(
                "DreamZero RL requires tokenizer_path, TOKENIZER_PATH, or "
                "WAN22_CKPT_DIR/google/umt5-xxl"
            )
        from transformers import AutoTokenizer

        self._dreamzero_tokenizer = AutoTokenizer.from_pretrained(
            self._dreamzero_tokenizer_path
        )
        return self._dreamzero_tokenizer

    def _get_flow_readout(self) -> FlowRLReadout | None:
        inner = getattr(self.policy, "model", None)
        action_head = getattr(inner, "action_head", None)
        readout = getattr(action_head, "rl_readout", None)
        if readout is not None and hasattr(readout, "resolve_noise_level"):
            return readout
        return None

    def _get_dreamzero_readout(self) -> DreamZeroFlowRLReadout | None:
        readout = getattr(self.policy, "rl_readout", None)
        if readout is not None and hasattr(readout, "dimensions"):
            return readout
        return None

    @property
    def rl_capabilities(self) -> RLCapabilities:
        if isinstance(self.policy, RLPolicyMixin):
            return self.policy.rl_capabilities
        return RLCapabilities()

    @property
    def chunk_only(self) -> bool:
        return isinstance(self.policy, ActionPolicy) or bool(
            getattr(self.policy, "chunk_only", False)
        )

    @property
    def supports_nft(self) -> bool:
        return self.rl_capabilities.velocity

    @property
    def supports_lerobot_supervised(self) -> bool:
        if self._native_family in ("gr00t_n1_6", "gr00t_n1_7"):
            return bool(getattr(self.policy, "_predict_action_initialized", False))
        return callable(getattr(self.policy, "prepare_lerobot_supervised", None))

    def _require(
        self, operation: Literal["sample", "replay", "supervised", "velocity"]
    ) -> RLPolicyMixin:
        if not isinstance(self.policy, RLPolicyMixin) or not getattr(
            self.rl_capabilities, operation
        ):
            raise NotImplementedError(
                f"{type(self.policy).__name__} does not support {operation}"
            )
        return self.policy

    @property
    def config(self) -> RLModelConfig | None:
        return getattr(self.policy, "rl_model_config", None)

    @property
    def preserve_param_dtype(self) -> bool:
        return (
            not isinstance(self.policy, RLPolicyMixin)
            or self.policy.preserve_param_dtype
        )

    @property
    def preserve_forward_input_dtype(self) -> bool:
        return (
            isinstance(self.policy, RLPolicyMixin)
            and self.policy.preserve_forward_input_dtype
        )

    def set_global_step(self, global_step: int) -> None:
        """Set the training step used by model sampling schedules."""
        self.global_step = global_step

    def default_fp8_targets(self) -> FP8Targets | None:
        if not isinstance(self.policy, RLPolicyMixin):
            return None
        targets = self.policy.default_fp8_targets()
        if targets is None:
            return None
        return {
            "module_patterns": [
                f"policy.{pattern}" for pattern in targets["module_patterns"]
            ],
            "skip_modules": [
                f"policy.{pattern}" for pattern in targets["skip_modules"]
            ],
        }

    def fp8_unsupported_reason(self) -> str | None:
        return (
            self.policy.fp8_unsupported_reason()
            if isinstance(self.policy, RLPolicyMixin)
            else None
        )

    def _attach_nft_record(
        self, result: SampleResult, *, global_step: int
    ) -> SampleResult:
        flow_readout = self._get_flow_readout()
        if flow_readout is None or "selected_velocity" not in result.record:
            return result
        dimensions = flow_readout.dimensions
        chains = result.record["chains"]
        indices = result.record["denoise_inds"]
        batch_size = chains.shape[0]
        device = chains.device
        batch_indices = torch.arange(batch_size, device=device)
        nft_indices = indices[:, 0]
        model_current = chains[batch_indices, nft_indices]
        model_next = chains[batch_indices, nft_indices + 1]
        model_velocity = result.record["selected_velocity"]
        noise_level = flow_readout.resolve_noise_level(global_step)
        record = {
            name: tensor
            for name, tensor in result.record.items()
            if name != "selected_velocity"
        }
        record.update(
            {
                "model_nft_xcur": model_current.detach(),
                "nft_step_index": nft_indices.detach(),
                "nft_xcur": model_current[
                    :, : dimensions.output_action_chunks, : dimensions.env_action_dim
                ].detach(),
                "nft_xnext": model_next[
                    :, : dimensions.output_action_chunks, : dimensions.env_action_dim
                ].detach(),
                "nft_v": -model_velocity[
                    :, : dimensions.output_action_chunks, : dimensions.env_action_dim
                ].detach(),
                "nft_x0": result.actions[
                    :, : dimensions.output_action_chunks, : dimensions.env_action_dim
                ].detach(),
                "nft_noise_level": torch.full(
                    (batch_size,),
                    noise_level,
                    device=device,
                    dtype=result.actions.dtype,
                ),
            }
        )
        return replace(result, record=record)

    def prepare_observation(
        self, observation: EnvironmentObservation, *, mode: PolicyMode
    ) -> ObservationBatch:
        """Encode an environment observation into a model tensor request."""
        custom_prepare = getattr(self.policy, "prepare_observation", None)
        if callable(custom_prepare):
            return custom_prepare(observation, mode=mode)
        if self._native_family == "gr00t_n1_6":
            from loongforge.data.embodied.gr00t_n1_6.transforms.gr00t_collator import (
                configure_gr00t_n1_6_observation_processor,
                encode_gr00t_n1_6_observation,
            )

            flow_readout = self._get_flow_readout()
            if flow_readout is None:
                raise RuntimeError(
                    "GR00T model was constructed without RL capabilities"
                )
            if not getattr(self.policy, "_predict_action_initialized", False):
                rl_config = self.config
                assert rl_config is not None
                was_training = self.policy.training
                configure_gr00t_n1_6_observation_processor(
                    self.policy,
                    rl_config.checkpoint_path,
                    embodiment_tag=rl_config.embodiment_tag,
                    use_bf16=rl_config.torch_dtype == torch.bfloat16,
                )
                self.policy.train(was_training)
            inputs = encode_gr00t_n1_6_observation(
                self.policy,
                images=observation.images,
                instructions=observation.instructions,
                state=observation.state,
                padding_length=flow_readout.config.padding_value,
            )
            return ObservationBatch(
                inputs=inputs,
                mode=mode,
                compute_values=flow_readout.value_head is not None,
            )
        if self._native_family == "gr00t_n1_7":
            from loongforge.data.embodied.gr00t_n1_7.transforms.gr00t_collator import (
                configure_gr00t_n1_7_observation_processor,
                encode_gr00t_n1_7_observation,
            )

            flow_readout = self._get_flow_readout()
            if flow_readout is None:
                raise RuntimeError(
                    "GR00T model was constructed without RL capabilities"
                )
            if not getattr(self.policy, "_predict_action_initialized", False):
                rl_config = self.config
                assert rl_config is not None
                was_training = self.policy.training
                configure_gr00t_n1_7_observation_processor(
                    self.policy,
                    rl_config.checkpoint_path,
                    embodiment_tag=rl_config.embodiment_tag,
                    use_bf16=rl_config.torch_dtype == torch.bfloat16,
                )
                self.policy.train(was_training)
            inputs = encode_gr00t_n1_7_observation(
                self.policy,
                images=observation.images,
                instructions=observation.instructions,
                state=observation.state,
                padding_length=flow_readout.config.padding_value,
            )
            return ObservationBatch(
                inputs=inputs,
                mode=mode,
                compute_values=flow_readout.value_head is not None,
            )
        if self._native_family == "dreamzero":
            from loongforge.data.embodied.dreamzero.builder import (
                encode_dreamzero_libero_observation,
            )

            dreamzero_readout = self._get_dreamzero_readout()
            if dreamzero_readout is None:
                raise RuntimeError("DreamZero model was constructed without RL readout")
            model_cfg = self.policy.config
            inputs = encode_dreamzero_libero_observation(
                images=observation.images,
                instructions=observation.instructions,
                state=observation.state,
                tokenizer=self._get_dreamzero_tokenizer(),
                text_len=model_cfg.text_len,
                target_height=model_cfg.target_video_height or 160,
                target_width=model_cfg.target_video_width or 320,
                max_state_dim=model_cfg.max_state_dim,
                state_stats=self._dreamzero_state_stats,
            )
            return ObservationBatch(
                inputs=inputs,
                mode=mode,
                compute_values=dreamzero_readout.value_head is not None,
            )
        raise NotImplementedError(
            f"{type(self.policy).__name__} does not provide observation encoding"
        )

    def decode_actions(
        self, actions: torch.Tensor, observation: EnvironmentObservation
    ) -> torch.Tensor:
        """Decode model-space actions into physical environment units before gripper mapping."""
        custom_decode = getattr(self.policy, "decode_actions", None)
        if callable(custom_decode):
            return custom_decode(actions, observation)
        if self._native_family in ("gr00t_n1_6", "gr00t_n1_7"):
            from loongforge.data.embodied.transforms.gr00t_rl import (
                decode_gr00t_actions,
            )

            flow_readout = self._get_flow_readout()
            if flow_readout is None:
                raise RuntimeError(
                    "GR00T model was constructed without RL capabilities"
                )
            dimensions = flow_readout.dimensions
            return decode_gr00t_actions(
                self.policy,
                actions,
                observation.state,
                output_action_chunks=dimensions.output_action_chunks,
                env_action_dim=dimensions.env_action_dim,
            )
        if self._native_family == "dreamzero":
            from loongforge.data.embodied.dreamzero.builder import (
                decode_dreamzero_q99_actions,
            )

            dreamzero_readout = self._get_dreamzero_readout()
            if dreamzero_readout is None:
                raise RuntimeError("DreamZero model was constructed without RL readout")
            dimensions = dreamzero_readout.dimensions
            decoded = decode_dreamzero_q99_actions(
                actions,
                output_action_chunks=dimensions.output_action_chunks,
                env_action_dim=dimensions.env_action_dim,
                action_stats=self._dreamzero_action_stats,
            )
            if self._dreamzero_binarize_gripper:
                decoded[..., -1] = torch.where(decoded[..., -1] > 0.0, 1.0, -1.0)
            return decoded
        raise NotImplementedError(
            f"{type(self.policy).__name__} does not provide action decoding"
        )

    def _validate_previous_logprobs(
        self,
        prev_logprobs: torch.Tensor | None,
        *,
        forward_inputs: TensorBatch,
        recomputed_logprobs: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if prev_logprobs is None:
            return None
        readout = self._get_flow_readout() or self._get_dreamzero_readout()
        if readout is None:
            return prev_logprobs
        if recomputed_logprobs is not None:
            target_device = recomputed_logprobs.device
            batch_size = recomputed_logprobs.shape[0]
        else:
            first_param = next(self.policy.parameters(), None)
            target_device = (
                first_param.device if first_param is not None else prev_logprobs.device
            )
            batch_size = forward_inputs["chains"].shape[0]
        validated = prev_logprobs.to(device=target_device, dtype=torch.float32)
        dimensions = readout.dimensions
        expected_shape = (
            batch_size,
            dimensions.output_action_chunks,
            dimensions.env_action_dim,
        )
        if validated.shape != expected_shape:
            raise ValueError(
                "Replay previous_logprobs must match the reduced log-probability shape"
            )
        return validated

    def forward(
        self,
        forward_type: ForwardType | str | ObservationBatch = ForwardType.DEFAULT,
        *,
        forward_inputs: TensorBatch | None = None,
        data: TensorBatch | SupervisedRequest | None = None,
        nft_inputs: TensorBatch | None = None,
        prev_logprobs: torch.Tensor | None = None,
        compute_logprobs: bool = True,
        compute_values: bool = False,
        compute_entropy: bool = False,
        use_cache: bool = False,
        mode: PolicyMode = "train",
        use_action_chunk_loss: bool = False,
    ) -> PolicyOutput | SampleResult:
        if isinstance(forward_type, ObservationBatch):
            result = self._require("sample")(forward_type)
            if not isinstance(result, SampleResult):
                raise TypeError("LF sampling must return SampleResult")
            return self._attach_nft_record(result, global_step=forward_type.global_step)
        operation = (
            forward_type.value
            if isinstance(forward_type, ForwardType)
            else forward_type
        )
        if use_cache:
            raise NotImplementedError(
                "The LF model protocol does not expose a replay cache"
            )
        if operation == "default":
            if forward_inputs is None:
                raise ValueError("Replay requires forward_inputs")
            return self.default_forward(
                forward_inputs=forward_inputs,
                prev_logprobs=prev_logprobs,
                compute_logprobs=compute_logprobs,
                compute_values=compute_values,
                compute_entropy=compute_entropy,
            )
        if operation == "sft":
            if data is None:
                raise ValueError("Supervised forward requires data")
            if use_action_chunk_loss:
                raise NotImplementedError(
                    "LF supervised results expose the model's scalar loss"
                )
            policy = self._require("supervised")
            request = (
                data
                if isinstance(data, SupervisedRequest)
                else policy.prepare_supervised(data)
            )
            result = policy(request)
            if not isinstance(result, SupervisedResult):
                raise TypeError("LF supervised forward must return SupervisedResult")
            return result.loss
        if operation == "nft":
            if forward_inputs is None or nft_inputs is None:
                raise ValueError("NFT requires forward_inputs and nft_inputs")
            policy = self._require("velocity")
            flow_readout = self._get_flow_readout()
            if flow_readout is not None:
                dimensions = flow_readout.dimensions
                x_t = nft_inputs["x_t"]
                batch_size = x_t.shape[0]
                timesteps = nft_inputs["timesteps"].reshape(batch_size, -1)[:, 0]
                actions = x_t
                if actions.shape[1:] != (
                    dimensions.action_horizon,
                    dimensions.model_action_dim,
                ):
                    if actions.shape[1:] != (
                        dimensions.output_action_chunks,
                        dimensions.env_action_dim,
                    ):
                        raise ValueError(
                            "NFT x_t must match the full model or environment action shape"
                        )
                    model_actions = (
                        forward_inputs["model_nft_xcur"]
                        .to(device=actions.device, dtype=actions.dtype)
                        .clone()
                    )
                    model_actions[
                        :,
                        : dimensions.output_action_chunks,
                        : dimensions.env_action_dim,
                    ] = actions
                    actions = model_actions
                model_timesteps = (
                    (1 - timesteps) * dimensions.num_timestep_buckets
                ).long()
                result = policy(
                    VelocityRequest(
                        inputs=forward_inputs,
                        x_t=actions,
                        timesteps=model_timesteps,
                        compute_values=compute_values,
                    )
                )
                if not isinstance(result, VelocityResult):
                    raise TypeError("LF velocity forward must return VelocityResult")
                return {
                    "v_theta": -result.velocity[
                        :,
                        : dimensions.output_action_chunks,
                        : dimensions.env_action_dim,
                    ],
                    "x_t": x_t,
                    "timesteps": timesteps.to(device=result.velocity.device),
                    "values": result.values,
                }
            result = policy(
                VelocityRequest(
                    inputs=forward_inputs,
                    x_t=nft_inputs["x_t"],
                    timesteps=nft_inputs["timesteps"],
                    compute_values=compute_values,
                )
            )
            if not isinstance(result, VelocityResult):
                raise TypeError("LF velocity forward must return VelocityResult")
            return {
                "v_theta": result.velocity,
                "x_t": result.x_t,
                "timesteps": result.timesteps,
                "values": result.values,
            }
        raise NotImplementedError(f"Unsupported LF forward operation: {operation}")

    def default_forward(
        self,
        *,
        forward_inputs: TensorBatch,
        prev_logprobs: torch.Tensor | None = None,
        compute_logprobs: bool = True,
        compute_values: bool = False,
        compute_entropy: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        result = self._require("replay")(
            ReplayRequest(
                inputs=forward_inputs,
                compute_logprobs=compute_logprobs,
                compute_values=compute_values,
                compute_entropy=compute_entropy,
                global_step=self.global_step,
            )
        )
        if not isinstance(result, ReplayResult):
            raise TypeError("LF replay forward must return ReplayResult")
        validated_prev = self._validate_previous_logprobs(
            prev_logprobs,
            forward_inputs=forward_inputs,
            recomputed_logprobs=result.logprobs,
        )
        return {
            "logprobs": result.logprobs,
            "prev_logprobs": validated_prev,
            "values": result.values,
            "entropy": result.entropy,
        }

    def predict_action_kwargs(
        self, *, mode: str, default_kwargs: PredictionKwargs
    ) -> PredictionKwargs:
        del default_kwargs
        if mode not in ("train", "eval"):
            raise ValueError(f"Unsupported policy mode: {mode}")
        return {"mode": mode}

    @torch.no_grad()
    def predict_action_batch(
        self, env_obs: WireBatch | EnvironmentObservation, mode: PolicyMode = "train"
    ) -> tuple[torch.Tensor, WireBatch]:
        if mode not in ("train", "eval"):
            raise ValueError(f"Unsupported policy mode: {mode}")
        self._require("sample")
        if isinstance(env_obs, EnvironmentObservation):
            observation = env_obs
        else:
            main_images = env_obs["main_images"]
            wrist_images = env_obs.get("wrist_images")
            state = env_obs["states"]
            instructions = env_obs["task_descriptions"]
            if not isinstance(
                main_images, (torch.Tensor, np.ndarray)
            ) or not isinstance(state, (torch.Tensor, np.ndarray)):
                raise TypeError(
                    "Environment images and states must be tensors or arrays"
                )
            if not isinstance(instructions, list) or not all(
                isinstance(instruction, str) for instruction in instructions
            ):
                raise TypeError(
                    "Environment task_descriptions must be a list of strings"
                )
            cameras = [torch.as_tensor(main_images)]
            if wrist_images is not None:
                if not isinstance(wrist_images, (torch.Tensor, np.ndarray)):
                    raise TypeError(
                        "Environment wrist_images must be a tensor or array"
                    )
                wrist = torch.as_tensor(wrist_images)
                if wrist.ndim == 4:
                    cameras.append(wrist)
                elif wrist.ndim == 5:
                    cameras.extend(wrist.unbind(dim=1))
                else:
                    raise ValueError("wrist_images must be [B,H,W,C] or [B,V,H,W,C]")
            observation = EnvironmentObservation(
                images=[
                    [camera[batch_index] for camera in cameras]
                    for batch_index in range(cameras[0].shape[0])
                ],
                instructions=instructions,
                state=torch.as_tensor(state),
            )
        request = replace(
            self.prepare_observation(observation, mode=mode),
            global_step=self.global_step,
        )
        result = self(request)
        if not isinstance(result, SampleResult):
            raise TypeError("LF sampling must return SampleResult")
        actions = self.decode_actions(result.actions, observation).clone()
        if mode == "train" and self.action_noise_scale > 0:
            actions = (
                actions + torch.randn_like(actions) * self.action_noise_scale
            ).clamp(-1, 1)
        if self._gripper_convention == "open_fraction":
            if self.env_type == "libero":
                actions[..., -1] = torch.sign(1 - 2 * actions[..., -1])
            elif self.env_type == "isaaclab_stack_cube":
                actions[..., -1] = torch.sign(actions[..., -1])
        record = {
            **result.record,
            "model_action": result.actions.detach(),
            "action": result.actions.detach(),
        }
        return actions, {
            "prev_logprobs": result.logprobs,
            "prev_values": result.values,
            "forward_inputs": record,
        }

    def prepare_dagger_sft_batch(self, batch: TensorBatch) -> SupervisedRequest:
        return self._require("supervised").prepare_supervised(batch)

    def prepare_lerobot_sft_batch(self, batch: WireBatch) -> SupervisedRequest:
        if not self.supports_lerobot_supervised:
            raise NotImplementedError(
                "The LF policy does not provide LeRobot supervised preprocessing"
            )
        state = batch["state"]
        actions = batch["actions"]
        instructions = batch["task"]
        if not isinstance(state, (torch.Tensor, np.ndarray)) or not isinstance(
            actions, (torch.Tensor, np.ndarray)
        ):
            raise TypeError("LeRobot state and actions must be tensors or arrays")
        if not isinstance(instructions, list) or not all(
            isinstance(instruction, str) for instruction in instructions
        ):
            raise TypeError("LeRobot task must contain one string per environment")
        state = torch.as_tensor(state)
        actions = torch.as_tensor(actions).detach().float().clone()
        if (
            state.ndim not in (2, 3)
            or actions.ndim not in (2, 3)
            or len(instructions) != state.shape[0]
        ):
            raise ValueError(
                "LeRobot state, actions, and tasks must have matching environment batch axes"
            )
        cameras: list[torch.Tensor] = []
        for camera_group in ("image", "wrist_image", "extra_view_image"):
            camera_prefix = f"{camera_group}-"
            indexed_names = sorted(
                [
                    camera_name
                    for camera_name in batch
                    if camera_name.startswith(camera_prefix)
                    and camera_name.removeprefix(camera_prefix).isdecimal()
                ],
                key=lambda camera_name: int(camera_name.removeprefix(camera_prefix)),
            )
            if camera_group in batch and indexed_names:
                raise ValueError(
                    f"LeRobot {camera_group} cannot contain both grouped and indexed camera fields"
                )
            for name in [camera_group] if camera_group in batch else indexed_names:
                camera = batch[name]
                if not isinstance(camera, (torch.Tensor, np.ndarray)):
                    raise TypeError(f"LeRobot {name} must be a tensor or array")
                camera = torch.as_tensor(camera)
                if camera.shape[0] != state.shape[0]:
                    raise ValueError(
                        f"LeRobot {name} must match the environment batch axis"
                    )
                if camera.ndim == 4:
                    cameras.append(camera)
                elif camera.ndim == 5:
                    cameras.extend(camera.unbind(dim=1))
                else:
                    raise ValueError(
                        f"LeRobot {name} must contain one or more camera images per environment"
                    )
        padding = batch.get("actions_is_pad")
        if padding is not None and not isinstance(padding, torch.Tensor):
            raise TypeError("LeRobot actions_is_pad must be a bool tensor")
        if self._gripper_convention == "open_fraction" and self.env_type == "libero":
            actions[..., -1] = (1 - actions[..., -1]) / 2
        lerobot_batch = LeRobotSupervisedBatch(
            observation=EnvironmentObservation(
                images=[
                    [camera[index] for camera in cameras]
                    for index in range(state.shape[0])
                ],
                instructions=instructions,
                state=state,
            ),
            actions=actions,
            actions_is_pad=padding,
        )
        custom_lerobot = getattr(self.policy, "prepare_lerobot_supervised", None)
        if callable(custom_lerobot):
            return custom_lerobot(lerobot_batch)
        if self._native_family in ("gr00t_n1_6", "gr00t_n1_7"):
            from loongforge.data.embodied.transforms.gr00t_rl import (
                encode_gr00t_supervised_targets,
            )

            flow_readout = self._get_flow_readout()
            if flow_readout is None:
                raise RuntimeError(
                    "GR00T model was constructed without RL capabilities"
                )
            dimensions = flow_readout.dimensions
            encoded = self.prepare_observation(lerobot_batch.observation, mode="train")
            prepared = encode_gr00t_supervised_targets(
                self.policy,
                observation_inputs=encoded.inputs,
                state=lerobot_batch.observation.state,
                actions=lerobot_batch.actions,
                actions_is_pad=lerobot_batch.actions_is_pad,
                action_horizon=dimensions.action_horizon,
                model_action_dim=dimensions.model_action_dim,
                env_action_dim=dimensions.env_action_dim,
            )
            return SupervisedRequest(inputs=prepared)
        raise NotImplementedError(
            "The LF policy does not provide LeRobot supervised preprocessing"
        )

    def prepare_nft_reference_model(self) -> None:
        if not self.supports_nft:
            raise NotImplementedError("The selected LF policy does not support NFT")
        self.eval()
        self.requires_grad_(False)

    def post_fsdp_wrap(
        self, *, device: torch.device, compute_dtype: torch.dtype
    ) -> None:
        if isinstance(self.policy, RLPolicyMixin):
            self.policy.post_fsdp_wrap(device=device, compute_dtype=compute_dtype)


def build_policy(
    cfg: DictConfig,
    torch_dtype: torch.dtype,
    model_builder: Callable[[RLModelConfig], RLPolicyMixin],
) -> LoongForgePolicy:
    """Build the registered model and prepare the requested RLinf policy role."""
    options = PolicyConfig.model_validate(OmegaConf.to_container(cfg, resolve=True))
    spec = get_recipes().get(options.model_type)
    if spec is None and not (
        options.model_type == "dreamzero" and options.embodiment_tag == "libero_sim"
    ):
        spec = resolve_model_recipe(options.model_type)
    policy, action_noise_scale = build_policy_module(
        options,
        spec=spec,
        torch_dtype=torch_dtype,
        model_builder=model_builder,
    )
    if options.is_lora:
        adapter_config = resolve_lora_config(options)
        inject_lora_adapter(
            policy,
            adapter_config,
            expected_target_modules=options.expected_lora_target_modules,
        )
        if options.lora_path is not None:
            load_adapter_into_model(policy, str(options.lora_path))
        if isinstance(policy, RLPolicyMixin):
            for parameter in policy.lora_trainable_parameters():
                parameter.requires_grad_(True)
    bridge = LoongForgePolicy(
        policy,
        env_type=options.env_type,
        role=options.role,
        action_noise_scale=action_noise_scale,
    )
    device = torch.device(options.device)
    if bridge.preserve_param_dtype:
        policy.to(device=device)
    else:
        policy.to(device=device, dtype=torch_dtype)
    if options.role in ("reference", "expert", "rollout"):
        bridge.requires_grad_(False)
        bridge.eval()
    else:
        bridge.train()
    bridge.post_fsdp_wrap(device=device, compute_dtype=torch_dtype)
    return bridge


def get_model(cfg: DictConfig, torch_dtype: torch.dtype) -> LoongForgePolicy:
    """Build a LoongForge policy with device placement and adapter setup."""
    return build_policy(cfg, torch_dtype, build_rl_model)
