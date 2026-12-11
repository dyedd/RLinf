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

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeAlias

import numpy as np
import torch
from loongforge.engines.torch.lora import inject_lora_adapter, load_adapter_into_model
from loongforge.models.embodied.registry import build_rl_model
from loongforge.models.embodied.rl_interface import (
    EnvironmentObservation,
    FP8Targets,
    LeRobotSupervisedBatch,
    NFTRequest,
    NFTResult,
    ObservationBatch,
    PolicyMode,
    PolicyRole,
    ReplayRequest,
    ReplayResult,
    RLModelConfig,
    RLPolicyMixin,
    SampleResult,
    SupervisedRequest,
    SupervisedResult,
    TensorBatch,
)
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict, Field, JsonValue
from torch import nn

from rlinf.models.embodiment.base_policy import (
    BasePolicy,
    ForwardType,
    PredictionKwargs,
)

if TYPE_CHECKING:
    from peft import LoraConfig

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

__all__ = ["PolicyConfig", "resolve_lora_config", "LoongForgePolicy", "get_model"]


class PolicyConfig(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    loongforge_model_type: str
    """LF embodied model registration."""
    model_path: Path
    """Model-owned checkpoint directory."""
    model_options: dict[str, JsonValue] = Field(default_factory=dict)
    """Explicit model configuration overrides."""
    role: PolicyRole
    """Actor trains; rollout, reference, and expert use frozen parameters."""
    device: str
    """Device used for initial model materialization."""
    action_dim: int = Field(gt=0)
    """Decoded environment action width."""
    num_action_chunks: int = Field(gt=0)
    """Action timesteps returned per prediction."""
    denoising_steps: int | None = Field(default=None, gt=0)
    """Optional override for the model's inference transition count."""
    embodiment_tag: str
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


class LoongForgePolicy(nn.Module, BasePolicy):
    def __init__(
        self, policy: RLPolicyMixin, *, env_type: str, role: PolicyRole
    ) -> None:
        super().__init__()
        self.policy: RLPolicyMixin = policy
        self.env_type: str = env_type
        self.role: PolicyRole = role
        self.global_step: int = 0

    @property
    def config(self) -> RLModelConfig:
        return self.policy.rl_model_config

    @property
    def preserve_param_dtype(self) -> bool:
        return self.policy.preserve_param_dtype

    @property
    def preserve_forward_input_dtype(self) -> bool:
        return self.policy.preserve_forward_input_dtype

    def set_global_step(self, global_step: int) -> None:
        """Set the training step used by model sampling schedules."""
        self.global_step = global_step

    def default_fp8_targets(self) -> FP8Targets | None:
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
        return self.policy.fp8_unsupported_reason()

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
            return self.policy(forward_type)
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
            request = (
                data
                if isinstance(data, SupervisedRequest)
                else self.policy.prepare_supervised(data)
            )
            result = self.policy(request)
            if not isinstance(result, SupervisedResult):
                raise TypeError("LF supervised forward must return SupervisedResult")
            return result.loss
        if operation == "nft":
            if forward_inputs is None or nft_inputs is None:
                raise ValueError("NFT requires forward_inputs and nft_inputs")
            result = self.policy(
                NFTRequest(
                    inputs=forward_inputs,
                    x_t=nft_inputs["x_t"],
                    timesteps=nft_inputs["timesteps"],
                    compute_values=compute_values,
                )
            )
            if not isinstance(result, NFTResult):
                raise TypeError("LF NFT forward must return NFTResult")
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
        result = self.policy(
            ReplayRequest(
                inputs=forward_inputs,
                previous_logprobs=prev_logprobs,
                compute_logprobs=compute_logprobs,
                compute_values=compute_values,
                compute_entropy=compute_entropy,
                global_step=self.global_step,
            )
        )
        if not isinstance(result, ReplayResult):
            raise TypeError("LF replay forward must return ReplayResult")
        return {
            "logprobs": result.logprobs,
            "prev_logprobs": result.previous_logprobs,
            "values": result.values,
            "entropy": result.entropy,
        }

    def predict_action_kwargs(
        self, *, mode: str, default_kwargs: PredictionKwargs
    ) -> PredictionKwargs:
        if mode not in ("train", "eval"):
            raise ValueError(f"Unsupported policy mode: {mode}")
        return {"mode": mode}

    @torch.no_grad()
    def predict_action_batch(
        self, env_obs: WireBatch | EnvironmentObservation, mode: PolicyMode = "train"
    ) -> tuple[torch.Tensor, WireBatch]:
        if mode not in ("train", "eval"):
            raise ValueError(f"Unsupported policy mode: {mode}")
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
            self.policy.prepare_observation(observation, mode=mode),
            global_step=self.global_step,
        )
        result = self(request)
        if not isinstance(result, SampleResult):
            raise TypeError("LF sampling must return SampleResult")
        actions = self.policy.decode_actions(result.actions, observation).clone()
        if mode == "train" and self.policy.environment_action_noise_scale > 0:
            actions = (
                actions
                + torch.randn_like(actions) * self.policy.environment_action_noise_scale
            ).clamp(-1, 1)
        if self.policy.gripper_convention == "open_fraction":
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
        return self.policy.prepare_supervised(batch)

    def prepare_lerobot_sft_batch(self, batch: WireBatch) -> SupervisedRequest:
        if not self.policy.rl_capabilities.lerobot_supervised:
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
        if (
            self.policy.gripper_convention == "open_fraction"
            and self.env_type == "libero"
        ):
            actions[..., -1] = (1 - actions[..., -1]) / 2
        return self.policy.prepare_lerobot_supervised(
            LeRobotSupervisedBatch(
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
        )

    def prepare_nft_reference_model(self) -> None:
        if not self.policy.rl_capabilities.nft:
            raise NotImplementedError("The selected LF policy does not support NFT")
        self.eval()
        self.requires_grad_(False)

    def post_fsdp_wrap(
        self, *, device: torch.device, compute_dtype: torch.dtype
    ) -> None:
        self.policy.post_fsdp_wrap(device=device, compute_dtype=compute_dtype)


def get_model(cfg: DictConfig, torch_dtype: torch.dtype) -> LoongForgePolicy:
    options = PolicyConfig.model_validate(OmegaConf.to_container(cfg, resolve=True))
    policy = build_rl_model(
        RLModelConfig(
            model_type=options.loongforge_model_type,
            checkpoint_path=options.model_path,
            model_options=options.model_options,
            readout_options=options.rl_head_config,
            env_action_dim=options.action_dim,
            output_action_chunks=options.num_action_chunks,
            embodiment_tag=options.embodiment_tag,
            torch_dtype=torch_dtype,
            num_steps=options.denoising_steps,
        )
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
        for parameter in policy.lora_trainable_parameters():
            parameter.requires_grad_(True)
    if policy.preserve_param_dtype:
        policy.to(device=torch.device(options.device))
    else:
        policy.to(device=torch.device(options.device), dtype=torch_dtype)
    bridge = LoongForgePolicy(policy, env_type=options.env_type, role=options.role)
    if options.role in ("reference", "expert", "rollout"):
        bridge.requires_grad_(False)
        bridge.eval()
    else:
        bridge.train()
    bridge.post_fsdp_wrap(
        device=torch.device(options.device), compute_dtype=torch_dtype
    )
    return bridge
