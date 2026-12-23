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

"""DreamZero policy wrapper supporting SFT and full-DiT Flow-SDE PPO."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch
from einops import rearrange
from groot.vla.data.transform import ComposedModalityTransform
from groot.vla.data.transform.concat import ConcatTransform
from groot.vla.model.dreamzero.base_vla import VLA, VLAConfig
from groot.vla.model.dreamzero.modules.wan_video_dit_action_casual_chunk import (
    CausalWanAttentionBlock,
)
from tianshou.data import Batch
from torch import nn
from transformers.configuration_utils import PretrainedConfig

from rlinf.data.datasets.dreamzero.data_transforms import (
    collect_dreamzero_dataset_keys,
    convert_rollout_env_obs,
    rollout_obs_layout_for_embodiment,
)
from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.models.embodiment.dreamzero.flow_sde import (
    ConfigValue,
    DreamZeroRLConfig,
    PromptEmbeddingCache,
    compute_critic_values,
    replay_flow_sde_forward,
    run_frame0_prefill,
    sample_flow_sde_rollout,
)
from rlinf.models.embodiment.modules.value_head import ValueHead
from rlinf.scheduler import AcceleratorType, Worker

ObsValue = torch.Tensor | np.ndarray | list[str] | str | None
ForwardInputMap = dict[str, torch.Tensor]
RolloutResultMap = dict[str, torch.Tensor | ForwardInputMap]


@dataclass
class DreamZeroConfig(VLAConfig):
    """DreamZero model configuration combining Wan2.2 DiT and RL Flow-SDE options."""

    model_type = "dreamzero"
    backbone_cfg: PretrainedConfig = field(
        default=None, metadata={"help": "Backbone configuration."}
    )
    action_head_cfg: PretrainedConfig = field(
        default=None, metadata={"help": "Action head configuration."}
    )
    action_horizon: int = field(default=None, metadata={"help": "Action horizon."})
    action_dim: int = field(default=None, metadata={"help": "Action dimension."})
    num_action_chunks: int = field(
        default=16, metadata={"help": "Number of action chunks."}
    )
    denoising_steps: int | None = field(
        default=None, metadata={"help": "Number of Flow-SDE denoising steps."}
    )
    add_value_head: bool | None = field(
        default=None, metadata={"help": "Attach a critic value head for PPO."}
    )
    env_action_dim: int | None = field(
        default=None,
        metadata={"help": "Environment action width for PPO logprob slice."},
    )
    rl_head_config: dict[str, ConfigValue] | None = field(
        default=None, metadata={"help": "RL Flow-SDE and critic head options."}
    )
    relative_action: bool = field(default=False, metadata={"help": "Relative action."})
    relative_action_per_horizon: bool = field(
        default=False, metadata={"help": "Relative action per horizon."}
    )
    relative_action_keys: list[str] | None = field(
        default=None, metadata={"help": "Relative action keys."}
    )
    data_transforms: ComposedModalityTransform = field(
        default=None,
        metadata={
            "help": "Transforming data modalities, e.g. video frame augmentation or action normalization."
        },
    )
    embodiment_tag: str = field(
        default=None, metadata={"help": "Embodiment tag for rollout obs mapping."}
    )

    def __init__(self, **kwargs: ConfigValue) -> None:
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)


class DreamZeroPolicy(VLA, BasePolicy):
    """DreamZero action policy: IdentityBackbone + WANPolicyHead + optional ValueHead."""

    compile_block_types: tuple[type[nn.Module], ...] = (CausalWanAttentionBlock,)

    # CausalWanModel has to be wrapped to avoid an FSDP2 bug
    # when using gradient checkpointing.
    _no_split_modules = [
        "T5SelfAttention",  # text encoder
        "AttentionBlock",  # vae
        "CausalWanModel",  # action head
        "CausalWanAttentionBlock",  # action head layer
    ]

    def __init__(self, config: DreamZeroConfig) -> None:
        super().__init__(config)
        self.config: DreamZeroConfig = config
        embodiment_tag = config.embodiment_tag
        if embodiment_tag is None:
            raise ValueError(
                "DreamZeroPolicy requires config.embodiment_tag (set in get_model)."
            )
        self._rollout_obs_layout = rollout_obs_layout_for_embodiment(embodiment_tag)
        _, _, action_keys, _ = collect_dreamzero_dataset_keys(
            config.data_transforms, embodiment_tag
        )
        self._action_keys: tuple[str, ...] = tuple(action_keys)

        self.rl_config: DreamZeroRLConfig = DreamZeroRLConfig.from_mapping(
            config.rl_head_config,
            add_value_head=config.add_value_head,
            denoising_steps=config.denoising_steps,
            env_action_dim=config.env_action_dim,
        )
        self.action_chunk: int = int(config.num_action_chunks)
        self.env_action_dim: int = self._resolve_env_action_dim()
        self._prompt_emb_cache: PromptEmbeddingCache = PromptEmbeddingCache(
            maxsize=self.rl_config.prompt_cache_size
        )

        self.value_head: ValueHead | None = None
        if self.rl_config.add_value_head:
            dit_dim = int(self.action_head.model.dim)
            self.value_head = ValueHead(
                input_dim=dit_dim * 2,
                hidden_sizes=self.rl_config.value_head_hidden_sizes,
                output_dim=1,
                activation=self.rl_config.value_head_activation,
                bias_last=self.rl_config.value_head_bias_last,
            )
        for block in self.action_head.model.blocks:
            block.gradient_checkpointing = False
            block.gradient_checkpointing_use_reentrant = False

    def _resolve_env_action_dim(self) -> int:
        if self.rl_config.env_action_dim is not None:
            return self.rl_config.env_action_dim
        for transform in self.config.data_transforms.transforms:
            if isinstance(transform, ConcatTransform) and transform.action_dims:
                total = sum(
                    int(transform.action_dims[key])
                    for key in self._action_keys
                    if key in transform.action_dims
                )
                if total > 0:
                    return total
        return int(self.config.action_dim)

    def _sync_action_head_device(self) -> torch.device:
        device = self.device
        self.action_head._device = device
        return device

    def _compute_dtype(self) -> torch.dtype:
        return torch.bfloat16

    def to(
        self,
        *args: torch.device | torch.dtype | str | int | bool | torch.Tensor,
        **kwargs: torch.device | torch.dtype | str | int | bool | torch.Tensor,
    ) -> DreamZeroPolicy:
        result = super().to(*args, **kwargs)
        target_device = self._sync_action_head_device()
        if target_device.type == "cpu":
            self._prompt_emb_cache.clear()
        return result

    # Called by FSDPModelManager.setup_model_and_optimizer.
    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs: dict[str, bool] | None = None
    ) -> None:
        ckpt_kwargs = gradient_checkpointing_kwargs or {}
        diffusion_model = self.action_head.model
        use_reentrant = bool(ckpt_kwargs.get("use_reentrant", False))
        diffusion_model._set_gradient_checkpointing(diffusion_model, True)
        diffusion_model.gradient_checkpointing_use_reentrant = use_reentrant
        for block in diffusion_model.blocks:
            block.gradient_checkpointing = True
            block.gradient_checkpointing_use_reentrant = use_reentrant
        logging.warning(
            "DreamZero gradient checkpointing enabled (use_reentrant=%s).",
            use_reentrant,
        )

    def gradient_checkpointing_disable(self) -> None:
        diffusion_model = self.action_head.model
        diffusion_model._set_gradient_checkpointing(diffusion_model, False)
        for block in diffusion_model.blocks:
            block.gradient_checkpointing = False

    def apply(self, batch: Batch) -> Batch:
        """Run the forward modality pipeline on rollout observations."""
        batch.normalized_obs = self.config.data_transforms(batch.obs)
        return batch

    def unapply(self, batch: Batch, obs: dict[str, ObsValue] | None = None) -> Batch:
        """Invert model actions back to environment-scale per-modality tensors."""
        unnormalized_action = self.config.data_transforms.unapply(
            {"action": batch.normalized_action.cpu()}
        )

        relative_action = self.config.relative_action
        relative_action_per_horizon = self.config.relative_action_per_horizon
        relative_action_keys = self.config.relative_action_keys
        if (
            (relative_action or relative_action_per_horizon)
            and relative_action_keys
            and obs is not None
        ):
            for key in relative_action_keys:
                action_key = f"action.{key}"
                state_key = f"state.{key}"
                if action_key not in unnormalized_action:
                    continue

                last_state = obs.get(state_key)
                if last_state is None:
                    for obs_key, obs_val in obs.items():
                        if "state" in obs_key and key in obs_key:
                            last_state = obs_val
                            break
                if last_state is None and "state" in obs:
                    state_data = obs["state"]
                    action_dim = unnormalized_action[action_key].shape[-1]
                    if isinstance(state_data, (torch.Tensor, np.ndarray)):
                        if state_data.shape[-1] == action_dim:
                            last_state = state_data

                if not isinstance(last_state, (torch.Tensor, np.ndarray)):
                    continue
                if isinstance(last_state, torch.Tensor):
                    last_state_arr = last_state.cpu().numpy()
                else:
                    last_state_arr = last_state
                if len(last_state_arr.shape) >= 2:
                    last_state_arr = last_state_arr[..., -1, :]
                if len(unnormalized_action[action_key].shape) > len(
                    last_state_arr.shape
                ):
                    last_state_arr = np.expand_dims(last_state_arr, axis=-2)
                unnormalized_action[action_key] = (
                    unnormalized_action[action_key] + last_state_arr
                )

        batch.act = unnormalized_action
        return batch

    def _process_batch(self, batch: Batch) -> dict[str, torch.Tensor]:
        batch = self.apply(batch)
        normalized_input = batch.normalized_obs
        if isinstance(normalized_input, Batch):
            normalized_input = normalized_input.__getstate__()
        target_dtype = next(self.action_head.model.parameters()).dtype
        processed: dict[str, torch.Tensor] = {}
        for k, v in normalized_input.items():
            if not isinstance(v, torch.Tensor):
                continue
            if v.dtype == torch.float32 and target_dtype != torch.float32:
                processed[k] = v.to(dtype=target_dtype)
            else:
                processed[k] = v
        return processed

    def _observation_convert(self, env_obs: dict[str, ObsValue]) -> dict[str, ObsValue]:
        """Map RLinf rollout observations to DreamZero modality keys."""
        return convert_rollout_env_obs(self.config.embodiment_tag, env_obs)

    def _actions_from_unapply(
        self, act_dict: dict[str, torch.Tensor | np.ndarray]
    ) -> np.ndarray:
        """Concatenate per-key unnormalized actions in dataset concat order."""
        parts: list[np.ndarray] = []
        for key in self._action_keys:
            if key not in act_dict:
                raise KeyError(
                    f"Unnormalized action missing {key!r}; "
                    f"available keys: {sorted(act_dict)}."
                )
            value = act_dict[key]
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            parts.append(np.asarray(value))
        if len(parts) == 1:
            return parts[0]
        return np.concatenate(parts, axis=-1)

    @torch.no_grad()
    def _encode_frozen_conditions(
        self, normalized_input: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode single-frame video, CLIP features, and cached UMT5 prompt embeddings."""
        device = self._sync_action_head_device()
        self.action_head.set_frozen_modules_to_eval_mode()
        compute_dtype = self._compute_dtype()

        videos = normalized_input["images"].to(device=device)
        videos = rearrange(videos, "b t h w c -> b c t h w")
        if videos.dtype == torch.uint8:
            videos = videos.float() / 255.0
            batch_size, channels, num_frames, height, width = videos.shape
            videos = videos.permute(0, 2, 1, 3, 4).reshape(
                batch_size * num_frames, channels, height, width
            )
            videos = self.action_head.normalize_video(videos)
            videos = videos.reshape(
                batch_size, num_frames, channels, height, width
            ).permute(0, 2, 1, 3, 4)
        videos = videos.to(dtype=compute_dtype)

        target_h = self.action_head.config.target_video_height
        target_w = self.action_head.config.target_video_width
        if target_h is not None and target_w is not None:
            batch_size, channels, num_frames, height, width = videos.shape
            if (height, width) != (target_h, target_w):
                videos = torch.nn.functional.interpolate(
                    videos.reshape(batch_size * num_frames, channels, height, width),
                    size=(target_h, target_w),
                    mode="bilinear",
                    align_corners=False,
                ).reshape(batch_size, channels, num_frames, target_h, target_w)

        first_frame = videos[:, :, :1]  # [B, 3, 1, 160, 320]
        clip_input = first_frame.transpose(1, 2)  # [B, 1, 3, 160, 320]

        with torch.amp.autocast(device_type=device.type, dtype=compute_dtype):
            clip_feas = self.action_head.image_encoder.encode_image(clip_input).to(
                device=device, dtype=compute_dtype
            )
            self.action_head._ensure_vae_on_device(first_frame)
            first_frame_latent = self.action_head.vae.encode(
                first_frame,
                tiled=self.action_head.tiled,
                tile_size=(
                    self.action_head.tile_size_height,
                    self.action_head.tile_size_width,
                ),
                tile_stride=(
                    self.action_head.tile_stride_height,
                    self.action_head.tile_stride_width,
                ),
            ).to(device=device, dtype=compute_dtype)

        text = normalized_input["text"].to(device=device, dtype=torch.int64)
        text_mask = normalized_input["text_attention_mask"].to(
            device=device, dtype=torch.int64
        )
        prompt_embs = self._prompt_emb_cache.encode_batch(
            text,
            text_mask,
            self.action_head.text_encoder,
            target_device=device,
            target_dtype=compute_dtype,
            sync_across_ranks=False,
        )

        state = normalized_input["state"].to(device=device, dtype=compute_dtype)
        embodiment_id = torch.zeros((state.shape[0],), device=device, dtype=torch.int64)
        return first_frame_latent, clip_feas, prompt_embs, state, embodiment_id

    @torch.no_grad()
    def predict_value_batch(self, env_obs: dict[str, ObsValue]) -> torch.Tensor:
        """Estimate ``[B, 1]`` FP32 values via Stage-1 frame-0 prefill without denoising."""
        converted_obs = self._observation_convert(env_obs)
        normalized_input = self._process_batch(Batch(obs=converted_obs))
        first_frame_latent, clip_feas, prompt_embs, state, embodiment_id = (
            self._encode_frozen_conditions(normalized_input)
        )
        device = first_frame_latent.device
        compute_dtype = first_frame_latent.dtype
        with torch.amp.autocast(device_type=device.type, dtype=compute_dtype):
            want_values = self.value_head is not None
            frame0_outputs = run_frame0_prefill(
                dit_model=self.action_head.model,
                first_frame_latent=first_frame_latent,
                prompt_embs=prompt_embs,
                clip_feas=clip_feas,
                state=state,
                embodiment_id=embodiment_id,
                return_state_emb=want_values,
            )
            if want_values:
                assert len(frame0_outputs) == 3
                _, frame0_hidden, state_emb = frame0_outputs
            else:
                assert len(frame0_outputs) == 2
                _, frame0_hidden = frame0_outputs
                state_emb = None
            return compute_critic_values(
                dit_model=self.action_head.model,
                value_head=self.value_head,
                frame0_hidden=frame0_hidden,
                state=state,
                embodiment_id=embodiment_id,
                detach_critic_input=self.rl_config.detach_critic_input,
                state_emb=state_emb,
            )

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs: dict[str, ObsValue],
        mode: Literal["train", "eval"] = "train",
        **kwargs: bool | int | float | str | None,
    ) -> tuple[np.ndarray, RolloutResultMap]:
        """Run single-chunk Flow-SDE rollout and return actions plus cached replay inputs."""
        del kwargs
        converted_obs = self._observation_convert(env_obs)
        normalized_input = self._process_batch(Batch(obs=converted_obs))
        first_frame_latent, clip_feas, prompt_embs, state, embodiment_id = (
            self._encode_frozen_conditions(normalized_input)
        )
        device = first_frame_latent.device
        compute_dtype = first_frame_latent.dtype

        with torch.amp.autocast(device_type=device.type, dtype=compute_dtype):
            flow_result = sample_flow_sde_rollout(
                dit_model=self.action_head.model,
                value_head=self.value_head,
                rl_config=self.rl_config,
                first_frame_latent=first_frame_latent,
                prompt_embs=prompt_embs,
                clip_feas=clip_feas,
                state=state,
                embodiment_id=embodiment_id,
                action_horizon=int(self.action_horizon),
                action_chunk=self.action_chunk,
                env_action_dim=self.env_action_dim,
                mode=mode,
                compute_values=self.value_head is not None,
            )

        unapplied = self.unapply(
            Batch(normalized_action=flow_result.action_pred.float()),
            obs=converted_obs,
        )
        actions = self._actions_from_unapply(unapplied.act)[:, : self.action_chunk]

        if self._rollout_obs_layout.binarize_gripper:
            actions[..., -1] = np.where(actions[..., -1] > 0, 1.0, -1.0).astype(
                actions.dtype
            )

        forward_inputs: ForwardInputMap = {
            "first_frame_latent": first_frame_latent.detach().to(torch.bfloat16).cpu(),
            "clip_feas": clip_feas.detach().to(torch.bfloat16).cpu(),
            "video_x_t": flow_result.video_x_t.detach().to(torch.bfloat16).cpu(),
            "chains": flow_result.chains.detach().float().cpu(),
            "denoise_inds": flow_result.denoise_inds.detach().to(torch.int64).cpu(),
            "state": state.detach().to(torch.bfloat16).cpu(),
            "embodiment_id": embodiment_id.detach().to(torch.int64).cpu(),
            "text": normalized_input["text"].detach().to(torch.int64).cpu(),
            "text_attention_mask": normalized_input["text_attention_mask"]
            .detach()
            .to(torch.int64)
            .cpu(),
        }
        result: RolloutResultMap = {
            "prev_logprobs": flow_result.prev_logprobs.detach().float().cpu(),
            "prev_values": flow_result.prev_values.detach().float().cpu(),
            "forward_inputs": forward_inputs,
        }
        return actions, result

    def forward(
        self,
        forward_type: ForwardType = ForwardType.DEFAULT,
        **kwargs: torch.Tensor | ForwardInputMap | bool | int | float | str | None,
    ) -> dict[str, torch.Tensor | None]:
        if forward_type == ForwardType.DEFAULT:
            return self.default_forward(**kwargs)
        if forward_type == ForwardType.SFT:
            return self.sft_forward(**kwargs)
        raise NotImplementedError(f"Unsupported forward_type: {forward_type!r}.")

    def sft_forward(
        self,
        data: dict[str, torch.Tensor] | None = None,
        **kwargs: dict[str, torch.Tensor] | None,
    ) -> dict[str, torch.Tensor]:
        if Worker.accelerator_type != AcceleratorType.NPU:
            torch.compiler.cudagraph_mark_step_begin()

        if data is None:
            data = kwargs.get("data")
        if data is None:
            raise ValueError("sft_forward requires `data` from the SFT dataloader.")
        self._sync_action_head_device()
        outputs = super().forward(data)
        if hasattr(outputs, "data"):
            outputs = outputs.data
        if "loss" not in outputs:
            raise ValueError("sft_forward requires `loss` in the outputs.")
        return dict(outputs)

    def default_forward(
        self,
        forward_inputs: ForwardInputMap,
        compute_logprobs: bool = True,
        compute_entropy: bool = False,
        compute_values: bool = True,
        use_cache: bool = False,
        prev_logprobs: torch.Tensor | None = None,
        **kwargs: torch.Tensor | bool | int | float | str | None,
    ) -> dict[str, torch.Tensor | None]:
        """Two-stage differentiable DiT replay from Plan-A cached frozen features."""
        del compute_logprobs, use_cache, kwargs
        device = self._sync_action_head_device()
        self.action_head.set_frozen_modules_to_eval_mode()
        compute_dtype = self._compute_dtype()

        first_frame_latent = forward_inputs["first_frame_latent"].to(
            device=device, dtype=compute_dtype
        )
        clip_feas = forward_inputs["clip_feas"].to(device=device, dtype=compute_dtype)
        video_x_t = forward_inputs["video_x_t"].to(device=device, dtype=compute_dtype)
        chains = forward_inputs["chains"].to(device=device)
        denoise_inds = forward_inputs["denoise_inds"].to(
            device=device, dtype=torch.int64
        )
        state = forward_inputs["state"].to(device=device, dtype=compute_dtype)
        embodiment_id = forward_inputs["embodiment_id"].to(
            device=device, dtype=torch.int64
        )
        text = forward_inputs["text"].to(device=device, dtype=torch.int64)
        text_mask = forward_inputs["text_attention_mask"].to(
            device=device, dtype=torch.int64
        )

        # Zero VAE/CLIP execution; UMT5 runs only on synchronized prompt cache misses.
        prompt_embs = self._prompt_emb_cache.encode_batch(
            text,
            text_mask,
            self.action_head.text_encoder,
            target_device=device,
            target_dtype=compute_dtype,
            sync_across_ranks=True,
        )

        with torch.amp.autocast(device_type=device.type, dtype=compute_dtype):
            return replay_flow_sde_forward(
                dit_model=self.action_head.model,
                value_head=self.value_head,
                rl_config=self.rl_config,
                first_frame_latent=first_frame_latent,
                prompt_embs=prompt_embs,
                clip_feas=clip_feas,
                video_x_t=video_x_t,
                chains=chains,
                denoise_inds=denoise_inds,
                state=state,
                embodiment_id=embodiment_id,
                action_chunk=self.action_chunk,
                env_action_dim=self.env_action_dim,
                compute_values=compute_values,
                compute_entropy=compute_entropy,
                prev_logprobs=prev_logprobs,
            )
