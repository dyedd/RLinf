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

"""Activation-checkpointed KV-cache forward patches for CausalWanModel."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from groot.vla.model.dreamzero.modules.wan_video_dit_action_casual_chunk import (
        CausalWanAttentionBlock,
        CausalWanModel,
    )

CausalWanBlockForward = Callable[
    [
        "CausalWanAttentionBlock",
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int | None,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        int,
        bool,
    ],
    tuple[torch.Tensor, torch.Tensor | None],
]


def wrap_causal_wan_block_forward(
    orig_forward: CausalWanBlockForward,
) -> CausalWanBlockForward:
    """Apply activation checkpointing inside ``CausalWanAttentionBlock.forward``.

    Running ``torch.utils.checkpoint.checkpoint`` inside the block's ``forward``
    keeps FSDP2 ``fully_shard`` pre/post-forward hooks strictly outside
    checkpointing so multi-call two-stage replay never mismatches saved-tensor
    metadata during backward recompute, while keeping ``state_dict`` parameter
    names unchanged and preserving ``torch.compile`` block compatibility.
    """
    if bool(orig_forward.__dict__.get("_rlinf_ac_wrapped", False)):
        return orig_forward

    @functools.wraps(orig_forward)
    def wrapped_forward(
        self: CausalWanAttentionBlock,
        x: torch.Tensor,
        e: torch.Tensor,
        freqs: torch.Tensor,
        freqs_action: torch.Tensor,
        freqs_state: torch.Tensor,
        action_register_length: int | None,
        context: torch.Tensor,
        kv_cache: torch.Tensor | None = None,
        crossattn_cache: torch.Tensor | None = None,
        current_start_frame: int = 0,
        is_tf: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Only checkpoint KV-cache inference/replay calls here; SFT (_forward_train)
        # passes kv_cache=None and manages its own checkpointing.
        use_ckpt = (
            kv_cache is not None
            and torch.is_grad_enabled()
            and bool(self.__dict__.get("gradient_checkpointing", False))
        )
        if not use_ckpt:
            return orig_forward(
                self,
                x,
                e,
                freqs,
                freqs_action,
                freqs_state,
                action_register_length,
                context,
                kv_cache,
                crossattn_cache,
                current_start_frame,
                is_tf,
            )

        ckpt_use_reentrant = bool(
            self.__dict__.get("gradient_checkpointing_use_reentrant", False)
        )

        # Pass only Tensor inputs to torch.utils.checkpoint.checkpoint so
        # non-tensor module/scalar args stay compatible with torch.compile.
        def _run_block(
            block_x: torch.Tensor,
            block_e: torch.Tensor,
            block_freqs: torch.Tensor,
            block_freqs_action: torch.Tensor,
            block_freqs_state: torch.Tensor,
            block_context: torch.Tensor,
            block_kv_cache: torch.Tensor,
            *optional_tensors: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            block_crossattn_cache = optional_tensors[0] if optional_tensors else None
            return orig_forward(
                self,
                block_x,
                block_e,
                block_freqs,
                block_freqs_action,
                block_freqs_state,
                action_register_length,
                block_context,
                block_kv_cache,
                block_crossattn_cache,
                current_start_frame,
                is_tf,
            )

        tensor_args: tuple[torch.Tensor, ...] = (
            x,
            e,
            freqs,
            freqs_action,
            freqs_state,
            context,
            kv_cache,
        )
        if crossattn_cache is not None:
            tensor_args = (*tensor_args, crossattn_cache)

        return torch.utils.checkpoint.checkpoint(
            _run_block,
            *tensor_args,
            use_reentrant=ckpt_use_reentrant,
        )

    wrapped_forward._rlinf_ac_wrapped = True
    return wrapped_forward


def _sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    """Compute 1D float64 sinusoidal timestep embeddings matching Wan2.1/Wan2.2."""
    assert dim % 2 == 0, f"Expected even sinusoidal embedding dim, got {dim}."
    half = dim // 2
    pos = position.to(dtype=torch.float64)
    freqs = torch.pow(
        10000.0,
        -torch.arange(half, dtype=pos.dtype, device=pos.device).div(half),
    )
    sinusoid = torch.outer(pos, freqs)
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)


def _forward_blocks(
    self: CausalWanModel,
    x: torch.Tensor,
    seq_len: int,
    freqs: torch.Tensor,
    timestep: torch.Tensor,
    context: torch.Tensor,
    clip_feature: torch.Tensor | None,
    embodiment_id: torch.Tensor | None,
    action: torch.Tensor | None,
    timestep_action: torch.Tensor | None,
    state: torch.Tensor | None,
    kv_cache: list[torch.Tensor],
    current_start_frame: int,
    return_hidden_states: bool = False,
    return_state_emb: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor]]
    | tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor], torch.Tensor]
    | tuple[
        torch.Tensor,
        torch.Tensor | None,
        list[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
    ]
):
    """Run CausalWan blocks with KV-cache conditioning and optional checkpointing.

    Never mutates ``kv_cache`` in place so activation checkpointing and multi-step
    replay can reuse the frame-0 KV cache safely.
    """
    # Phase 1: flatten video patch tokens and append action/state registers.
    x = x.flatten(start_dim=2).transpose(1, 2)
    batch_size = x.shape[0]
    num_frames = timestep.shape[1]

    if action is not None:
        embodiment_id = torch.zeros(batch_size, dtype=torch.long, device=x.device)
        action_features = self.action_encoder(action, timestep_action, embodiment_id)
        state_features = self.state_encoder(state, embodiment_id)
        action_register = torch.cat([action_features, state_features], dim=1)
        action_length = action_features.shape[1]
        action_register_length: int | None = action_register.shape[1]
        x = torch.cat([x, action_register], dim=1)
    else:
        state_features = None
        action_length = 0
        action_register_length = None

    # Phase 2: expand per-frame / per-action timesteps and build AdaLN modulation.
    if num_frames <= seq_len:
        repeat = (seq_len + num_frames - 1) // num_frames
        timestep = timestep.repeat_interleave(repeat, dim=1)[:, :seq_len]
    else:
        indices = torch.linspace(
            0, num_frames - 1, seq_len, device=timestep.device, dtype=torch.long
        )
        timestep = timestep[:, indices]

    if action is not None:
        assert timestep_action is not None, (
            "Expected timestep_action when action is provided."
        )
        assert state_features is not None, (
            "Expected state_features when action is provided."
        )
        stride = timestep_action.shape[1] // state_features.shape[1]
        timestep_state = timestep_action[:, ::stride]
        timestep = torch.cat([timestep, timestep_action, timestep_state], dim=1)

    e = self.time_embedding(
        _sinusoidal_embedding_1d(self.freq_dim, timestep.flatten()).type_as(x)
    )
    e = e.unflatten(dim=0, sizes=(batch_size, -1))
    e0 = self.time_projection(e)
    e0 = e0.unflatten(dim=2, sizes=(6, self.dim))

    context = self.text_embedding(context)
    if clip_feature is not None:
        clip_embedding = self.img_emb(clip_feature)
        context = torch.cat([clip_embedding, context], dim=1)

    # Phase 3: run CausalWanAttentionBlocks directly (AC runs inside block.forward
    # so FSDP2 fully_shard hooks remain strictly outside checkpointing).
    updated_kv_caches: list[torch.Tensor] = []
    for block_index, block in enumerate(self.blocks):
        x, updated_kv_cache = block(
            x=x,
            e=e0,
            freqs=freqs,
            freqs_action=self.freqs_action,
            freqs_state=self.freqs_state,
            context=context,
            action_register_length=action_register_length,
            kv_cache=kv_cache[block_index],
            current_start_frame=current_start_frame,
        )
        updated_kv_caches.append(updated_kv_cache)

    # Phase 4: decode action velocity, video patches, and optional state embedding.
    hidden_states = x
    if action is not None:
        action_noise_pred: torch.Tensor | None = x[:, seq_len : seq_len + action_length]
        action_noise_pred = self.action_decoder(action_noise_pred, embodiment_id)
    else:
        action_noise_pred = None

    state_emb: torch.Tensor | None = None
    if return_state_emb:
        if state_features is None:
            if state is None:
                raise ValueError(
                    "return_state_emb=True requires a non-None state tensor."
                )
            state_emb_ids = torch.zeros(batch_size, dtype=torch.long, device=x.device)
            state_features = self.state_encoder(state, state_emb_ids)
        state_emb = state_features.squeeze(1)

    x_video = x[:, :seq_len]
    e_video = e[:, :seq_len]
    x_video = self.head(x_video, e_video.unsqueeze(2))

    if return_hidden_states and return_state_emb:
        assert state_emb is not None
        return x_video, action_noise_pred, updated_kv_caches, hidden_states, state_emb
    if return_hidden_states:
        return x_video, action_noise_pred, updated_kv_caches, hidden_states
    if return_state_emb:
        assert state_emb is not None
        return x_video, action_noise_pred, updated_kv_caches, state_emb
    return x_video, action_noise_pred, updated_kv_caches


def _forward_inference(
    self: CausalWanModel,
    x: torch.Tensor,
    timestep: torch.Tensor,
    context: torch.Tensor,
    seq_len: int,
    kv_cache: list[torch.Tensor],
    crossattn_cache: list[torch.Tensor] | None,
    current_start_frame: int,
    y: torch.Tensor | None = None,
    clip_feature: torch.Tensor | None = None,
    action: torch.Tensor | None = None,
    timestep_action: torch.Tensor | None = None,
    state: torch.Tensor | None = None,
    embodiment_id: torch.Tensor | None = None,
    return_hidden_states: bool = False,
    return_state_emb: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor]]
    | tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor], torch.Tensor]
    | tuple[
        torch.Tensor,
        torch.Tensor | None,
        list[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
    ]
):
    """Run KV-cached DiT forward with optional hidden-state and state-embedding outputs."""
    del crossattn_cache
    if self.model_type == "i2v":
        assert clip_feature is not None and y is not None, (
            "Expected clip_feature and y for i2v model_type."
        )
    assert context.shape[1] == self.text_len, (
        f"Expected context length {self.text_len}, got {context.shape[1]}."
    )

    if y is not None and self.concat_first_frame_latent:
        x = torch.cat([x, y.to(dtype=x.dtype)], dim=1)

    x = self.patch_embedding(x)
    grid_size = torch.tensor(x.shape[2:], dtype=torch.long)
    freqs = self._create_freqs(
        grid_size=grid_size,
        start_frame=current_start_frame,
    )

    outputs = self._forward_blocks(
        x=x,
        seq_len=seq_len,
        freqs=freqs,
        timestep=timestep,
        context=context,
        clip_feature=clip_feature,
        embodiment_id=embodiment_id,
        action=action,
        timestep_action=timestep_action,
        state=state,
        kv_cache=kv_cache,
        current_start_frame=current_start_frame,
        return_hidden_states=return_hidden_states,
        return_state_emb=return_state_emb,
    )
    hidden_states: torch.Tensor | None = None
    state_emb: torch.Tensor | None = None
    if return_hidden_states and return_state_emb:
        assert len(outputs) == 5
        x_video, action_noise_pred, updated_kv_caches, hidden_states, state_emb = (
            outputs
        )
    elif return_hidden_states:
        assert len(outputs) == 4
        x_video, action_noise_pred, updated_kv_caches, hidden_states = outputs
    elif return_state_emb:
        assert len(outputs) == 4
        x_video, action_noise_pred, updated_kv_caches, state_emb = outputs
    else:
        assert len(outputs) == 3
        x_video, action_noise_pred, updated_kv_caches = outputs

    video_noise_pred = self.unpatchify(x_video, grid_size)
    if return_hidden_states and return_state_emb:
        assert hidden_states is not None and state_emb is not None
        return (
            video_noise_pred,
            action_noise_pred,
            updated_kv_caches,
            hidden_states,
            state_emb,
        )
    if return_hidden_states:
        assert hidden_states is not None
        return video_noise_pred, action_noise_pred, updated_kv_caches, hidden_states
    if return_state_emb:
        assert state_emb is not None
        return video_noise_pred, action_noise_pred, updated_kv_caches, state_emb
    return video_noise_pred, action_noise_pred, updated_kv_caches
