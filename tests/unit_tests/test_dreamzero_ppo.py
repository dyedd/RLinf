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

"""Real-component integration tests for DreamZero Flow-SDE PPO and LoongForge wiring."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from types import MethodType

import hydra
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from rlinf.config import SupportedModel, validate_cfg
from rlinf.hybrid_engines.weight_syncer import BucketWeightSyncer, PatchWeightSyncer
from rlinf.hybrid_engines.weight_syncer.patch_syncer import (
    CPUSnapshotPatchBuilder,
    EmptyWeightPatch,
    GPUSnapshotPatchBuilder,
)
from rlinf.models.embodiment.dreamzero.dreamzero_config import (
    validate_dreamzero_model_cfg,
)
from rlinf.models.embodiment.dreamzero.flow_sde import (
    DreamZeroRLConfig,
    PromptEmbeddingCache,
    _module_uses_fsdp,
    build_shifted_sigmas,
    compute_critic_values,
    replay_flow_sde_forward,
    run_frame0_prefill,
    sample_flow_sde_rollout,
)
from rlinf.models.embodiment.dreamzero.patch.wan_causal_model_forward_blocks import (
    _forward_blocks,
    _forward_inference,
    wrap_causal_wan_block_forward,
)
from rlinf.models.embodiment.modules.value_head import ValueHead
from rlinf.scheduler.cluster.node import NodeGroupInfo, NodeInfo
from rlinf.scheduler.hardware import Accelerator, HardwareInfo, HardwareResource
from rlinf.utils.utils import collect_param_names_need_sync
from rlinf.workers.actor.embodied_fsdp_actor_worker import (
    _REPLAY_WITH_PREVIOUS_LOGPROBS,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _RealActionEncoder(nn.Module):
    """Small real action+timestep encoder matching CausalWanModel.action_encoder."""

    def __init__(self, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.action_proj: nn.Linear = nn.Linear(action_dim, hidden_dim)
        self.time_proj: nn.Linear = nn.Linear(1, hidden_dim)

    def forward(
        self,
        action: torch.Tensor,
        timestep_action: torch.Tensor,
        embodiment_id: torch.Tensor,
    ) -> torch.Tensor:
        del embodiment_id
        t_feat = self.time_proj(timestep_action.to(dtype=action.dtype).unsqueeze(-1))
        return torch.nn.functional.silu(self.action_proj(action) + t_feat)


class _RealStateEncoder(nn.Module):
    """Small real state encoder matching CausalWanModel.state_encoder."""

    def __init__(self, state_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.proj: nn.Linear = nn.Linear(state_dim, hidden_dim)

    def forward(
        self,
        state: torch.Tensor,
        embodiment_id: torch.Tensor,
    ) -> torch.Tensor:
        del embodiment_id
        return torch.nn.functional.silu(self.proj(state))


class _RealActionDecoder(nn.Module):
    """Small real action velocity decoder matching CausalWanModel.action_decoder."""

    def __init__(self, hidden_dim: int, action_dim: int) -> None:
        super().__init__()
        self.proj: nn.Linear = nn.Linear(hidden_dim, action_dim)

    def forward(
        self,
        hidden: torch.Tensor,
        embodiment_id: torch.Tensor,
    ) -> torch.Tensor:
        del embodiment_id
        return self.proj(hidden)


class _RealVideoHead(nn.Module):
    """Small real AdaLN-modulated output head matching CausalWanModel.head."""

    def __init__(self, hidden_dim: int, out_dim: int, patch_prod: int) -> None:
        super().__init__()
        self.norm: nn.LayerNorm = nn.LayerNorm(hidden_dim)
        self.proj: nn.Linear = nn.Linear(hidden_dim, out_dim * patch_prod)

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(x) + e.squeeze(2))


class _RealCausalWanBlock(nn.Module):
    """Small real causal attention block matching CausalWanAttentionBlock.forward."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim: int = dim
        self.num_heads: int = num_heads
        self.head_dim: int = dim // num_heads
        self.norm1: nn.LayerNorm = nn.LayerNorm(dim)
        self.q_proj: nn.Linear = nn.Linear(dim, dim)
        self.k_proj: nn.Linear = nn.Linear(dim, dim)
        self.v_proj: nn.Linear = nn.Linear(dim, dim)
        self.o_proj: nn.Linear = nn.Linear(dim, dim)
        self.cross_q: nn.Linear = nn.Linear(dim, dim)
        self.cross_k: nn.Linear = nn.Linear(dim, dim)
        self.cross_v: nn.Linear = nn.Linear(dim, dim)
        self.cross_o: nn.Linear = nn.Linear(dim, dim)
        self.norm2: nn.LayerNorm = nn.LayerNorm(dim)
        self.ffn: nn.Sequential = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        self.modulation: nn.Parameter = nn.Parameter(torch.zeros(1, 6, dim))
        self.gradient_checkpointing: bool = False
        self.gradient_checkpointing_use_reentrant: bool = False
        self.orig_forward_calls: int = 0

    def _raw_forward(
        self,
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
        del (
            freqs,
            freqs_action,
            freqs_state,
            crossattn_cache,
            current_start_frame,
            is_tf,
        )
        self.orig_forward_calls += 1
        batch_size, seq_len, _ = x.shape
        mods = (self.modulation.unsqueeze(1) + e).chunk(6, dim=2)
        h = self.norm1(x) * (1.0 + mods[1].squeeze(2)) + mods[0].squeeze(2)

        q = self.q_proj(h).view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(h).view(batch_size, seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(h).view(batch_size, seq_len, self.num_heads, self.head_dim)

        if kv_cache is None:
            full_q = q.transpose(1, 2)
            full_k = k.transpose(1, 2)
            full_v = v.transpose(1, 2)
            updated_kv_cache: torch.Tensor | None = None
        else:
            if action_register_length is not None:
                q_vid = q[:, :-action_register_length]
                k_vid = k[:, :-action_register_length]
                v_vid = v[:, :-action_register_length]
                q_act = q[:, -action_register_length:]
                k_act = k[:, -action_register_length:]
                v_act = v[:, -action_register_length:]
                new_k = torch.cat([kv_cache[0], k_vid], dim=1)
                new_v = torch.cat([kv_cache[1], v_vid], dim=1)
                full_q = torch.cat([q_vid, q_act], dim=1).transpose(1, 2)
                full_k = torch.cat([new_k, k_act], dim=1).transpose(1, 2)
                full_v = torch.cat([new_v, v_act], dim=1).transpose(1, 2)
            else:
                new_k = torch.cat([kv_cache[0], k], dim=1)
                new_v = torch.cat([kv_cache[1], v], dim=1)
                full_q = q.transpose(1, 2)
                full_k = new_k.transpose(1, 2)
                full_v = new_v.transpose(1, 2)
            updated_kv_cache = torch.stack([new_k, new_v], dim=0)

        attn_out = torch.nn.functional.scaled_dot_product_attention(
            full_q, full_k, full_v
        )
        attn_out = attn_out.transpose(1, 2).reshape(batch_size, seq_len, self.dim)
        x = x + self.o_proj(attn_out) * mods[2].squeeze(2)

        cq = (
            self.cross_q(x)
            .view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        ck = (
            self.cross_k(context)
            .view(batch_size, context.shape[1], self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        cv = (
            self.cross_v(context)
            .view(batch_size, context.shape[1], self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        cross_out = (
            torch.nn.functional.scaled_dot_product_attention(cq, ck, cv)
            .transpose(1, 2)
            .reshape(batch_size, seq_len, self.dim)
        )
        x = x + self.cross_o(cross_out)
        ffn_in = self.norm2(x) * (1.0 + mods[4].squeeze(2)) + mods[3].squeeze(2)
        x = x + self.ffn(ffn_in) * mods[5].squeeze(2)
        return x, updated_kv_cache

    forward = wrap_causal_wan_block_forward(_raw_forward)


class _RealCausalDiT(nn.Module):
    """Small real CausalWanModel exercising the patched _forward_blocks/_forward_inference."""

    def __init__(
        self,
        *,
        in_dim: int = 8,
        out_dim: int = 8,
        dim: int = 32,
        num_heads: int = 4,
        num_layers: int = 2,
        freq_dim: int = 16,
        text_dim: int = 24,
        text_len: int = 12,
        clip_dim: int = 16,
        action_dim: int = 32,
        state_dim: int = 64,
        num_frame_per_block: int = 2,
    ) -> None:
        super().__init__()
        self.model_type: str = "t2v"
        self.concat_first_frame_latent: bool = False
        self.patch_size: tuple[int, int, int] = (1, 2, 2)
        self.in_dim: int = in_dim
        self.out_dim: int = out_dim
        self.dim: int = dim
        self.num_heads: int = num_heads
        self.num_layers: int = num_layers
        self.freq_dim: int = freq_dim
        self.text_len: int = text_len
        self.action_dim: int = action_dim
        self.num_frame_per_block: int = num_frame_per_block
        self.gradient_checkpointing: bool = False
        self.gradient_checkpointing_use_reentrant: bool = False

        self.patch_embedding: nn.Conv3d = nn.Conv3d(
            in_dim, dim, kernel_size=self.patch_size, stride=self.patch_size
        )
        self.time_embedding: nn.Sequential = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.time_projection: nn.Sequential = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim * 6),
        )
        self.text_embedding: nn.Sequential = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.img_emb: nn.Linear = nn.Linear(clip_dim, dim)
        self.action_encoder: _RealActionEncoder = _RealActionEncoder(action_dim, dim)
        self.state_encoder: _RealStateEncoder = _RealStateEncoder(state_dim, dim)
        self.action_decoder: _RealActionDecoder = _RealActionDecoder(dim, action_dim)
        self.blocks: nn.ModuleList = nn.ModuleList(
            [
                _RealCausalWanBlock(dim=dim, num_heads=num_heads)
                for _ in range(num_layers)
            ]
        )
        patch_prod = math.prod(self.patch_size)
        self.head: _RealVideoHead = _RealVideoHead(dim, out_dim, patch_prod)

        head_dim = dim // num_heads
        self.register_buffer("freqs_action", torch.zeros(32, head_dim // 2))
        self.register_buffer("freqs_state", torch.zeros(8, head_dim // 2))

        # Bind the production patched methods directly onto this real nn.Module.
        self._forward_blocks = MethodType(_forward_blocks, self)
        self._forward_inference = MethodType(_forward_inference, self)

    def set_gradient_checkpointing(
        self, enabled: bool, *, use_reentrant: bool = False
    ) -> None:
        self.gradient_checkpointing = enabled
        self.gradient_checkpointing_use_reentrant = use_reentrant
        for block in self.blocks:
            assert isinstance(block, _RealCausalWanBlock)
            block.gradient_checkpointing = enabled
            block.gradient_checkpointing_use_reentrant = use_reentrant

    def _create_freqs(
        self,
        grid_size: torch.Tensor,
        start_frame: int,
    ) -> torch.Tensor:
        del start_frame
        num_tokens = int(math.prod(grid_size.tolist()))
        head_dim = self.dim // self.num_heads
        return torch.zeros(
            (num_tokens, 1, head_dim // 2),
            device=self.patch_embedding.weight.device,
            dtype=self.patch_embedding.weight.dtype,
        )

    def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        grid = grid_size.tolist()
        assert x.shape[1] == math.prod(grid)
        x = x.view(batch_size, *grid, *self.patch_size, self.out_dim)
        x = torch.einsum("bfhwpqrc->bcfphqwr", x)
        return x.reshape(
            batch_size,
            self.out_dim,
            *(dim_size * patch for dim_size, patch in zip(grid, self.patch_size)),
        )

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        *,
        action: torch.Tensor | None,
        timestep_action: torch.Tensor | None,
        state: torch.Tensor | None,
        embodiment_id: torch.Tensor | None,
        context: torch.Tensor,
        seq_len: int,
        y: torch.Tensor | None,
        clip_feature: torch.Tensor | None,
        kv_cache: list[torch.Tensor],
        crossattn_cache: list[torch.Tensor] | None,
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
        return self._forward_inference(
            x=x,
            timestep=timestep,
            context=context,
            seq_len=seq_len,
            kv_cache=kv_cache,
            crossattn_cache=crossattn_cache,
            current_start_frame=current_start_frame,
            y=y,
            clip_feature=clip_feature,
            action=action,
            timestep_action=timestep_action,
            state=state,
            embodiment_id=embodiment_id,
            return_hidden_states=return_hidden_states,
            return_state_emb=return_state_emb,
        )


class _FSDP2GuardedStateEncoder(nn.Module):
    """State encoder wrapper that fails if called outside its parent's forward()."""

    def __init__(
        self,
        inner: _RealStateEncoder,
        is_unsharded: Callable[[], bool],
    ) -> None:
        super().__init__()
        self.inner: _RealStateEncoder = inner
        self._is_unsharded: Callable[[], bool] = is_unsharded
        self.call_count: int = 0

    def forward(
        self,
        state: torch.Tensor,
        embodiment_id: torch.Tensor,
    ) -> torch.Tensor:
        if not self._is_unsharded():
            raise RuntimeError(
                "aten.index.Tensor: got mixed torch.Tensor and DTensor "
                "(state_encoder called while CausalWanModel is resharded)."
            )
        self.call_count += 1
        return self.inner(state, embodiment_id)


class _FSDP2ReshardedCausalDiT(_RealCausalDiT):
    """Real CausalDiT that enforces FSDP2 reshard_after_forward around forward()."""

    def __init__(self, **kwargs: int) -> None:
        super().__init__(**kwargs)
        self.unsharded: bool = False
        raw_state_encoder = self.state_encoder
        assert isinstance(raw_state_encoder, _RealStateEncoder)
        self.guarded_state_encoder: _FSDP2GuardedStateEncoder = (
            _FSDP2GuardedStateEncoder(raw_state_encoder, lambda: self.unsharded)
        )
        self.state_encoder = self.guarded_state_encoder

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        *,
        action: torch.Tensor | None,
        timestep_action: torch.Tensor | None,
        state: torch.Tensor | None,
        embodiment_id: torch.Tensor | None,
        context: torch.Tensor,
        seq_len: int,
        y: torch.Tensor | None,
        clip_feature: torch.Tensor | None,
        kv_cache: list[torch.Tensor],
        crossattn_cache: list[torch.Tensor] | None,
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
        self.unsharded = True
        try:
            return super().forward(
                x,
                timestep,
                action=action,
                timestep_action=timestep_action,
                state=state,
                embodiment_id=embodiment_id,
                context=context,
                seq_len=seq_len,
                y=y,
                clip_feature=clip_feature,
                kv_cache=kv_cache,
                crossattn_cache=crossattn_cache,
                current_start_frame=current_start_frame,
                return_hidden_states=return_hidden_states,
                return_state_emb=return_state_emb,
            )
        finally:
            self.unsharded = False


class _RealFrozenTextEncoder(nn.Module):
    """Frozen token-to-embedding encoder tracking forward invocations."""

    def __init__(self, vocab_size: int, text_dim: int) -> None:
        super().__init__()
        self.embedding: nn.Embedding = nn.Embedding(vocab_size, text_dim)
        self.proj: nn.Linear = nn.Linear(text_dim, text_dim)
        self.call_count: int = 0
        self.call_batch_sizes: list[int] = []
        self.requires_grad_(False)
        self.eval()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        del attention_mask
        self.call_count += 1
        self.call_batch_sizes.append(int(input_ids.shape[0]))
        return self.proj(self.embedding(input_ids))


class _HybridTrainableFrozenModel(nn.Module):
    """Real model mixing trainable weights, frozen encoder weights, and a buffer."""

    def __init__(self) -> None:
        super().__init__()
        self.trainable_dit: nn.Linear = nn.Linear(4, 3)
        self.value_head: nn.Linear = nn.Linear(4, 1)
        self.frozen_encoder: nn.Linear = nn.Linear(4, 4)
        self.frozen_encoder.requires_grad_(False)
        self.register_buffer("scale_buffer", torch.ones(4, dtype=torch.float32))


class _LegacyExportEngine:
    """Real engine object whose export_weights omits trainable_only."""

    def __init__(self, model: nn.Module) -> None:
        self.model: nn.Module = model
        self.calls: list[tuple[bool, bool | None]] = []

    def export_weights(
        self,
        *,
        cpu_offload: bool,
        full_state_dict: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        self.calls.append((cpu_offload, full_state_dict))
        return dict(self.model.state_dict())


class _TrainableOnlyExportEngine:
    """Real engine object whose export_weights supports trainable_only."""

    def __init__(self, model: nn.Module) -> None:
        self.model: nn.Module = model
        self.calls: list[tuple[bool, bool]] = []

    def export_weights(
        self,
        *,
        cpu_offload: bool,
        full_state_dict: bool | None = None,
        trainable_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        del full_state_dict
        self.calls.append((cpu_offload, trainable_only))
        state = dict(self.model.state_dict())
        if not trainable_only:
            return state
        keep_keys = set(collect_param_names_need_sync(self.model))
        return {key: tensor for key, tensor in state.items() if key in keep_keys}


def test_shifted_sigmas_and_timesteps_match_locked_contract() -> None:
    sigmas, timesteps = build_shifted_sigmas(
        num_steps=4, sigma_shift=5.0, device=torch.device("cpu")
    )
    expected_sigmas = torch.tensor(
        [1.0, 15.0 / 16.0, 5.0 / 6.0, 5.0 / 8.0, 0.0], dtype=torch.float32
    )
    expected_timesteps = torch.tensor([1000, 938, 833, 625], dtype=torch.int64)
    torch.testing.assert_close(sigmas, expected_sigmas, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(timesteps, expected_timesteps)


@pytest.mark.parametrize("compute_dtype", [torch.float32, torch.bfloat16])
def test_flow_sde_rollout_and_replay_logprob_consistency(
    compute_dtype: torch.dtype,
) -> None:
    torch.manual_seed(17)
    batch_size = 3
    dim = 32
    dit = _RealCausalDiT(dim=dim, num_heads=4, num_layers=2).to(dtype=compute_dtype)
    value_head = ValueHead(
        input_dim=dim * 2,
        hidden_sizes=(64, 32, 16),
        output_dim=1,
        activation="relu",
        bias_last=True,
    ).to(dtype=compute_dtype)
    rl_config = DreamZeroRLConfig(
        add_value_head=True,
        noise_method="flow_sde",
        noise_level=0.5,
        joint_logprob=False,
        ignore_last=False,
        detach_critic_input=True,
        denoising_steps=4,
        sigma_shift=5.0,
        cfg_scale=1.0,
        env_action_dim=7,
    )

    first_frame_latent = torch.randn(batch_size, 8, 1, 4, 6, dtype=compute_dtype)
    prompt_embs = torch.randn(batch_size, 12, 24, dtype=compute_dtype)
    clip_feas = torch.randn(batch_size, 5, 16, dtype=compute_dtype)
    state = torch.randn(batch_size, 1, 64, dtype=compute_dtype)
    embodiment_id = torch.zeros(batch_size, dtype=torch.int64)

    with torch.no_grad():
        rollout = sample_flow_sde_rollout(
            dit_model=dit,
            value_head=value_head,
            rl_config=rl_config,
            first_frame_latent=first_frame_latent,
            prompt_embs=prompt_embs,
            clip_feas=clip_feas,
            state=state,
            embodiment_id=embodiment_id,
            action_horizon=16,
            action_chunk=16,
            env_action_dim=7,
            mode="train",
            compute_values=True,
        )

    assert rollout.action_pred.shape == (batch_size, 16, 32)
    assert rollout.chains.shape == (batch_size, 5, 16, 32)
    assert rollout.denoise_inds.shape == (batch_size, 4)
    assert rollout.video_x_t.shape == (batch_size, 1, 2, 8, 4, 6)
    assert rollout.prev_logprobs.shape == (batch_size, 4, 16, 7)
    assert rollout.prev_logprobs.dtype == torch.float32
    assert rollout.prev_values.shape == (batch_size, 1)
    assert rollout.prev_values.dtype == torch.float32

    # Only the selected stochastic step per sample has non-zero rollout logprob.
    for row_idx in range(batch_size):
        chosen_step = int(rollout.denoise_inds[row_idx, 0].item())
        assert 0 <= chosen_step < 4
        for step_idx in range(4):
            step_lp = rollout.prev_logprobs[row_idx, step_idx]
            if step_idx == chosen_step:
                assert torch.isfinite(step_lp).all()
                assert step_lp.abs().sum().item() > 0.0
            else:
                assert torch.equal(step_lp, torch.zeros_like(step_lp))

    # Shuffle batch order to emulate PPO micro-batching across independent chunks.
    perm = torch.tensor([2, 0, 1], dtype=torch.long)
    replayed = replay_flow_sde_forward(
        dit_model=dit,
        value_head=value_head,
        rl_config=rl_config,
        first_frame_latent=first_frame_latent[perm],
        prompt_embs=prompt_embs[perm],
        clip_feas=clip_feas[perm],
        video_x_t=rollout.video_x_t[perm],
        chains=rollout.chains[perm],
        denoise_inds=rollout.denoise_inds[perm],
        state=state[perm],
        embodiment_id=embodiment_id[perm],
        action_chunk=16,
        env_action_dim=7,
        compute_values=True,
        compute_entropy=True,
        prev_logprobs=rollout.prev_logprobs[perm],
    )

    logprobs = replayed["logprobs"]
    prev_logprobs = replayed["prev_logprobs"]
    values = replayed["values"]
    entropy = replayed["entropy"]
    assert logprobs is not None
    assert prev_logprobs is not None
    assert values is not None
    assert entropy is not None

    assert logprobs.shape == (batch_size, 16, 7)
    assert prev_logprobs.shape == (batch_size, 16, 7)
    assert values.shape == (batch_size,)
    assert entropy.shape == (batch_size, 16, 7)
    assert logprobs.dtype == torch.float32
    assert prev_logprobs.dtype == torch.float32
    assert values.dtype == torch.float32
    assert entropy.dtype == torch.float32

    max_lp_err = (logprobs - prev_logprobs).abs().max().item()
    max_val_err = (values - rollout.prev_values[perm].squeeze(-1)).abs().max().item()
    assert max_lp_err < 1e-4, f"Expected logprob replay error < 1e-4, got {max_lp_err}"
    assert max_val_err < 1e-4, f"Expected value replay error < 1e-4, got {max_val_err}"


def test_value_head_shape_and_detach_critic_input_isolation() -> None:
    torch.manual_seed(29)
    # Verify exact 5B locked ValueHead architecture dimensions (6144 -> 1024 -> 512 -> 256 -> 1).
    full_vh = ValueHead(
        input_dim=6144,
        hidden_sizes=(1024, 512, 256),
        output_dim=1,
        activation="relu",
        bias_last=True,
    )
    linear_shapes = [
        (module.in_features, module.out_features)
        for module in full_vh.modules()
        if isinstance(module, nn.Linear)
    ]
    assert linear_shapes == [(6144, 1024), (1024, 512), (512, 256), (256, 1)]
    full_out = full_vh(torch.randn(2, 6144))
    assert full_out.shape == (2, 1)

    # Verify detach_critic_input=True isolates DiT from value loss while preserving policy grads.
    dim = 32
    dit = _RealCausalDiT(dim=dim, num_heads=4, num_layers=2)
    value_head = ValueHead(
        input_dim=dim * 2,
        hidden_sizes=(64, 32, 16),
        output_dim=1,
        activation="relu",
        bias_last=True,
    )
    rl_detached = DreamZeroRLConfig(
        add_value_head=True,
        detach_critic_input=True,
        denoising_steps=4,
        env_action_dim=7,
    )
    first_frame_latent = torch.randn(2, 8, 1, 4, 6)
    prompt_embs = torch.randn(2, 12, 24)
    clip_feas = torch.randn(2, 5, 16)
    state = torch.randn(2, 1, 64)
    embodiment_id = torch.zeros(2, dtype=torch.int64)

    with torch.no_grad():
        rollout = sample_flow_sde_rollout(
            dit_model=dit,
            value_head=value_head,
            rl_config=rl_detached,
            first_frame_latent=first_frame_latent,
            prompt_embs=prompt_embs,
            clip_feas=clip_feas,
            state=state,
            embodiment_id=embodiment_id,
            action_horizon=16,
            action_chunk=16,
            env_action_dim=7,
            mode="train",
        )

    out_detached = replay_flow_sde_forward(
        dit_model=dit,
        value_head=value_head,
        rl_config=rl_detached,
        first_frame_latent=first_frame_latent,
        prompt_embs=prompt_embs,
        clip_feas=clip_feas,
        video_x_t=rollout.video_x_t,
        chains=rollout.chains,
        denoise_inds=rollout.denoise_inds,
        state=state,
        embodiment_id=embodiment_id,
        action_chunk=16,
        env_action_dim=7,
        compute_values=True,
        prev_logprobs=rollout.prev_logprobs,
    )
    values = out_detached["values"]
    assert values is not None and values.shape == (2,)
    (values.square().mean()).backward()

    assert all(
        param.grad is not None
        and torch.isfinite(param.grad).all()
        and param.grad.abs().sum().item() > 0.0
        for param in value_head.parameters()
    )
    assert all(param.grad is None for param in dit.parameters())

    # Policy loss still drives gradients into DiT without affecting value_head.
    dit.zero_grad(set_to_none=True)
    value_head.zero_grad(set_to_none=True)
    out_policy = replay_flow_sde_forward(
        dit_model=dit,
        value_head=value_head,
        rl_config=rl_detached,
        first_frame_latent=first_frame_latent,
        prompt_embs=prompt_embs,
        clip_feas=clip_feas,
        video_x_t=rollout.video_x_t,
        chains=rollout.chains,
        denoise_inds=rollout.denoise_inds,
        state=state,
        embodiment_id=embodiment_id,
        action_chunk=16,
        env_action_dim=7,
        compute_values=True,
        prev_logprobs=rollout.prev_logprobs,
    )
    logprobs = out_policy["logprobs"]
    assert logprobs is not None
    (-logprobs.mean()).backward()
    assert dit.action_decoder.proj.weight.grad is not None
    assert dit.action_decoder.proj.weight.grad.abs().sum().item() > 0.0
    assert all(param.grad is None for param in value_head.parameters())

    # With detach_critic_input=False, critic loss flows into DiT state_encoder and blocks.
    dit.zero_grad(set_to_none=True)
    value_head.zero_grad(set_to_none=True)
    rl_attached = DreamZeroRLConfig(
        add_value_head=True,
        detach_critic_input=False,
        denoising_steps=4,
        env_action_dim=7,
    )
    out_attached = replay_flow_sde_forward(
        dit_model=dit,
        value_head=value_head,
        rl_config=rl_attached,
        first_frame_latent=first_frame_latent,
        prompt_embs=prompt_embs,
        clip_feas=clip_feas,
        video_x_t=rollout.video_x_t,
        chains=rollout.chains,
        denoise_inds=rollout.denoise_inds,
        state=state,
        embodiment_id=embodiment_id,
        action_chunk=16,
        env_action_dim=7,
        compute_values=True,
        prev_logprobs=rollout.prev_logprobs,
    )
    attached_values = out_attached["values"]
    assert attached_values is not None
    (attached_values.square().mean()).backward()
    assert dit.state_encoder.proj.weight.grad is not None
    assert dit.state_encoder.proj.weight.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_gradient_checkpointing_kv_cache_and_prompt_cache_backward(
    use_reentrant: bool,
) -> None:
    torch.manual_seed(41)
    dim = 32
    dit = _RealCausalDiT(dim=dim, num_heads=4, num_layers=2)
    dit.set_gradient_checkpointing(True, use_reentrant=use_reentrant)
    value_head = ValueHead(
        input_dim=dim * 2,
        hidden_sizes=(64, 32, 16),
        output_dim=1,
        activation="relu",
        bias_last=True,
    )
    text_encoder = _RealFrozenTextEncoder(vocab_size=64, text_dim=24)
    prompt_cache = PromptEmbeddingCache(maxsize=16)

    text_ids = torch.tensor(
        [
            [1, 5, 9, 12, 0, 0, 0, 0, 0, 0, 0, 0],
            [2, 7, 11, 13, 19, 23, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.int64,
    )
    text_mask = torch.tensor(
        [
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.int64,
    )

    # First call populates LRU cache; per-row padding tokens must be zeroed.
    prompt_embs = prompt_cache.encode_batch(
        text=text_ids,
        text_attention_mask=text_mask,
        text_encoder=text_encoder,
        target_device=torch.device("cpu"),
        target_dtype=torch.float32,
    )
    assert text_encoder.call_count == 1
    assert torch.equal(prompt_embs[0, 4:], torch.zeros_like(prompt_embs[0, 4:]))
    assert torch.equal(prompt_embs[1, 6:], torch.zeros_like(prompt_embs[1, 6:]))
    assert prompt_embs[1, 5].abs().sum().item() > 0.0

    # Second call with reversed rows hits LRU cache with zero encoder invocations.
    rev = torch.tensor([1, 0], dtype=torch.long)
    prompt_embs_hit = prompt_cache.encode_batch(
        text=text_ids[rev],
        text_attention_mask=text_mask[rev],
        text_encoder=text_encoder,
        target_device=torch.device("cpu"),
        target_dtype=torch.float32,
    )
    assert text_encoder.call_count == 1
    torch.testing.assert_close(prompt_embs_hit, prompt_embs[rev])

    first_frame_latent = torch.randn(2, 8, 1, 4, 6)
    clip_feas = torch.randn(2, 5, 16)
    state = torch.randn(2, 1, 64)
    embodiment_id = torch.zeros(2, dtype=torch.int64)
    rl_config = DreamZeroRLConfig(
        add_value_head=True,
        detach_critic_input=True,
        denoising_steps=4,
        env_action_dim=7,
    )

    # Verify Stage-1 kv_cache is never mutated in place across Stage-2 replay.
    with torch.no_grad():
        frame0_kv, _ = run_frame0_prefill(
            dit_model=dit,
            first_frame_latent=first_frame_latent,
            prompt_embs=prompt_embs,
            clip_feas=clip_feas,
        )
        kv_snapshots = [tensor.clone() for tensor in frame0_kv]
        rollout = sample_flow_sde_rollout(
            dit_model=dit,
            value_head=value_head,
            rl_config=rl_config,
            first_frame_latent=first_frame_latent,
            prompt_embs=prompt_embs,
            clip_feas=clip_feas,
            state=state,
            embodiment_id=embodiment_id,
            action_horizon=16,
            action_chunk=16,
            env_action_dim=7,
            mode="train",
        )
        for original, snapshot in zip(frame0_kv, kv_snapshots):
            torch.testing.assert_close(original, snapshot)

    replayed = replay_flow_sde_forward(
        dit_model=dit,
        value_head=value_head,
        rl_config=rl_config,
        first_frame_latent=first_frame_latent,
        prompt_embs=prompt_embs,
        clip_feas=clip_feas,
        video_x_t=rollout.video_x_t,
        chains=rollout.chains,
        denoise_inds=rollout.denoise_inds,
        state=state,
        embodiment_id=embodiment_id,
        action_chunk=16,
        env_action_dim=7,
        compute_values=True,
        prev_logprobs=rollout.prev_logprobs,
    )
    logprobs = replayed["logprobs"]
    values = replayed["values"]
    assert logprobs is not None and values is not None
    loss = -logprobs.mean() + 0.5 * values.square().mean()
    loss.backward()

    # Trainable action-path DiT modules and value_head must receive finite non-zero grads.
    for name, param in dit.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite grad in {name}"
    assert dit.patch_embedding.weight.grad is not None
    assert dit.patch_embedding.weight.grad.abs().sum().item() > 0.0
    assert dit.action_encoder.action_proj.weight.grad is not None
    assert dit.action_encoder.action_proj.weight.grad.abs().sum().item() > 0.0
    assert dit.action_decoder.proj.weight.grad is not None
    assert dit.action_decoder.proj.weight.grad.abs().sum().item() > 0.0
    for block in dit.blocks:
        assert isinstance(block, _RealCausalWanBlock)
        assert block.q_proj.weight.grad is not None
        assert block.q_proj.weight.grad.abs().sum().item() > 0.0
    for param in value_head.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert param.grad.abs().sum().item() > 0.0
    # Frozen text encoder stays untouched by autograd.
    assert all(param.grad is None for param in text_encoder.parameters())


def test_patch_builder_accepts_trainable_only_state_dict() -> None:
    model = _HybridTrainableFrozenModel()
    full_state = dict(model.state_dict())
    ordered_keys = list(full_state.keys())
    original_shapes = {key: tensor.shape for key, tensor in full_state.items()}
    param_names_need_sync = collect_param_names_need_sync(model)
    assert "frozen_encoder.weight" not in param_names_need_sync
    assert "trainable_dit.weight" in param_names_need_sync
    assert "value_head.weight" in param_names_need_sync
    assert "scale_buffer" in param_names_need_sync

    trainable_only_state = {key: full_state[key] for key in param_names_need_sync}
    assert set(trainable_only_state.keys()) < set(ordered_keys)

    for builder_cls in (CPUSnapshotPatchBuilder, GPUSnapshotPatchBuilder):
        builder = builder_cls(
            snapshot=None,
            ordered_keys=ordered_keys,
            param_names_need_sync=param_names_need_sync,
            original_shapes=original_shapes,
            transport_device=torch.device("cpu"),
            delta_encoding=True,
        )
        patch = builder.create_patch(trainable_only_state, version=1)
        assert isinstance(patch, EmptyWeightPatch)

        # Missing a required trainable key must still raise ValueError.
        missing_sync_state = {
            key: value
            for key, value in trainable_only_state.items()
            if key != "value_head.weight"
        }
        with pytest.raises(ValueError, match="State dict keys do not match"):
            builder.create_patch(missing_sync_state, version=2)

        # Unexpected key outside receiver ordered_keys must still raise ValueError.
        extra_key_state = dict(trainable_only_state)
        extra_key_state["unexpected.weight"] = torch.zeros(1)
        with pytest.raises(ValueError, match="State dict keys do not match"):
            builder.create_patch(extra_key_state, version=3)


def test_loongforge_get_rollout_state_dict_trainable_only_compat() -> None:
    pytest.importorskip("loongforge")
    from rlinf.workers.actor.loongforge_actor_worker import LoongForgeEmbodiedActor

    model = _HybridTrainableFrozenModel()

    # Case 1: engine supports trainable_only + PatchWeightSyncer filters frozen params
    # on both CPU snapshot (DreamZero) and CUDA snapshot (GR00T-N1.7).
    actor_new = LoongForgeEmbodiedActor.__new__(LoongForgeEmbodiedActor)
    engine_new = _TrainableOnlyExportEngine(model)
    actor_new.engine = engine_new
    for snapshot_device in ("cpu", "cuda"):
        actor_new.weight_syncer = PatchWeightSyncer(
            snapshot_device=snapshot_device,
            transport_device="cpu",
            delta_encoding=True,
            compression_algorithm="none",
            init_sync_enabled=True,
            init_sync_prefixes=None,
        )
        exported_filtered = actor_new.get_rollout_state_dict()
        assert engine_new.calls[-1] == (False, True)
        assert "frozen_encoder.weight" not in exported_filtered
        assert "trainable_dit.weight" in exported_filtered

    # Case 2: PatchWeightSyncer with explicit init_sync_prefixes keeps full export.
    actor_new.weight_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
        init_sync_enabled=True,
        init_sync_prefixes=["frozen_encoder"],
    )
    exported_prefixed = actor_new.get_rollout_state_dict()
    assert engine_new.calls[-1] == (False, False)
    assert "frozen_encoder.weight" in exported_prefixed

    # Case 3: BucketWeightSyncer keeps full export.
    actor_new.weight_syncer = BucketWeightSyncer(
        bucket_size=1024, bucket_dtype=None, bucket_device="cpu"
    )
    exported_bucket = actor_new.get_rollout_state_dict()
    assert engine_new.calls[-1] == (False, False)
    assert "frozen_encoder.weight" in exported_bucket

    # Case 4: legacy engine without trainable_only parameter still works cleanly.
    actor_legacy = LoongForgeEmbodiedActor.__new__(LoongForgeEmbodiedActor)
    engine_legacy = _LegacyExportEngine(model)
    actor_legacy.engine = engine_legacy
    actor_legacy.weight_syncer = PatchWeightSyncer(
        snapshot_device="cpu",
        transport_device="cpu",
        delta_encoding=True,
        compression_algorithm="none",
        init_sync_enabled=True,
        init_sync_prefixes=None,
    )
    exported_legacy = actor_legacy.get_rollout_state_dict()
    assert engine_legacy.calls == [(False, None)]
    assert set(exported_legacy.keys()) == set(model.state_dict().keys())


@pytest.mark.parametrize("detach_critic_input", [True, False])
def test_fsdp2_reshard_guard_no_external_state_encoder_call_and_grad_parity(
    detach_critic_input: bool,
) -> None:
    torch.manual_seed(53)
    dim = 32
    dit = _FSDP2ReshardedCausalDiT(dim=dim, num_heads=4, num_layers=2)
    value_head = ValueHead(
        input_dim=dim * 2,
        hidden_sizes=(64, 32, 16),
        output_dim=1,
        activation="relu",
        bias_last=True,
    )
    # Reference unguarded DiT with identical weights to verify exact numerical & grad parity.
    ref_dit = _RealCausalDiT(dim=dim, num_heads=4, num_layers=2)
    ref_dit.load_state_dict(
        {
            key.replace("guarded_state_encoder.inner.", "state_encoder."): value
            for key, value in dit.state_dict().items()
            if not key.startswith("state_encoder.")
        }
    )
    ref_vh = ValueHead(
        input_dim=dim * 2,
        hidden_sizes=(64, 32, 16),
        output_dim=1,
        activation="relu",
        bias_last=True,
    )
    ref_vh.load_state_dict(value_head.state_dict())

    rl_config = DreamZeroRLConfig(
        add_value_head=True,
        detach_critic_input=detach_critic_input,
        denoising_steps=4,
        env_action_dim=7,
    )
    first_frame_latent = torch.randn(2, 8, 1, 4, 6)
    prompt_embs = torch.randn(2, 12, 24)
    clip_feas = torch.randn(2, 5, 16)
    state = torch.randn(2, 1, 64)
    embodiment_id = torch.zeros(2, dtype=torch.int64)

    # Confirm the guard actually rejects external state_encoder calls outside forward().
    with pytest.raises(RuntimeError, match="resharded"):
        dit.state_encoder(state, embodiment_id)

    # 1. Rollout never touches state_encoder outside forward() and runs it once per step.
    with torch.no_grad():
        rollout = sample_flow_sde_rollout(
            dit_model=dit,
            value_head=value_head,
            rl_config=rl_config,
            first_frame_latent=first_frame_latent,
            prompt_embs=prompt_embs,
            clip_feas=clip_feas,
            state=state,
            embodiment_id=embodiment_id,
            action_horizon=16,
            action_chunk=16,
            env_action_dim=7,
            mode="train",
            compute_values=True,
        )
    assert dit.guarded_state_encoder.call_count == 4

    # 2. Stage-1 value-only path (predict_value_batch) also stays inside dit_model.forward()
    #    and leaves frame0_hidden identical to return_state_emb=False.
    dit.guarded_state_encoder.call_count = 0
    with torch.no_grad():
        plain_out = run_frame0_prefill(
            dit_model=dit,
            first_frame_latent=first_frame_latent,
            prompt_embs=prompt_embs,
            clip_feas=clip_feas,
        )
        assert len(plain_out) == 2
        _, plain_hidden = plain_out
        assert dit.guarded_state_encoder.call_count == 0

        stage1_out = run_frame0_prefill(
            dit_model=dit,
            first_frame_latent=first_frame_latent,
            prompt_embs=prompt_embs,
            clip_feas=clip_feas,
            state=state,
            embodiment_id=embodiment_id,
            return_state_emb=True,
        )
        assert len(stage1_out) == 3
        _, stage1_hidden, stage1_state_emb = stage1_out
        assert dit.guarded_state_encoder.call_count == 1
        torch.testing.assert_close(stage1_hidden, plain_hidden, atol=0.0, rtol=0.0)
        stage1_values = compute_critic_values(
            dit_model=dit,
            value_head=value_head,
            frame0_hidden=stage1_hidden,
            state=state,
            embodiment_id=embodiment_id,
            detach_critic_input=detach_critic_input,
            state_emb=stage1_state_emb,
        )
        torch.testing.assert_close(
            stage1_values, rollout.prev_values, atol=1e-6, rtol=0.0
        )

    # 3. Replay never calls state_encoder outside forward(), executes it only once (Stage-2),
    #    and matches direct compute_critic_values(..., state_emb=None) in values & gradients.
    dit.guarded_state_encoder.call_count = 0
    replayed = replay_flow_sde_forward(
        dit_model=dit,
        value_head=value_head,
        rl_config=rl_config,
        first_frame_latent=first_frame_latent,
        prompt_embs=prompt_embs,
        clip_feas=clip_feas,
        video_x_t=rollout.video_x_t,
        chains=rollout.chains,
        denoise_inds=rollout.denoise_inds,
        state=state,
        embodiment_id=embodiment_id,
        action_chunk=16,
        env_action_dim=7,
        compute_values=True,
        prev_logprobs=rollout.prev_logprobs,
    )
    assert dit.guarded_state_encoder.call_count == 1
    guarded_lp = replayed["logprobs"]
    guarded_val = replayed["values"]
    assert guarded_lp is not None and guarded_val is not None
    torch.testing.assert_close(
        guarded_val, rollout.prev_values.squeeze(-1), atol=1e-6, rtol=0.0
    )
    (-guarded_lp.mean() + 0.5 * guarded_val.square().mean()).backward()

    # Compare against reference using explicit direct compute_critic_values(state_emb=None).
    ref_dit.zero_grad(set_to_none=True)
    ref_vh.zero_grad(set_to_none=True)
    ref_replayed = replay_flow_sde_forward(
        dit_model=ref_dit,
        value_head=ref_vh,
        rl_config=rl_config,
        first_frame_latent=first_frame_latent,
        prompt_embs=prompt_embs,
        clip_feas=clip_feas,
        video_x_t=rollout.video_x_t,
        chains=rollout.chains,
        denoise_inds=rollout.denoise_inds,
        state=state,
        embodiment_id=embodiment_id,
        action_chunk=16,
        env_action_dim=7,
        compute_values=False,
        prev_logprobs=rollout.prev_logprobs,
    )
    ref_stage1 = run_frame0_prefill(
        dit_model=ref_dit,
        first_frame_latent=first_frame_latent,
        prompt_embs=prompt_embs,
        clip_feas=clip_feas,
    )
    assert len(ref_stage1) == 2
    _, ref_frame0_hidden = ref_stage1
    ref_direct_values = compute_critic_values(
        dit_model=ref_dit,
        value_head=ref_vh,
        frame0_hidden=ref_frame0_hidden,
        state=state,
        embodiment_id=embodiment_id,
        detach_critic_input=detach_critic_input,
        state_emb=None,
    ).squeeze(-1)
    torch.testing.assert_close(guarded_val, ref_direct_values, atol=1e-6, rtol=0.0)

    ref_lp = ref_replayed["logprobs"]
    assert ref_lp is not None
    (-ref_lp.mean() + 0.5 * ref_direct_values.square().mean()).backward()

    assert dit.guarded_state_encoder.inner.proj.weight.grad is not None
    assert ref_dit.state_encoder.proj.weight.grad is not None
    torch.testing.assert_close(
        dit.guarded_state_encoder.inner.proj.weight.grad,
        ref_dit.state_encoder.proj.weight.grad,
        atol=1e-6,
        rtol=1e-5,
    )
    for guarded_param, ref_param in zip(value_head.parameters(), ref_vh.parameters()):
        assert guarded_param.grad is not None and ref_param.grad is not None
        torch.testing.assert_close(
            guarded_param.grad, ref_param.grad, atol=1e-6, rtol=1e-5
        )


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_inside_block_ac_with_outer_fsdp_hooks_and_unchanged_state_dict(
    use_reentrant: bool,
) -> None:
    torch.manual_seed(67)
    dim = 32
    dit_ckpt = _RealCausalDiT(dim=dim, num_heads=4, num_layers=2)
    vh_ckpt = ValueHead(
        input_dim=dim * 2,
        hidden_sizes=(64, 32, 16),
        output_dim=1,
        activation="relu",
        bias_last=True,
    )

    # Verify enabling/disabling AC does not alter state_dict or named_parameters keys.
    keys_before = list(dit_ckpt.state_dict().keys())
    param_names_before = [name for name, _ in dit_ckpt.named_parameters()]
    dit_ckpt.set_gradient_checkpointing(True, use_reentrant=use_reentrant)
    assert list(dit_ckpt.state_dict().keys()) == keys_before
    assert [name for name, _ in dit_ckpt.named_parameters()] == param_names_before
    # Wrapping an already-wrapped block forward is idempotent.
    assert (
        wrap_causal_wan_block_forward(_RealCausalWanBlock.forward)
        is _RealCausalWanBlock.forward
    )

    # Uncheckpointed reference with identical weights.
    dit_ref = _RealCausalDiT(dim=dim, num_heads=4, num_layers=2)
    dit_ref.load_state_dict(dit_ckpt.state_dict())
    dit_ref.set_gradient_checkpointing(False)
    vh_ref = ValueHead(
        input_dim=dim * 2,
        hidden_sizes=(64, 32, 16),
        output_dim=1,
        activation="relu",
        bias_last=True,
    )
    vh_ref.load_state_dict(vh_ckpt.state_dict())

    # Register outer forward_pre_hook / forward_hook on each block to emulate FSDP2
    # fully_shard hooks staying strictly outside block-internal checkpointing.
    pre_hook_counts: list[int] = [0 for _ in dit_ckpt.blocks]
    post_hook_counts: list[int] = [0 for _ in dit_ckpt.blocks]
    for idx, block in enumerate(dit_ckpt.blocks):
        assert isinstance(block, _RealCausalWanBlock)

        def _make_pre_hook(
            block_idx: int,
        ) -> Callable[[nn.Module, tuple[object, ...]], None]:
            def _pre_hook(module: nn.Module, inputs: tuple[object, ...]) -> None:
                del module, inputs
                pre_hook_counts[block_idx] += 1

            return _pre_hook

        def _make_post_hook(
            block_idx: int,
        ) -> Callable[[nn.Module, tuple[object, ...], object], None]:
            def _post_hook(
                module: nn.Module, inputs: tuple[object, ...], output: object
            ) -> None:
                del module, inputs, output
                post_hook_counts[block_idx] += 1

            return _post_hook

        block.register_forward_pre_hook(_make_pre_hook(idx))
        block.register_forward_hook(_make_post_hook(idx))

    rl_config = DreamZeroRLConfig(
        add_value_head=True,
        detach_critic_input=True,
        denoising_steps=4,
        env_action_dim=7,
    )
    first_frame_latent = torch.randn(2, 8, 1, 4, 6)
    prompt_embs = torch.randn(2, 12, 24)
    clip_feas = torch.randn(2, 5, 16)
    state = torch.randn(2, 1, 64)
    embodiment_id = torch.zeros(2, dtype=torch.int64)

    with torch.no_grad():
        rollout = sample_flow_sde_rollout(
            dit_model=dit_ref,
            value_head=vh_ref,
            rl_config=rl_config,
            first_frame_latent=first_frame_latent,
            prompt_embs=prompt_embs,
            clip_feas=clip_feas,
            state=state,
            embodiment_id=embodiment_id,
            action_horizon=16,
            action_chunk=16,
            env_action_dim=7,
            mode="train",
            compute_values=True,
        )

    for block in dit_ckpt.blocks:
        assert isinstance(block, _RealCausalWanBlock)
        block.orig_forward_calls = 0

    out_ckpt = replay_flow_sde_forward(
        dit_model=dit_ckpt,
        value_head=vh_ckpt,
        rl_config=rl_config,
        first_frame_latent=first_frame_latent,
        prompt_embs=prompt_embs,
        clip_feas=clip_feas,
        video_x_t=rollout.video_x_t,
        chains=rollout.chains,
        denoise_inds=rollout.denoise_inds,
        state=state,
        embodiment_id=embodiment_id,
        action_chunk=16,
        env_action_dim=7,
        compute_values=True,
        prev_logprobs=rollout.prev_logprobs,
    )
    ckpt_lp = out_ckpt["logprobs"]
    ckpt_val = out_ckpt["values"]
    assert ckpt_lp is not None and ckpt_val is not None
    (-ckpt_lp.mean() + 0.5 * ckpt_val.square().mean()).backward()

    # Outer FSDP2 hooks run only during forward (Stage-1 + Stage-2 = 2 calls/block),
    # never inside backward recompute, while _raw_forward runs 4 times (2 fwd + 2 recompute).
    assert pre_hook_counts == [2, 2]
    assert post_hook_counts == [2, 2]
    for block in dit_ckpt.blocks:
        assert isinstance(block, _RealCausalWanBlock)
        assert block.orig_forward_calls == 4

    out_ref = replay_flow_sde_forward(
        dit_model=dit_ref,
        value_head=vh_ref,
        rl_config=rl_config,
        first_frame_latent=first_frame_latent,
        prompt_embs=prompt_embs,
        clip_feas=clip_feas,
        video_x_t=rollout.video_x_t,
        chains=rollout.chains,
        denoise_inds=rollout.denoise_inds,
        state=state,
        embodiment_id=embodiment_id,
        action_chunk=16,
        env_action_dim=7,
        compute_values=True,
        prev_logprobs=rollout.prev_logprobs,
    )
    ref_lp = out_ref["logprobs"]
    ref_val = out_ref["values"]
    assert ref_lp is not None and ref_val is not None
    (-ref_lp.mean() + 0.5 * ref_val.square().mean()).backward()

    torch.testing.assert_close(ckpt_lp, ref_lp, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(ckpt_val, ref_val, atol=1e-6, rtol=0.0)
    for (name, ckpt_param), (_, ref_param) in zip(
        dit_ckpt.named_parameters(), dit_ref.named_parameters()
    ):
        if ref_param.grad is None:
            assert ckpt_param.grad is None, f"Unexpected grad on {name}"
        else:
            assert ckpt_param.grad is not None, f"Missing grad on {name}"
            torch.testing.assert_close(
                ckpt_param.grad,
                ref_param.grad,
                atol=1e-6,
                rtol=1e-5,
                msg=f"Grad mismatch on {name}",
            )
    for ckpt_vh_p, ref_vh_p in zip(vh_ckpt.parameters(), vh_ref.parameters()):
        assert ckpt_vh_p.grad is not None and ref_vh_p.grad is not None
        torch.testing.assert_close(ckpt_vh_p.grad, ref_vh_p.grad, atol=1e-6, rtol=1e-5)

    # SFT path (kv_cache=None) bypasses inside-block AC so _forward_train is never double-wrapped.
    block0 = dit_ckpt.blocks[0]
    assert isinstance(block0, _RealCausalWanBlock)
    block0.orig_forward_calls = 0
    sft_x = torch.randn(2, 6, dim, requires_grad=True)
    sft_e = torch.randn(2, 6, 6, dim)
    sft_ctx = torch.randn(2, 12, dim)
    sft_freqs = torch.zeros(6, 1, dim // 8)
    sft_out, sft_kv = block0(
        x=sft_x,
        e=sft_e,
        freqs=sft_freqs,
        freqs_action=dit_ckpt.freqs_action,
        freqs_state=dit_ckpt.freqs_state,
        action_register_length=None,
        context=sft_ctx,
        kv_cache=None,
    )
    assert sft_kv is None
    sft_out.sum().backward()
    assert block0.orig_forward_calls == 1


def test_prompt_embedding_cache_fsdp_sync_and_rollout_isolation() -> None:
    from torch.distributed.fsdp import FSDPModule

    torch.manual_seed(73)
    plain_encoder = _RealFrozenTextEncoder(vocab_size=64, text_dim=24)
    fsdp_encoder = _RealFrozenTextEncoder(vocab_size=64, text_dim=24)
    fsdp_encoder.load_state_dict(plain_encoder.state_dict())
    # Emulate torch.distributed.fsdp.fully_shard's dynamic FSDPModule subclassing.
    fsdp_encoder.__class__ = type(
        "FSDPRealFrozenTextEncoder",
        (FSDPModule, _RealFrozenTextEncoder),
        {},
    )
    assert _module_uses_fsdp(plain_encoder) is False
    assert _module_uses_fsdp(fsdp_encoder) is True

    # Batch of 3 rows with 2 unique prompts ([A, B, A]): must batch misses into ONE call.
    text_ids = torch.tensor(
        [
            [1, 5, 9, 12, 0, 0, 0, 0],
            [2, 7, 11, 13, 19, 23, 0, 0],
            [1, 5, 9, 12, 0, 0, 0, 0],
        ],
        dtype=torch.int64,
    )
    text_mask = torch.tensor(
        [
            [1, 1, 1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 0, 0, 0, 0],
        ],
        dtype=torch.int64,
    )

    # 1. Single-call batching for multiple distinct misses + rollout non-FSDP isolation.
    rollout_cache = PromptEmbeddingCache(maxsize=16)

    def _forbid_distributed_sync(local_hit: bool, device: torch.device) -> bool:
        del local_hit, device
        raise AssertionError("Non-FSDP rollout must never invoke distributed reduction")

    embs_initial = rollout_cache.encode_batch(
        text_ids,
        text_mask,
        plain_encoder,
        target_device=torch.device("cpu"),
        target_dtype=torch.float32,
        sync_across_ranks=False,
        reduce_all_hit=_forbid_distributed_sync,
    )
    assert plain_encoder.call_count == 1
    assert plain_encoder.call_batch_sizes == [2]
    torch.testing.assert_close(embs_initial[0], embs_initial[2], atol=0.0, rtol=0.0)
    assert torch.equal(embs_initial[0, 4:], torch.zeros_like(embs_initial[0, 4:]))
    assert torch.equal(embs_initial[1, 6:], torch.zeros_like(embs_initial[1, 6:]))

    # Local hit with non-FSDP encoder (both sync_across_ranks=False and auto-detect None):
    # 0 encoder invocations and 0 distributed sync calls.
    embs_rollout_hit = rollout_cache.encode_batch(
        text_ids,
        text_mask,
        plain_encoder,
        target_device=torch.device("cpu"),
        target_dtype=torch.float32,
        sync_across_ranks=None,
        reduce_all_hit=_forbid_distributed_sync,
    )
    assert plain_encoder.call_count == 1
    torch.testing.assert_close(embs_rollout_hit, embs_initial, atol=0.0, rtol=0.0)

    # 2. Synchronized FSDP mode: populate cache on first step (local miss -> global miss).
    actor_cache = PromptEmbeddingCache(maxsize=16)
    seen_local_hits: list[bool] = []

    def _simulate_peer_miss(local_hit: bool, device: torch.device) -> bool:
        del device
        seen_local_hits.append(local_hit)
        return False

    def _simulate_all_hit(local_hit: bool, device: torch.device) -> bool:
        del device
        seen_local_hits.append(local_hit)
        return local_hit

    embs_step0 = actor_cache.encode_batch(
        text_ids,
        text_mask,
        fsdp_encoder,
        target_device=torch.device("cpu"),
        target_dtype=torch.float32,
        sync_across_ranks=None,  # auto-detected via FSDPModule
        reduce_all_hit=_simulate_peer_miss,
    )
    assert seen_local_hits == [False]
    assert fsdp_encoder.call_count == 1
    assert fsdp_encoder.call_batch_sizes == [2]
    torch.testing.assert_close(embs_step0, embs_initial, atol=0.0, rtol=0.0)

    # Step 1: this rank has 100% local hit, but another rank missed (global_all_hit=False):
    # must still run text_encoder EXACTLY ONCE with batch size 1 and return cached embeddings.
    embs_peer_miss = actor_cache.encode_batch(
        text_ids,
        text_mask,
        fsdp_encoder,
        target_device=torch.device("cpu"),
        target_dtype=torch.float32,
        sync_across_ranks=True,
        reduce_all_hit=_simulate_peer_miss,
    )
    assert seen_local_hits == [False, True]
    assert fsdp_encoder.call_count == 2
    assert fsdp_encoder.call_batch_sizes == [2, 1]
    torch.testing.assert_close(embs_peer_miss, embs_step0, atol=0.0, rtol=0.0)

    # Step 2: all ranks hit (global_all_hit=True): 0 text_encoder calls.
    embs_all_hit = actor_cache.encode_batch(
        text_ids,
        text_mask,
        fsdp_encoder,
        target_device=torch.device("cpu"),
        target_dtype=torch.float32,
        sync_across_ranks=True,
        reduce_all_hit=_simulate_all_hit,
    )
    assert seen_local_hits == [False, True, True]
    assert fsdp_encoder.call_count == 2
    torch.testing.assert_close(embs_all_hit, embs_step0, atol=0.0, rtol=0.0)


class _EightGpuClusterTopology:
    """Real scheduler NodeGroupInfo holder for offline validate_cfg checks on CPU."""

    def __init__(self, num_accelerators: int = 8) -> None:
        node = NodeInfo(
            node_labels=[],
            node_rank=0,
            ray_id="cpu-test-node",
            node_ip="127.0.0.1",
            num_cpus=64,
            python_interpreter_path="/usr/bin/python3",
            default_env_vars={},
            env_vars={},
            hardware_resources=[
                HardwareResource(
                    type=Accelerator.HW_TYPE,
                    infos=[
                        HardwareInfo(type=Accelerator.HW_TYPE, model="NV_GPU:A800")
                        for _ in range(num_accelerators)
                    ],
                )
            ],
        )
        self._group: NodeGroupInfo = NodeGroupInfo(
            label=NodeGroupInfo.DEFAULT_GROUP_LABEL,
            nodes=[node],
            hardware_type=Accelerator.HW_TYPE,
        )

    def get_node_group(self, label: str | None = None) -> NodeGroupInfo:
        del label
        return self._group


def test_dreamzero_framework_wiring_and_yaml_contracts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert SupportedModel.DREAMZERO in _REPLAY_WITH_PREVIOUS_LOGPROBS

    # Verify stale checkpoint metadata_json_path auto-falls back to experiment_cfg/metadata.json.
    ckpt_dir = tmp_path / "dreamzero_ckpt"
    exp_cfg_dir = ckpt_dir / "experiment_cfg"
    exp_cfg_dir.mkdir(parents=True)
    metadata_file = exp_cfg_dir / "metadata.json"
    metadata_file.write_text("{}", encoding="utf-8")
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "action_horizon": 16,
                "action_head_cfg": {
                    "config": {
                        "dit_version": "/old_cluster/wan22",
                        "skip_component_loading": False,
                        "num_frames": 33,
                        "diffusion_model_cfg": {"max_chunk_size": 4},
                    }
                },
                "embodiment_tag": "libero_sim",
                "metadata_json_path": "/nonexistent/cluster/metadata.json",
            }
        ),
        encoding="utf-8",
    )
    model_cfg = OmegaConf.create(
        {
            "model_type": "dreamzero",
            "model_path": str(ckpt_dir),
            "tokenizer_path": str(tmp_path / "umt5"),
            "action_head_cfg": {"config": {"skip_component_loading": True}},
        }
    )
    validated = validate_dreamzero_model_cfg(model_cfg)
    assert validated["embodiment_tag"] == "libero_sim"
    assert validated["metadata_json_path"] == str(metadata_file)
    assert validated["action_head_cfg"]["config"]["skip_component_loading"] is True

    # Verify both aligned PPO YAML configs lock all 9 cross-repo contract values.
    native_cfg = OmegaConf.load(
        REPO_ROOT / "examples/embodiment/config/libero_spatial_ppo_dreamzero_5b.yaml"
    )
    lf_cfg = OmegaConf.load(
        REPO_ROOT / "examples/embodiment/config/loongforge_ppo_dreamzero_5b.yaml"
    )
    syncer_cfg = OmegaConf.load(
        REPO_ROOT / "examples/embodiment/config/weight_syncer/patch_syncer.yaml"
    )
    assert syncer_cfg.type == "patch"
    assert syncer_cfg.patch.snapshot_device == "cpu"
    assert syncer_cfg.patch.delta_encoding is True
    assert syncer_cfg.patch.init_sync.enabled is True
    assert syncer_cfg.patch.init_sync.prefixes is None

    for cfg in (native_cfg, lf_cfg):
        assert "weight_syncer/patch_syncer@weight_syncer" in list(cfg.defaults)
        assert cfg.algorithm.gamma == pytest.approx(0.99)
        assert cfg.algorithm.gae_lambda == pytest.approx(0.95)
        assert cfg.algorithm.clip_ratio_high == pytest.approx(0.2)
        assert cfg.algorithm.clip_ratio_low == pytest.approx(0.2)
        assert cfg.algorithm.update_epoch == 1
        assert cfg.actor.optim.lr == pytest.approx(5e-6)
        assert cfg.actor.optim.value_lr == pytest.approx(1e-4)
        assert cfg.actor.optim.adam_beta1 == pytest.approx(0.9)
        assert cfg.actor.optim.adam_beta2 == pytest.approx(0.95)
        assert cfg.actor.optim.weight_decay == pytest.approx(0.01)
        assert cfg.actor.optim.clip_grad == pytest.approx(1.0)
        assert cfg.actor.optim.use_fp32_master_params is False
        assert cfg.actor.enable_offload is False
        assert cfg.rollout.enable_offload is False
        assert cfg.actor.compile_model is True
        assert cfg.rollout.enable_torch_compile is True
        assert cfg.actor.gc_after_training is True
        assert cfg.rollout.gc_after_weight_sync is True

    assert native_cfg.actor.training_backend == "fsdp"
    assert native_cfg.actor.model.model_type == "dreamzero"
    assert native_cfg.actor.model.compile_tf_attention is False
    assert native_cfg.actor.model.denoising_steps == 4
    assert native_cfg.actor.model.env_action_dim == 7
    assert native_cfg.actor.model.num_action_chunks == 16
    assert native_cfg.actor.model.rl_head_config.noise_method == "flow_sde"
    assert native_cfg.actor.model.rl_head_config.noise_level == pytest.approx(0.5)
    assert native_cfg.actor.model.rl_head_config.sigma_shift == pytest.approx(5.0)
    assert native_cfg.actor.model.rl_head_config.joint_logprob is False
    assert native_cfg.actor.model.rl_head_config.ignore_last is False
    assert native_cfg.actor.model.rl_head_config.detach_critic_input is True
    assert native_cfg.actor.model.rl_head_config.cfg_scale == pytest.approx(1.0)
    assert native_cfg.actor.model.add_value_head is True
    assert native_cfg.actor.fsdp_config.gradient_checkpointing is True
    assert native_cfg.actor.fsdp_config.gradient_checkpointing_use_reentrant is False
    assert native_cfg.actor.fsdp_config.reshard_after_forward is True

    assert lf_cfg.actor.training_backend == "loongforge"
    assert lf_cfg.actor.model.model_type == "loongforge_dreamzero_libero_wan22_5b"
    assert lf_cfg.actor.model.denoising_steps == 4
    assert lf_cfg.actor.model.action_dim == 7
    assert lf_cfg.actor.model.num_action_chunks == 16
    assert lf_cfg.actor.model.model_options.batch_vae_encode is True
    assert lf_cfg.actor.model.model_options.prompt_emb_cache == "gpu"
    assert lf_cfg.actor.model.model_options.flash_attention_dense is True
    assert lf_cfg.actor.model.model_options.dit_pretrained_path == ""
    assert "text_encoder_pretrained_path" not in lf_cfg.actor.model.model_options
    assert "image_encoder_pretrained_path" not in lf_cfg.actor.model.model_options
    assert "vae_pretrained_path" not in lf_cfg.actor.model.model_options
    assert lf_cfg.actor.model.rl_head_config.noise_method == "flow_sde"
    assert lf_cfg.actor.model.rl_head_config.noise_level == pytest.approx(0.5)
    assert lf_cfg.actor.model.rl_head_config.sigma_shift == pytest.approx(5.0)
    assert lf_cfg.actor.model.rl_head_config.num_inference_steps == 4
    assert lf_cfg.actor.model.rl_head_config.joint_logprob is False
    assert lf_cfg.actor.model.rl_head_config.ignore_last is False
    assert lf_cfg.actor.model.rl_head_config.add_value_head is True
    assert lf_cfg.actor.model.rl_head_config.value_use_state is True
    assert lf_cfg.actor.model.rl_head_config.detach_critic_input is True
    assert lf_cfg.actor.loongforge_config.fp8 is False
    assert lf_cfg.actor.loongforge_config.optimizer == "TorchFusedAdamW"
    assert lf_cfg.actor.loongforge_config.fsdp_forward_prefetch_distance == 1
    assert lf_cfg.actor.loongforge_config.fsdp_backward_prefetch_distance == 1
    assert lf_cfg.actor.loongforge_config.fsdp_reduce_dtype == "bf16"
    assert lf_cfg.actor.loongforge_config.fsdp_reshard_default is True
    assert list(lf_cfg.actor.loongforge_config.fsdp_wrap_modules) == [
        "CausalWanAttentionBlock",
        "WanTextEncoder",
        "VisionTransformer",
    ]
    assert list(
        lf_cfg.actor.loongforge_config.activation_checkpoint_module_patterns
    ) == ["policy.action_head.model.blocks.*"]

    # Compose all 4 updated PPO YAMLs via Hydra and verify validate_cfg passes.
    monkeypatch.setenv("EMBODIED_PATH", str(REPO_ROOT / "examples/embodiment"))
    monkeypatch.setenv("RLINF_LOG_PATH", str(tmp_path / "logs"))
    monkeypatch.setenv("GR00T_CHECKPOINT", str(tmp_path / "gr00t_ckpt"))
    monkeypatch.setenv("GR00T_BACKBONE", str(tmp_path / "gr00t_backbone"))
    from rlinf.scheduler.cluster.cluster import Cluster as RealCluster

    cluster_topology = _EightGpuClusterTopology(num_accelerators=4)

    class _TopologyCluster(RealCluster):
        def __new__(cls, **_kwargs: object) -> _EightGpuClusterTopology:
            return cluster_topology

    monkeypatch.setattr("rlinf.config.Cluster", _TopologyCluster)
    monkeypatch.setattr("rlinf.scheduler.cluster.cluster.Cluster", _TopologyCluster)
    with hydra.initialize_config_dir(
        config_dir=str(REPO_ROOT / "examples/embodiment/config"),
        version_base="1.1",
    ):
        composed_native_dz = hydra.compose(
            config_name="libero_spatial_ppo_dreamzero_5b",
            overrides=[
                f"actor.model.model_path={ckpt_dir}",
                f"actor.model.tokenizer_path={tmp_path / 'umt5'}",
                f"actor.model.metadata_json_path={metadata_file}",
                f"rollout.model.model_path={ckpt_dir}",
            ],
        )
        composed_native_n17 = hydra.compose(
            config_name="libero_spatial_ppo_gr00t_n1d7",
        )
        composed_lf_dz = hydra.compose(
            config_name="loongforge_ppo_dreamzero_5b",
        )
        composed_lf_n17 = hydra.compose(
            config_name="loongforge_ppo_gr00t_n1d7",
        )

    validated_native_dz = validate_cfg(composed_native_dz)
    assert validated_native_dz.weight_syncer.type == "patch"
    assert validated_native_dz.weight_syncer.patch.snapshot_device == "cpu"
    assert validated_native_dz.weight_syncer.patch.init_sync.enabled is True
    assert validated_native_dz.weight_syncer.patch.init_sync.prefixes is None
    assert validated_native_dz.actor.compile_model is True
    assert validated_native_dz.rollout.enable_torch_compile is True
    assert validated_native_dz.actor.gc_after_training is True
    assert validated_native_dz.rollout.gc_after_weight_sync is True
    assert validated_native_dz.actor.optim.use_fp32_master_params is False
    assert validated_native_dz.actor.fsdp_config.strategy == "fsdp2"
    assert validated_native_dz.actor.fsdp_config.reshard_after_forward is True
    assert validated_native_dz.actor.fsdp_config.gradient_checkpointing is True
    assert (
        validated_native_dz.actor.fsdp_config.gradient_checkpointing_use_reentrant
        is False
    )
    assert validated_native_dz.actor.model.model_type == "dreamzero"
    assert validated_native_dz.rollout.model.model_type == "dreamzero"
    assert validated_native_dz.rollout.model.embodiment_tag == "libero_sim"

    validated_native_n17 = validate_cfg(composed_native_n17)
    assert validated_native_n17.weight_syncer.type == "patch"
    assert validated_native_n17.weight_syncer.patch.snapshot_device == "cuda"
    assert validated_native_n17.weight_syncer.patch.init_sync.enabled is True
    assert validated_native_n17.weight_syncer.patch.init_sync.prefixes is None
    assert validated_native_n17.actor.compile_model is True
    assert validated_native_n17.rollout.enable_torch_compile is True
    assert validated_native_n17.actor.gc_after_training is False
    assert validated_native_n17.rollout.gc_after_weight_sync is False
    assert validated_native_n17.actor.optim.use_fp32_master_params is False
    assert validated_native_n17.actor.fsdp_config.strategy == "fsdp2"
    assert validated_native_n17.actor.fsdp_config.reshard_after_forward is False
    assert validated_native_n17.actor.fsdp_config.gradient_checkpointing is False

    pytest.importorskip("loongforge")
    validated_lf_dz = validate_cfg(composed_lf_dz)
    assert validated_lf_dz.weight_syncer.type == "patch"
    assert validated_lf_dz.weight_syncer.patch.snapshot_device == "cpu"
    assert validated_lf_dz.weight_syncer.patch.init_sync.enabled is True
    assert validated_lf_dz.weight_syncer.patch.init_sync.prefixes is None
    assert validated_lf_dz.actor.compile_model is True
    assert validated_lf_dz.rollout.enable_torch_compile is True
    assert validated_lf_dz.actor.gc_after_training is True
    assert validated_lf_dz.rollout.gc_after_weight_sync is True
    assert validated_lf_dz.actor.loongforge_config.optimizer == "TorchFusedAdamW"
    assert validated_lf_dz.actor.loongforge_config.fsdp_reduce_dtype == "bf16"
    assert validated_lf_dz.actor.loongforge_config.fsdp_reshard_default is True

    validated_lf_n17 = validate_cfg(composed_lf_n17)
    assert validated_lf_n17.weight_syncer.type == "patch"
    assert validated_lf_n17.weight_syncer.patch.snapshot_device == "cuda"
    assert validated_lf_n17.weight_syncer.patch.init_sync.enabled is True
    assert validated_lf_n17.weight_syncer.patch.init_sync.prefixes is None
    assert validated_lf_n17.actor.compile_model is True
    assert validated_lf_n17.rollout.enable_torch_compile is True
    assert validated_lf_n17.actor.gc_after_training is False
    assert validated_lf_n17.rollout.gc_after_weight_sync is False
    assert validated_lf_n17.actor.model.model_options.load_bf16 is True
    assert (
        validated_lf_n17.actor.model.model_options.backbone_trainable_params_fp32
        is False
    )
    assert list(validated_lf_n17.actor.loongforge_config.fsdp_wrap_modules) == [
        "BasicTransformerBlock"
    ]
    assert list(
        validated_lf_n17.actor.loongforge_config.fsdp_ignore_frozen_module_classes
    ) == ["Qwen3Backbone"]
    assert (
        validated_lf_n17.actor.loongforge_config.fsdp_ignored_frozen_param_dtype
        == "bf16"
    )
    assert validated_lf_n17.actor.loongforge_config.optimizer == "TorchFusedAdamW"
    assert validated_lf_n17.actor.loongforge_config.fsdp_forward_prefetch_distance == 1
    assert validated_lf_n17.actor.loongforge_config.fsdp_backward_prefetch_distance == 1
    assert validated_lf_n17.actor.loongforge_config.fsdp_reduce_dtype == "bf16"
    assert validated_lf_n17.actor.loongforge_config.fsdp_reshard_default is False
