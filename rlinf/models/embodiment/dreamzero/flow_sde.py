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

"""Flow-SDE sampling, LRU prompt caching, and two-stage DiT replay for DreamZero PPO."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

import torch
from torch import nn
from torch.distributions import Normal

from rlinf.models.embodiment.modules.value_head import ValueHead

ConfigScalar = str | int | float | bool | None
ConfigValue = (
    ConfigScalar
    | list["ConfigValue"]
    | tuple["ConfigValue", ...]
    | dict[str, "ConfigValue"]
)


class CausalDiTProtocol(Protocol):
    """Minimal contract shared by CausalWanModel and real-module test doubles."""

    dim: int
    num_heads: int
    num_layers: int
    action_dim: int
    num_frame_per_block: int
    state_encoder: nn.Module

    def __call__(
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
    ): ...


class TextEncoderProtocol(Protocol):
    """Minimal callable contract for frozen UMT5 text encoders."""

    def __call__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor: ...


@dataclass(frozen=True)
class DreamZeroRLConfig:
    """Locked Flow-SDE PPO configuration for DreamZero Wan2.2-5B."""

    add_value_head: bool = False
    noise_method: Literal["flow_sde", "flow_ode"] = "flow_sde"
    noise_level: float = 0.5
    joint_logprob: bool = False
    ignore_last: bool = False
    detach_critic_input: bool = True
    denoising_steps: int = 4
    sigma_shift: float = 5.0
    cfg_scale: float = 1.0
    env_action_dim: int | None = None
    prompt_cache_size: int = 256
    safe_get_logprob: bool = False
    value_head_hidden_sizes: tuple[int, ...] = (1024, 512, 256)
    value_head_activation: str = "relu"
    value_head_bias_last: bool = True

    def __post_init__(self) -> None:
        if self.denoising_steps <= 0:
            raise ValueError(
                f"Expected denoising_steps > 0, got {self.denoising_steps}."
            )
        if self.sigma_shift <= 0.0:
            raise ValueError(f"Expected sigma_shift > 0, got {self.sigma_shift}.")
        if self.noise_method not in ("flow_sde", "flow_ode"):
            raise ValueError(
                "Expected noise_method in ('flow_sde', 'flow_ode'), "
                f"got {self.noise_method!r}."
            )
        if self.noise_level < 0.0:
            raise ValueError(f"Expected noise_level >= 0, got {self.noise_level}.")
        if self.cfg_scale != 1.0:
            raise ValueError(
                f"DreamZero PPO requires cfg_scale=1.0, got {self.cfg_scale}."
            )
        if self.prompt_cache_size <= 0:
            raise ValueError(
                f"Expected prompt_cache_size > 0, got {self.prompt_cache_size}."
            )
        if self.ignore_last and self.denoising_steps < 2:
            raise ValueError(
                "ignore_last=True requires denoising_steps >= 2, "
                f"got {self.denoising_steps}."
            )

    @classmethod
    def from_mapping(
        cls,
        raw_rl_cfg: Mapping[str, ConfigValue] | None,
        *,
        add_value_head: bool | None = None,
        denoising_steps: int | None = None,
        env_action_dim: int | None = None,
    ) -> DreamZeroRLConfig:
        """Build a validated config from Hydra ``rl_head_config`` plus top-level overrides."""
        data: dict[str, ConfigValue] = (
            dict(raw_rl_cfg) if raw_rl_cfg is not None else {}
        )
        resolved_add_vh = (
            bool(add_value_head)
            if add_value_head is not None
            else bool(data.get("add_value_head", False))
        )
        resolved_steps = (
            int(denoising_steps)
            if denoising_steps is not None
            else int(data.get("denoising_steps", 4))
        )
        raw_env_dim = (
            env_action_dim
            if env_action_dim is not None
            else data.get("env_action_dim", None)
        )
        resolved_env_dim = int(raw_env_dim) if raw_env_dim is not None else None
        raw_hidden = data.get("value_head_hidden_sizes", (1024, 512, 256))
        if isinstance(raw_hidden, (list, tuple)):
            hidden_sizes = tuple(int(dim) for dim in raw_hidden)
        else:
            raise TypeError(
                "Expected value_head_hidden_sizes to be a sequence of ints, "
                f"got {type(raw_hidden).__name__}."
            )
        raw_noise_method = str(data.get("noise_method", "flow_sde"))
        if raw_noise_method not in ("flow_sde", "flow_ode"):
            raise ValueError(
                "Expected noise_method in ('flow_sde', 'flow_ode'), "
                f"got {raw_noise_method!r}."
            )
        noise_method: Literal["flow_sde", "flow_ode"] = (
            "flow_sde" if raw_noise_method == "flow_sde" else "flow_ode"
        )
        return cls(
            add_value_head=resolved_add_vh,
            noise_method=noise_method,
            noise_level=float(data.get("noise_level", 0.5)),
            joint_logprob=bool(data.get("joint_logprob", False)),
            ignore_last=bool(data.get("ignore_last", False)),
            detach_critic_input=bool(data.get("detach_critic_input", True)),
            denoising_steps=resolved_steps,
            sigma_shift=float(data.get("sigma_shift", 5.0)),
            cfg_scale=float(data.get("cfg_scale", 1.0)),
            env_action_dim=resolved_env_dim,
            prompt_cache_size=int(data.get("prompt_cache_size", 256)),
            safe_get_logprob=bool(data.get("safe_get_logprob", False)),
            value_head_hidden_sizes=hidden_sizes,
            value_head_activation=str(data.get("value_head_activation", "relu")),
            value_head_bias_last=bool(data.get("value_head_bias_last", True)),
        )


@dataclass(frozen=True)
class RolloutFlowResult:
    """Structured rollout tensors emitted by DreamZero Flow-SDE sampling."""

    action_pred: torch.Tensor
    chains: torch.Tensor
    denoise_inds: torch.Tensor
    video_x_t: torch.Tensor
    prev_logprobs: torch.Tensor
    prev_values: torch.Tensor


def build_shifted_sigmas(
    num_steps: int,
    sigma_shift: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build shifted Wan2.2 sigmas ``[K+1]`` (fp32) and discrete timesteps ``[K]`` (int64).

    Uses ``u_k = 1 - k / K`` and ``sigma_k = shift * u_k / (1 + (shift - 1) * u_k)``
    from ``sigma_0 = 1.0`` down to ``sigma_K = 0.0``, with ``t_k = round(1000 * sigma_k)``.
    """
    u = torch.linspace(1.0, 0.0, num_steps + 1, device=device, dtype=torch.float32)
    sigmas = (sigma_shift * u) / (1.0 + (sigma_shift - 1.0) * u)
    sigmas[0] = 1.0
    sigmas[-1] = 0.0
    timesteps = torch.round(sigmas[:-1] * 1000.0).to(dtype=torch.int64)
    return sigmas, timesteps


def flow_sde_step_stats(
    action_x_t: torch.Tensor,
    action_v_t: torch.Tensor,
    step_indices: torch.Tensor,
    sigmas: torch.Tensor,
    *,
    noise_method: Literal["flow_sde", "flow_ode"],
    noise_level: float,
    is_stochastic: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32 Gaussian transition ``(mean, std)`` for one ``sigma: 1 -> 0`` step."""
    x_t = action_x_t.float()
    v_t = action_v_t.float()
    idx = step_indices.to(device=x_t.device, dtype=torch.long)

    sigma_k = sigmas[idx][:, None, None]
    sigma_next = sigmas[idx + 1][:, None, None]
    delta_sigma = sigma_k - sigma_next

    a0_pred = x_t - sigma_k * v_t
    eps_pred = x_t + (1.0 - sigma_k) * v_t

    # Deterministic Euler ODE transition: x_t - delta_sigma * v_t.
    det_mean = (1.0 - sigma_next) * a0_pred + sigma_next * eps_pred
    zero_std = torch.zeros_like(x_t)

    if noise_method == "flow_ode":
        return det_mean, zero_std

    sigma_safe = torch.where(idx == 0, sigmas[1], sigmas[idx])[:, None, None]
    eta_k = noise_level * torch.sqrt(sigma_k / (1.0 - sigma_safe))
    a0_weight = 1.0 - sigma_next
    eps_weight = sigma_next - (eta_k * eta_k) * delta_sigma / (2.0 * sigma_k)
    sde_mean = a0_weight * a0_pred + eps_weight * eps_pred
    sde_std = (torch.sqrt(delta_sigma) * eta_k).expand_as(x_t)

    stoch_mask = is_stochastic.to(device=x_t.device, dtype=torch.bool)[:, None, None]
    mean = torch.where(stoch_mask, sde_mean, det_mean)
    std = torch.where(stoch_mask, sde_std, zero_std)
    return mean, std


def gaussian_logprob(
    sample: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    safe: bool = False,
) -> torch.Tensor:
    """Compute per-element FP32 Gaussian log-probability; zero wherever ``std == 0``."""
    sample_f = sample.float()
    mean_f = mean.float()
    std_f = std.float()
    zero_mask = std_f == 0
    std_safe = torch.where(zero_mask, torch.ones_like(std_f), std_f)

    if safe:
        log_prob = Normal(loc=mean_f, scale=std_safe).log_prob(sample_f)
    else:
        log_two_pi = math.log(2.0 * math.pi)
        log_prob = (
            -torch.log(std_safe)
            - 0.5 * log_two_pi
            - 0.5 * torch.pow((sample_f - mean_f) / std_safe, 2)
        )
    return torch.where(zero_mask, torch.zeros_like(log_prob), log_prob)


def gaussian_entropy(std: torch.Tensor) -> torch.Tensor:
    """Compute per-element FP32 Gaussian entropy; zero wherever ``std == 0``."""
    std_f = std.float()
    zero_mask = std_f == 0
    std_safe = torch.where(zero_mask, torch.ones_like(std_f), std_f)
    entropy = 0.5 + 0.5 * math.log(2.0 * math.pi) + torch.log(std_safe)
    return torch.where(zero_mask, torch.zeros_like(entropy), entropy)


def _module_uses_fsdp(module: object) -> bool:
    """Return True if ``module`` or any submodule/parameter is FSDP/DTensor-sharded."""
    if not isinstance(module, nn.Module):
        return False
    from torch.distributed.fsdp import FSDPModule, FullyShardedDataParallel
    from torch.distributed.tensor import DTensor

    for submodule in module.modules():
        if isinstance(submodule, (FSDPModule, FullyShardedDataParallel)):
            return True
    return any(isinstance(param, DTensor) for param in module.parameters())


def _all_ranks_hit_prompt_cache(
    local_all_hit: bool,
    target_device: torch.device,
) -> bool:
    """Reduce local cache-hit status across the default process group."""
    if not (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    ):
        return local_all_hit
    hit_flag = torch.tensor(
        1 if local_all_hit else 0,
        device=target_device,
        dtype=torch.int32,
    )
    torch.distributed.all_reduce(hit_flag, op=torch.distributed.ReduceOp.MIN)
    return bool(hit_flag.item())


class PromptEmbeddingCache:
    """Bounded LRU cache for frozen UMT5 prompt embeddings keyed by raw token bytes."""

    def __init__(self, maxsize: int = 256) -> None:
        if maxsize <= 0:
            raise ValueError(f"Expected maxsize > 0, got {maxsize}.")
        self._maxsize: int = maxsize
        self._entries: OrderedDict[tuple[bytes, bytes], torch.Tensor] = OrderedDict()

    def clear(self) -> None:
        """Drop all cached prompt embeddings (e.g., on CPU offload)."""
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)

    @torch.no_grad()
    def encode_batch(
        self,
        text: torch.Tensor,
        text_attention_mask: torch.Tensor,
        text_encoder: TextEncoderProtocol,
        *,
        target_device: torch.device,
        target_dtype: torch.dtype,
        sync_across_ranks: bool | None = None,
        reduce_all_hit: Callable[[bool, torch.device], bool] | None = None,
    ) -> torch.Tensor:
        """Return ``[B, L_text, D_text]`` embeddings, encoding only unique cache misses.

        When ``sync_across_ranks`` is enabled (or auto-detected from FSDP/DTensor
        wrapping on ``text_encoder``), all ranks reduce ``local_all_hit`` via
        ``all_reduce(MIN)`` and execute ``text_encoder`` either 0 or 1 times in
        lockstep so FSDP2 all-gather counts never diverge across ranks.
        """
        text_cpu = text.detach().cpu().contiguous()
        mask_cpu = text_attention_mask.detach().cpu().contiguous()
        batch_size = int(text_cpu.shape[0])

        row_keys: list[tuple[bytes, bytes]] = []
        missing_key_to_row: dict[tuple[bytes, bytes], int] = {}
        for row_idx in range(batch_size):
            key = (
                text_cpu[row_idx].numpy().tobytes(),
                mask_cpu[row_idx].numpy().tobytes(),
            )
            row_keys.append(key)
            if key not in self._entries and key not in missing_key_to_row:
                missing_key_to_row[key] = row_idx

        local_all_hit = len(missing_key_to_row) == 0
        should_sync = (
            _module_uses_fsdp(text_encoder)
            if sync_across_ranks is None
            else sync_across_ranks
        )
        if should_sync:
            if reduce_all_hit is not None:
                global_all_hit = reduce_all_hit(local_all_hit, target_device)
            else:
                global_all_hit = _all_ranks_hit_prompt_cache(
                    local_all_hit, target_device
                )
        else:
            global_all_hit = local_all_hit

        if not global_all_hit:
            if missing_key_to_row:
                miss_rows = list(missing_key_to_row.values())
                miss_keys = list(missing_key_to_row.keys())
                miss_text = text[miss_rows].to(device=target_device)
                miss_mask = text_attention_mask[miss_rows].to(device=target_device)
                encoded = (
                    text_encoder(miss_text, miss_mask).clone().to(dtype=target_dtype)
                )
                seq_lens = miss_mask.gt(0).sum(dim=1).long()
                for idx, seq_len in enumerate(seq_lens):
                    encoded[idx, int(seq_len.item()) :] = 0
                for idx, key in enumerate(miss_keys):
                    self._entries[key] = encoded[idx].detach()
                    self._entries.move_to_end(key)
                    while len(self._entries) > self._maxsize:
                        self._entries.popitem(last=False)
            else:
                # Another rank missed the cache: run one minimal pass so FSDP2
                # executes the same all-gather sequence on every rank.
                dummy_text = text[:1].to(device=target_device)
                dummy_mask = text_attention_mask[:1].to(device=target_device)
                _ = text_encoder(dummy_text, dummy_mask)

        outputs: list[torch.Tensor] = []
        for key in row_keys:
            cached = self._entries[key]
            self._entries.move_to_end(key)
            if cached.device != target_device or cached.dtype != target_dtype:
                cached = cached.to(device=target_device, dtype=target_dtype)
                self._entries[key] = cached
            outputs.append(cached)
        return torch.stack(outputs, dim=0)


def create_empty_kv_cache(
    dit_model: CausalDiTProtocol,
    batch_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> list[torch.Tensor]:
    """Allocate a fresh empty per-layer KV cache list for Stage-1 frame-0 warm-up."""
    num_heads = int(dit_model.num_heads)
    head_dim = int(dit_model.dim) // num_heads
    return [
        torch.zeros((2, batch_size, 0, num_heads, head_dim), dtype=dtype, device=device)
        for _ in range(int(dit_model.num_layers))
    ]


def run_frame0_prefill(
    dit_model: CausalDiTProtocol,
    first_frame_latent: torch.Tensor,
    prompt_embs: torch.Tensor,
    clip_feas: torch.Tensor,
    *,
    state: torch.Tensor | None = None,
    embodiment_id: torch.Tensor | None = None,
    return_state_emb: bool = False,
) -> (
    tuple[list[torch.Tensor], torch.Tensor]
    | tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]
):
    """Run Stage 1 (``start_frame=0``, ``t=0``, ``action=None``) and return KV cache + hidden."""
    batch_size, _, _, height, width = first_frame_latent.shape
    frame_seqlen = (height // 2) * (width // 2)
    zero_timestep = torch.zeros(
        (batch_size, 1), device=first_frame_latent.device, dtype=torch.int64
    )
    empty_kv_cache = create_empty_kv_cache(
        dit_model,
        batch_size=batch_size,
        dtype=first_frame_latent.dtype,
        device=first_frame_latent.device,
    )
    outputs = dit_model(
        first_frame_latent,
        zero_timestep,
        action=None,
        timestep_action=None,
        state=state if return_state_emb else None,
        embodiment_id=embodiment_id if return_state_emb else None,
        context=prompt_embs,
        seq_len=frame_seqlen,
        y=None,
        clip_feature=clip_feas,
        kv_cache=empty_kv_cache,
        crossattn_cache=None,
        current_start_frame=0,
        return_hidden_states=True,
        return_state_emb=return_state_emb,
    )
    if return_state_emb:
        assert len(outputs) == 5, (
            "Expected patched CausalWanModel._forward_inference to return 5 tensors "
            f"when return_hidden_states=True and return_state_emb=True, got {len(outputs)}."
        )
        _, _, frame0_kv_cache, frame0_hidden, state_emb = outputs
        return frame0_kv_cache, frame0_hidden, state_emb
    assert len(outputs) == 4, (
        "Expected patched CausalWanModel._forward_inference to return 4 tensors "
        f"when return_hidden_states=True, got {len(outputs)}."
    )
    _, _, frame0_kv_cache, frame0_hidden = outputs
    return frame0_kv_cache, frame0_hidden


def compute_critic_values(
    dit_model: CausalDiTProtocol,
    value_head: ValueHead | None,
    frame0_hidden: torch.Tensor,
    state: torch.Tensor,
    embodiment_id: torch.Tensor,
    *,
    detach_critic_input: bool,
    state_emb: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``[B, 1]`` FP32 values from ``cat([frame0_hidden.mean(1), state_emb], -1)``."""
    batch_size = int(frame0_hidden.shape[0])
    if value_head is None:
        return torch.zeros(
            (batch_size, 1), device=frame0_hidden.device, dtype=torch.float32
        )

    obs_emb = frame0_hidden.mean(dim=1)
    if state_emb is None:
        state_emb = dit_model.state_encoder(state, embodiment_id).squeeze(1)
    value_input = torch.cat([obs_emb, state_emb], dim=-1)
    if detach_critic_input:
        value_input = value_input.detach()
    vh_dtype = next(value_head.parameters()).dtype
    return value_head(value_input.to(dtype=vh_dtype)).float()


def run_denoise_block(
    dit_model: CausalDiTProtocol,
    video_x_t: torch.Tensor,
    action_x_t: torch.Tensor,
    state: torch.Tensor,
    embodiment_id: torch.Tensor,
    t_k: torch.Tensor,
    prompt_embs: torch.Tensor,
    clip_feas: torch.Tensor,
    frame0_kv_cache: list[torch.Tensor],
    *,
    return_state_emb: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Run Stage 2 (``start_frame=1``, ``L=117``) without mutating ``frame0_kv_cache``."""
    batch_size, num_frames, _, height, width = video_x_t.shape
    action_horizon = int(action_x_t.shape[1])
    frame_seqlen = (height // 2) * (width // 2)
    seq_len = num_frames * frame_seqlen

    timestep_video = t_k.unsqueeze(1).expand(batch_size, num_frames)
    timestep_action = t_k.unsqueeze(1).expand(batch_size, action_horizon)
    outputs = dit_model(
        video_x_t.transpose(1, 2),
        timestep_video,
        action=action_x_t,
        timestep_action=timestep_action,
        state=state,
        embodiment_id=embodiment_id,
        context=prompt_embs,
        seq_len=seq_len,
        y=None,
        clip_feature=clip_feas,
        kv_cache=frame0_kv_cache,
        crossattn_cache=None,
        current_start_frame=1,
        return_state_emb=return_state_emb,
    )
    if return_state_emb:
        assert len(outputs) == 4, (
            "Expected patched CausalWanModel._forward_inference to return 4 tensors "
            f"when return_state_emb=True, got {len(outputs)}."
        )
        video_pred, action_pred, _, state_emb = outputs
        assert action_pred is not None, (
            "Expected CausalWanModel to return action velocity when action is provided."
        )
        return video_pred.transpose(1, 2), action_pred, state_emb

    assert len(outputs) == 3, (
        "Expected patched CausalWanModel._forward_inference to return 3 tensors, "
        f"got {len(outputs)}."
    )
    video_pred, action_pred, _ = outputs
    assert action_pred is not None, (
        "Expected CausalWanModel to return action velocity when action is provided."
    )
    return video_pred.transpose(1, 2), action_pred


def sample_flow_sde_rollout(
    *,
    dit_model: CausalDiTProtocol,
    value_head: ValueHead | None,
    rl_config: DreamZeroRLConfig,
    first_frame_latent: torch.Tensor,
    prompt_embs: torch.Tensor,
    clip_feas: torch.Tensor,
    state: torch.Tensor,
    embodiment_id: torch.Tensor,
    action_horizon: int,
    action_chunk: int,
    env_action_dim: int,
    mode: Literal["train", "eval"],
    compute_values: bool = True,
) -> RolloutFlowResult:
    """Execute two-stage Flow-SDE rollout sampling on pre-encoded frozen features."""
    device = first_frame_latent.device
    compute_dtype = first_frame_latent.dtype
    batch_size, num_channels, _, height, width = first_frame_latent.shape
    num_frame_per_block = int(dit_model.num_frame_per_block)
    model_action_dim = int(dit_model.action_dim)
    num_steps = rl_config.denoising_steps

    # Phase 1: Stage-1 frame-0 prefill (state_emb is reused from Stage-2 step 0).
    frame0_outputs = run_frame0_prefill(
        dit_model=dit_model,
        first_frame_latent=first_frame_latent,
        prompt_embs=prompt_embs,
        clip_feas=clip_feas,
    )
    assert len(frame0_outputs) == 2
    frame0_kv_cache, frame0_hidden = frame0_outputs
    want_values = compute_values and value_head is not None
    prev_values = torch.zeros((batch_size, 1), device=device, dtype=torch.float32)

    # Phase 2: initialize random video/action noise and select stochastic step indices.
    sigmas, timesteps = build_shifted_sigmas(
        num_steps=num_steps, sigma_shift=rl_config.sigma_shift, device=device
    )
    video_x_t = torch.randn(
        (batch_size, num_frame_per_block, num_channels, height, width),
        device=device,
        dtype=compute_dtype,
    )
    action_x_t = torch.randn(
        (batch_size, action_horizon, model_action_dim),
        device=device,
        dtype=torch.float32,
    )

    if mode == "train":
        if rl_config.joint_logprob:
            denoise_inds = (
                torch.arange(num_steps, device=device, dtype=torch.long)
                .unsqueeze(0)
                .expand(batch_size, num_steps)
                .contiguous()
            )
            saved_video_x_t = torch.empty(
                (
                    batch_size,
                    num_steps,
                    num_frame_per_block,
                    num_channels,
                    height,
                    width,
                ),
                device=device,
                dtype=compute_dtype,
            )
        else:
            max_step_exclusive = num_steps - 1 if rl_config.ignore_last else num_steps
            selected_idx = torch.randint(
                0, max_step_exclusive, (batch_size,), device=device, dtype=torch.long
            )
            denoise_inds = (
                selected_idx.unsqueeze(1).expand(batch_size, num_steps).contiguous()
            )
            saved_video_x_t = torch.empty(
                (batch_size, 1, num_frame_per_block, num_channels, height, width),
                device=device,
                dtype=compute_dtype,
            )
    else:
        denoise_inds = torch.full(
            (batch_size, num_steps), -1, device=device, dtype=torch.long
        )
        saved_video_x_t = video_x_t.unsqueeze(1).clone()

    # Phase 3: K-step denoising loop (ODE for video, Flow-SDE for action).
    chains: list[torch.Tensor] = [action_x_t]
    log_probs_steps: list[torch.Tensor] = []

    for step_idx in range(num_steps):
        if mode == "train":
            if rl_config.joint_logprob:
                saved_video_x_t[:, step_idx] = video_x_t
            else:
                step_mask = denoise_inds[:, 0] == step_idx
                if step_mask.any():
                    saved_video_x_t[step_mask, 0] = video_x_t[step_mask]

        step_indices = torch.full(
            (batch_size,), step_idx, device=device, dtype=torch.long
        )
        t_k = timesteps[step_indices]
        capture_state_emb = step_idx == 0 and want_values
        denoise_outputs = run_denoise_block(
            dit_model=dit_model,
            video_x_t=video_x_t,
            action_x_t=action_x_t.to(dtype=compute_dtype),
            state=state,
            embodiment_id=embodiment_id,
            t_k=t_k,
            prompt_embs=prompt_embs,
            clip_feas=clip_feas,
            frame0_kv_cache=frame0_kv_cache,
            return_state_emb=capture_state_emb,
        )
        if capture_state_emb:
            assert len(denoise_outputs) == 3
            video_v_t, action_v_t, state_emb = denoise_outputs
            prev_values = compute_critic_values(
                dit_model=dit_model,
                value_head=value_head,
                frame0_hidden=frame0_hidden,
                state=state,
                embodiment_id=embodiment_id,
                detach_critic_input=rl_config.detach_critic_input,
                state_emb=state_emb,
            )
        else:
            assert len(denoise_outputs) == 2
            video_v_t, action_v_t = denoise_outputs

        # Deterministic Euler ODE step for video latent (not included in logprob).
        delta_sigma = sigmas[step_idx] - sigmas[step_idx + 1]
        video_x_t = (video_x_t.float() - delta_sigma * video_v_t.float()).to(
            dtype=compute_dtype
        )

        # Flow-SDE step for action tokens.
        is_stochastic = (
            denoise_inds[:, step_idx] == step_idx
            if mode == "train"
            else torch.zeros((batch_size,), device=device, dtype=torch.bool)
        )
        mean, std = flow_sde_step_stats(
            action_x_t=action_x_t,
            action_v_t=action_v_t,
            step_indices=step_indices,
            sigmas=sigmas,
            noise_method=rl_config.noise_method,
            noise_level=rl_config.noise_level,
            is_stochastic=is_stochastic,
        )
        eps = torch.randn_like(action_x_t)
        action_x_t = mean + eps * std
        step_logprob = gaussian_logprob(
            action_x_t, mean, std, safe=rl_config.safe_get_logprob
        )
        chains.append(action_x_t)
        log_probs_steps.append(step_logprob)

    stacked_chains = torch.stack(chains, dim=1)
    prev_logprobs = torch.stack(log_probs_steps, dim=1)[
        :, :, :action_chunk, :env_action_dim
    ].float()
    return RolloutFlowResult(
        action_pred=action_x_t,
        chains=stacked_chains,
        denoise_inds=denoise_inds,
        video_x_t=saved_video_x_t,
        prev_logprobs=prev_logprobs,
        prev_values=prev_values,
    )


def replay_flow_sde_forward(
    *,
    dit_model: CausalDiTProtocol,
    value_head: ValueHead | None,
    rl_config: DreamZeroRLConfig,
    first_frame_latent: torch.Tensor,
    prompt_embs: torch.Tensor,
    clip_feas: torch.Tensor,
    video_x_t: torch.Tensor,
    chains: torch.Tensor,
    denoise_inds: torch.Tensor,
    state: torch.Tensor,
    embodiment_id: torch.Tensor,
    action_chunk: int,
    env_action_dim: int,
    compute_values: bool = True,
    compute_entropy: bool = False,
    prev_logprobs: torch.Tensor | None = None,
) -> dict[str, torch.Tensor | None]:
    """Recompute differentiable action log-probabilities and values for PPO replay."""
    device = first_frame_latent.device
    compute_dtype = first_frame_latent.dtype
    batch_size = int(first_frame_latent.shape[0])
    num_steps = rl_config.denoising_steps
    sigmas, timesteps = build_shifted_sigmas(
        num_steps=num_steps, sigma_shift=rl_config.sigma_shift, device=device
    )

    # Phase 1: differentiable Stage-1 frame-0 prefill.
    frame0_outputs = run_frame0_prefill(
        dit_model=dit_model,
        first_frame_latent=first_frame_latent,
        prompt_embs=prompt_embs,
        clip_feas=clip_feas,
    )
    assert len(frame0_outputs) == 2
    frame0_kv_cache, frame0_hidden = frame0_outputs
    want_values = compute_values and value_head is not None
    values = torch.zeros((batch_size,), device=device, dtype=torch.float32)

    # Phase 2: differentiable Stage-2 denoising step replay.
    # Reuse state_emb from Stage-2 step 0 inside dit_model(...) so FSDP2 never
    # accesses dit_model.state_encoder while CausalWanModel is resharded.
    denoise_inds = denoise_inds.to(device=device, dtype=torch.long)
    batch_indices = torch.arange(batch_size, device=device, dtype=torch.long)
    replay_steps = num_steps if rl_config.joint_logprob else 1

    replayed_logprobs: list[torch.Tensor] = []
    replayed_entropies: list[torch.Tensor] = []
    all_stochastic = torch.ones((batch_size,), device=device, dtype=torch.bool)

    for replay_idx in range(replay_steps):
        step_idx = denoise_inds[:, replay_idx]
        chains_pre = chains[batch_indices, step_idx]
        chains_next = chains[batch_indices, step_idx + 1]
        step_video = video_x_t[:, replay_idx].to(device=device, dtype=compute_dtype)
        t_k = timesteps[step_idx]

        capture_state_emb = replay_idx == 0 and want_values
        denoise_outputs = run_denoise_block(
            dit_model=dit_model,
            video_x_t=step_video,
            action_x_t=chains_pre.to(device=device, dtype=compute_dtype),
            state=state,
            embodiment_id=embodiment_id,
            t_k=t_k,
            prompt_embs=prompt_embs,
            clip_feas=clip_feas,
            frame0_kv_cache=frame0_kv_cache,
            return_state_emb=capture_state_emb,
        )
        if capture_state_emb:
            assert len(denoise_outputs) == 3
            _, action_v_t, state_emb = denoise_outputs
            values = compute_critic_values(
                dit_model=dit_model,
                value_head=value_head,
                frame0_hidden=frame0_hidden,
                state=state,
                embodiment_id=embodiment_id,
                detach_critic_input=rl_config.detach_critic_input,
                state_emb=state_emb,
            ).squeeze(-1)
        else:
            assert len(denoise_outputs) == 2
            _, action_v_t = denoise_outputs
        mean, std = flow_sde_step_stats(
            action_x_t=chains_pre,
            action_v_t=action_v_t,
            step_indices=step_idx,
            sigmas=sigmas,
            noise_method=rl_config.noise_method,
            noise_level=rl_config.noise_level,
            is_stochastic=all_stochastic,
        )
        step_logprob = gaussian_logprob(
            chains_next, mean, std, safe=rl_config.safe_get_logprob
        )[:, :action_chunk, :env_action_dim]
        replayed_logprobs.append(step_logprob)
        if compute_entropy:
            step_entropy = gaussian_entropy(std)[:, :action_chunk, :env_action_dim]
            replayed_entropies.append(step_entropy)

    if rl_config.joint_logprob:
        logprobs = torch.stack(replayed_logprobs, dim=1).mean(dim=1).float()
        entropy = (
            torch.stack(replayed_entropies, dim=1).mean(dim=1).float()
            if compute_entropy
            else None
        )
        selected_prev_logprobs = (
            prev_logprobs[:, :, :action_chunk, :env_action_dim].mean(dim=1).float()
            if prev_logprobs is not None
            else None
        )
    else:
        logprobs = replayed_logprobs[0].float()
        entropy = replayed_entropies[0].float() if compute_entropy else None
        selected_prev_logprobs = (
            prev_logprobs[
                batch_indices.to(device=prev_logprobs.device),
                denoise_inds[:, 0].to(device=prev_logprobs.device),
                :action_chunk,
                :env_action_dim,
            ].float()
            if prev_logprobs is not None
            else None
        )

    result: dict[str, torch.Tensor | None] = {
        "logprobs": logprobs,
        "values": values.float(),
        "entropy": entropy,
    }
    if selected_prev_logprobs is not None:
        result["prev_logprobs"] = selected_prev_logprobs
    return result
