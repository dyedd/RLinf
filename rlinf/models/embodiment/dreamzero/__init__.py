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

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from safetensors.torch import load_file

from rlinf.scheduler import AcceleratorType, Worker
from rlinf.utils.logging import get_logger

if TYPE_CHECKING:
    from rlinf.models.embodiment.dreamzero.dreamzero_policy import DreamZeroPolicy


def _configure_torch_dynamo_for_dreamzero_inference() -> None:
    """Raise Dynamo limits for DreamZero flow scheduler ``torch.compile`` during rollout.

    ``FlowUniPCMultistepScheduler.multistep_uni_p_bh_update`` is compiled with
    ``fullgraph=True, dynamic=False``. UniPC multistep order / history tensors can change
    rank across denoising steps (e.g. 3D action vs 5D video), which triggers recompiles.
    The default ``recompile_limit`` (8) is too low for embodied eval and raises
    ``FailOnRecompileLimitHit`` — same mitigation as ``dreamzero/eval_utils/serve_dreamzero_wan22.py``.
    """
    _dynamo = torch._dynamo.config
    if hasattr(_dynamo, "cache_size_limit"):
        _dynamo.cache_size_limit = max(getattr(_dynamo, "cache_size_limit", 8), 1000)
    if hasattr(_dynamo, "recompile_limit"):
        _dynamo.recompile_limit = max(getattr(_dynamo, "recompile_limit", 8), 800)
    if hasattr(_dynamo, "accumulated_cache_size_limit"):
        _dynamo.accumulated_cache_size_limit = max(
            getattr(_dynamo, "accumulated_cache_size_limit", 8), 1000
        )
    if hasattr(_dynamo, "accumulated_recompile_limit"):
        _dynamo.accumulated_recompile_limit = max(
            getattr(_dynamo, "accumulated_recompile_limit", 8), 2000
        )


def _promote_scalar_params_to_1d(model: nn.Module) -> None:
    """FSDP does not support 0-d parameters, so we promote scalar Parameters to shape=[1]."""
    scalar_param_names = [name for name, p in model.named_parameters() if p.ndim == 0]
    for full_name in scalar_param_names:
        if "." in full_name:
            module_name, param_name = full_name.rsplit(".", 1)
            module = model.get_submodule(module_name)
        else:
            module = model
            param_name = full_name

        old_p = getattr(module, param_name)
        new_p = nn.Parameter(
            old_p.detach().reshape(1),
            requires_grad=old_p.requires_grad,
        )
        setattr(module, param_name, new_p)


def get_model(
    cfg: DictConfig, torch_dtype: torch.dtype | None = None
) -> DreamZeroPolicy:
    """Load DreamZero policy from checkpoint."""
    from groot.vla.data.transform import ComposedModalityTransform

    from rlinf.data.datasets.dreamzero.data_transforms import (
        build_dreamzero_composed_transform,
        load_dreamzero_dataset_metadata,
    )
    from rlinf.models.embodiment.dreamzero.dreamzero_policy import (
        DreamZeroConfig,
        DreamZeroPolicy,
    )
    from rlinf.models.embodiment.dreamzero.patch.npu_patches import apply_npu_patches
    from rlinf.models.embodiment.dreamzero.patch.wan_causal_model_forward_blocks import (
        wrap_causal_wan_block_forward,
    )
    from rlinf.models.embodiment.dreamzero.patch.wan_policy_head_init import (
        wrap_wan_policy_head_init,
    )
    from rlinf.utils.patcher import Patcher

    is_rl_mode = bool(
        cfg.get("rl_head_config", None) or cfg.get("add_value_head", False)
    )
    compile_tf_attention = cfg.get("compile_tf_attention", None)
    if compile_tf_attention is None:
        compile_tf_attention = not is_rl_mode

    if not is_rl_mode:
        _configure_torch_dynamo_for_dreamzero_inference()

    Patcher.clear()
    Patcher.add_patch(
        "groot.vla.model.dreamzero.modules.wan_video_vae.WanVideoVAE",
        "rlinf.models.embodiment.dreamzero.patch.wan_video_vae.WanVideoVAE",
    )
    Patcher.add_patch(
        "groot.vla.model.dreamzero.modules.wan_video_vae.WanVideoVAE38",
        "rlinf.models.embodiment.dreamzero.patch.wan_video_vae.WanVideoVAE38",
    )
    Patcher.add_patch(
        "groot.vla.model.dreamzero.modules.wan_video_vae.WanVideoVAEStateDictConverter",
        "rlinf.models.embodiment.dreamzero.patch.wan_video_vae.WanVideoVAEStateDictConverter",
    )
    Patcher.add_wrapper(
        "groot.vla.model.dreamzero.action_head.wan_flow_matching_action_tf.WANPolicyHead.__init__",
        wrap_wan_policy_head_init,
    )
    _dit_chunk = "groot.vla.model.dreamzero.modules.wan_video_dit_action_casual_chunk"
    if compile_tf_attention and Worker.accelerator_type != AcceleratorType.NPU:
        for method in (
            "_process_clean_image_only",
            "_process_state_blocks",
            "_process_noisy_image_blocks",
            "_process_noisy_action_blocks",
        ):
            Patcher.add_wrapper(
                f"{_dit_chunk}.CausalWanSelfAttention.{method}",
                torch.compile(mode="reduce-overhead"),
            )
    Patcher.add_wrapper(
        f"{_dit_chunk}.CausalWanAttentionBlock.forward",
        wrap_causal_wan_block_forward,
    )
    Patcher.add_patch(
        f"{_dit_chunk}.CausalWanModel._forward_train",
        "rlinf.models.embodiment.dreamzero.patch.wan_causal_model_forward_train._forward_train",
    )
    Patcher.add_patch(
        f"{_dit_chunk}.CausalWanModel._forward_blocks",
        "rlinf.models.embodiment.dreamzero.patch.wan_causal_model_forward_blocks._forward_blocks",
    )
    Patcher.add_patch(
        f"{_dit_chunk}.CausalWanModel._forward_inference",
        "rlinf.models.embodiment.dreamzero.patch.wan_causal_model_forward_blocks._forward_inference",
    )
    Patcher.add_patch(
        "groot.vla.data.schema.embodiment_tags.EmbodimentTag",
        "rlinf.data.datasets.dreamzero.data_transforms.embodiment_tag.EmbodimentTag",
    )
    apply_npu_patches(Patcher)
    Patcher.apply()

    model_path = cfg.get("model_path", None)

    tokenizer_path = cfg.get("tokenizer_path", "google/umt5-xxl")

    config_dict = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(config_dict, dict):
        raise ValueError(
            "DreamZero actor.model must resolve to a mapping after validate_sft_cfg()."
        )

    dreamzero_config = DreamZeroConfig(**config_dict)

    has_full_model_weights = False
    st = st_index = None
    if model_path is not None:
        ckpt = Path(model_path)
        st = ckpt / "model.safetensors"
        st_index = ckpt / "model.safetensors.index.json"
        has_full_model_weights = st.exists() or st_index.exists()

    # Disable defer_lora_injection for immediate loading
    if "config" in dreamzero_config.action_head_cfg and isinstance(
        dreamzero_config.action_head_cfg["config"], dict
    ):
        dreamzero_config.action_head_cfg["config"]["defer_lora_injection"] = False
        # If full DreamZero safetensors are absent, fall back to component loading from
        # WAN paths in checkpoint config or preset YAML (diffusion / text / image / vae).
        dreamzero_config.action_head_cfg["config"]["skip_component_loading"] = (
            has_full_model_weights
        )

    metadata = load_dreamzero_dataset_metadata(cfg)
    data_transforms = build_dreamzero_composed_transform(cfg, tokenizer_path)
    assert isinstance(data_transforms, ComposedModalityTransform), f"{data_transforms=}"
    data_transforms.set_metadata(metadata)
    data_transforms.eval()

    embodiment_tag = str(cfg.embodiment_tag)

    dreamzero_config.data_transforms = data_transforms
    dreamzero_config.embodiment_tag = embodiment_tag
    dreamzero_config.relative_action = bool(cfg.get("relative_action", False))
    dreamzero_config.relative_action_per_horizon = bool(
        cfg.get("relative_action_per_horizon", False)
    )
    dreamzero_config.relative_action_keys = list(cfg.get("relative_action_keys") or [])

    model = DreamZeroPolicy(
        config=dreamzero_config,
    )

    # Load DreamZero full weights if available; otherwise keep component-initialized model.
    if has_full_model_weights and model_path is not None:
        state_dict = {}
        if st_index is not None and st_index.exists():
            with open(st_index, "r") as f:
                index = json.load(f)
            for shard_file in sorted(set(index["weight_map"].values())):
                state_dict.update(load_file(str(ckpt / shard_file)))
        elif st is not None and st.exists():
            state_dict.update(load_file(str(st)))
        if any(".base_layer." in k for k in state_dict):
            state_dict = {
                k.replace(".base_layer.", "."): v for k, v in state_dict.items()
            }
        model.load_state_dict(state_dict, strict=False)
    else:
        loc = str(model_path) if model_path is not None else "model_path=null"
        get_logger().warning(
            "No model.safetensors under %s; initializing DreamZero from component weights "
            "in config (set diffusion/text/image/vae paths in checkpoint config or preset).",
            loc,
        )
    if hasattr(model, "action_head"):
        ah = model.action_head
        if not hasattr(ah, "trt_engine"):
            ah.trt_engine = None
        if not hasattr(ah, "trt_context"):
            ah.trt_context = None
    _promote_scalar_params_to_1d(model)
    if is_rl_mode and torch_dtype is not None:
        # Keep frozen encoders in BF16 and cast trainable DiT / ValueHead to torch_dtype.
        model.action_head.text_encoder.to(dtype=torch.bfloat16)
        model.action_head.image_encoder.to(dtype=torch.bfloat16)
        model.action_head.vae.to(dtype=torch.bfloat16)
        model.action_head.model.to(dtype=torch_dtype)
        if model.value_head is not None:
            model.value_head.to(dtype=torch_dtype)
    elif torch_dtype is not None:
        model = model.to(dtype=torch_dtype)

    return model
