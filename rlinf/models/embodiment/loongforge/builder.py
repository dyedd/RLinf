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

"""Assemble native RL, action-projection, and plain recipe LoongForge policies."""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from loongforge.engines.torch.distributed.checkpoint import load_pretrained
from loongforge.engines.torch.distributed.context import DistributedContext
from loongforge.engines.torch.distributed.parallel import (
    MetaModelInitializer,
    ModelPretrainedLoader,
)
from loongforge.engines.torch.utils.global_vars import model_build_args
from loongforge.models.catalog import EmbodiedModelFamilies, ModelSpec, get_config_path
from loongforge.models.embodied.registry import build_model, get_model_class
from loongforge.models.embodied.rl.interface import RLModelConfig, RLPolicyMixin
from loongforge.training.torch_args import TrainingArgs, load_model_config
from omegaconf import OmegaConf
from pydantic import JsonValue
from torch import nn

from .action_policy import build_action_policy

if TYPE_CHECKING:
    from .policy import PolicyConfig

__all__ = [
    "build_from_recipe",
    "extract_action_noise_scale",
    "resolve_dreamzero_tokenizer_path",
    "resolve_dreamzero_host_inputs",
    "build_policy_module",
]


def build_from_recipe(
    spec: ModelSpec,
    model_options: dict[str, JsonValue],
    *,
    checkpoint_path: Path | None,
    tokenizer_path: str | None,
    device: torch.device,
    torch_dtype: torch.dtype | None,
) -> nn.Module:
    """Apply overrides to a LoongForge model recipe and load native weights."""
    config = load_model_config(spec, OmegaConf.load(get_config_path(spec)))
    config = OmegaConf.merge(config, model_options)
    if config.model_type != spec.model_family:
        raise ValueError(
            f"Expected model_type {spec.model_family!r}, got {config.model_type!r}"
        )

    # These factories consume the checkpoint while constructing the network.
    path = str(checkpoint_path) if checkpoint_path is not None else None
    path_field = {
        EmbodiedModelFamilies.GIGA_BRAIN07: "pretrained",
        EmbodiedModelFamilies.LINGBOT_VLA_V2: "model_path",
        EmbodiedModelFamilies.LINGBOT_VA: "lingbot_va_diffusers_checkpoint_path",
        EmbodiedModelFamilies.VPP2: "video_checkpoint_path",
    }.get(spec.model_family)
    if path_field and path:
        if path_field in model_options and model_options[path_field] != path:
            raise ValueError(f"model_path conflicts with model_options.{path_field}")
        config = OmegaConf.merge(config, {path_field: path})

    model_config = OmegaConf.to_object(config)
    args = TrainingArgs(
        pretrained_checkpoint=path,
        tokenizer_path=tokenizer_path,
        dtype=str(torch_dtype).removeprefix("torch.")
        if torch_dtype is not None
        else TrainingArgs.dtype,
    )
    with model_build_args(args):
        model = build_model(model_config)
        if spec.model_family == EmbodiedModelFamilies.VLDA:
            model.model.initialize_training_modules(args.seed)
        deferred = any(parameter.is_meta for parameter in model.parameters())
        if deferred:
            if not isinstance(model, MetaModelInitializer):
                raise ValueError(
                    f"{spec.model_family} has meta parameters but no materialize method"
                )
            model.materialize(device, args.dtype)
        if path_field and not deferred:
            return model
        if spec.model_family == EmbodiedModelFamilies.VPP2 and deferred:
            path = model_config.video_checkpoint_path
        if path:
            if isinstance(model, ModelPretrainedLoader):
                model.load_pretrained(path, device=device)
            elif isinstance(getattr(model, "model", None), ModelPretrainedLoader):
                model.model.load_pretrained(path, device=device)
            else:
                load_pretrained(model, path, DistributedContext(), strict=True)
    return model


def extract_action_noise_scale(
    readout_options: dict[str, JsonValue],
) -> tuple[dict[str, JsonValue], float]:
    """Pop and validate host-side environment action noise from rl_head_config."""
    cleaned = dict(readout_options)
    raw_scale = cleaned.pop("action_noise_scale", 0.0)
    if (
        not isinstance(raw_scale, (int, float))
        or isinstance(raw_scale, bool)
        or not math.isfinite(raw_scale)
        or raw_scale < 0.0
    ):
        raise ValueError("action_noise_scale must be a finite non-negative number")
    return cleaned, float(raw_scale)


def resolve_dreamzero_tokenizer_path(explicit_path: str | None) -> str | None:
    """Resolve DreamZero tokenizer path from explicit value or host env vars."""
    if explicit_path:
        return explicit_path
    env_tokenizer = os.environ.get("TOKENIZER_PATH", "").strip()
    if env_tokenizer:
        return env_tokenizer
    wan22_dir = os.environ.get("WAN22_CKPT_DIR", "").strip()
    if wan22_dir:
        return f"{wan22_dir}/google/umt5-xxl"
    return None


def resolve_dreamzero_host_inputs(
    options: PolicyConfig, *, recipe_path: str | None
) -> tuple[str | None, dict[str, JsonValue], str | None]:
    """Resolve DreamZero default recipe and host environment resource paths."""
    resolved_recipe = recipe_path
    if resolved_recipe is None and options.embodiment_tag == "libero_sim":
        resolved_recipe = str(get_config_path("dreamzero_libero_wan22_5b"))

    model_options = dict(options.model_options)
    wan22_dir = os.environ.get("WAN22_CKPT_DIR", "").strip()
    wan21_dir = os.environ.get("WAN21_CKPT_DIR", "").strip()
    if wan22_dir:
        if not str(model_options.get("text_encoder_pretrained_path") or "").strip():
            model_options["text_encoder_pretrained_path"] = (
                f"{wan22_dir}/models_t5_umt5-xxl-enc-bf16.pth"
            )
        if not str(model_options.get("vae_pretrained_path") or "").strip():
            model_options["vae_pretrained_path"] = f"{wan22_dir}/Wan2.2_VAE.pth"
    if (
        wan21_dir
        and not str(model_options.get("image_encoder_pretrained_path") or "").strip()
    ):
        model_options["image_encoder_pretrained_path"] = (
            f"{wan21_dir}/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"
        )

    tokenizer_path = resolve_dreamzero_tokenizer_path(options.tokenizer_path)
    return resolved_recipe, model_options, tokenizer_path


def build_policy_module(
    options: PolicyConfig,
    *,
    spec: ModelSpec | None,
    torch_dtype: torch.dtype,
    model_builder: Callable[[RLModelConfig], RLPolicyMixin],
) -> tuple[nn.Module, float]:
    """Select and construct native RL, projection PPO, or recipe LoongForge model."""
    family = spec.model_family if spec else options.model_type
    native_rl = issubclass(get_model_class(family), RLPolicyMixin)
    if native_rl and (
        spec is None or options.embodiment_tag is not None or options.rl_head_config
    ):
        if (
            options.model_path is None
            or options.action_dim is None
            or options.num_action_chunks is None
            or options.embodiment_tag is None
        ):
            raise ValueError(
                f"{family} RL setup requires model_path, action_dim, num_action_chunks and embodiment_tag"
            )
        readout_options, action_noise_scale = extract_action_noise_scale(
            options.rl_head_config
        )
        recipe_path = str(get_config_path(spec)) if spec is not None else None
        model_options = dict(options.model_options)
        tokenizer_path = options.tokenizer_path
        if family == EmbodiedModelFamilies.DREAMZERO:
            recipe_path, model_options, tokenizer_path = resolve_dreamzero_host_inputs(
                options, recipe_path=recipe_path
            )
        policy = model_builder(
            RLModelConfig(
                model_type=family,
                checkpoint_path=options.model_path,
                model_options=model_options,
                readout_options=readout_options,
                env_action_dim=options.action_dim,
                output_action_chunks=options.num_action_chunks,
                embodiment_tag=options.embodiment_tag,
                torch_dtype=torch_dtype,
                num_steps=options.denoising_steps,
                tokenizer_path=tokenizer_path,
                dataset_statistics_path=options.dataset_statistics_path,
                recipe_path=recipe_path,
            )
        )
        return policy, action_noise_scale

    if (
        spec is not None
        and not native_rl
        and (
            options.rl_head_config
            or options.action_dim is not None
            or options.num_action_chunks is not None
        )
    ):
        if options.action_dim is None or options.num_action_chunks is None:
            raise ValueError("Action policy requires action_dim and num_action_chunks")
        if options.is_lora:
            raise ValueError("Action projection training requires is_lora=false")
        policy = build_action_policy(
            spec,
            checkpoint=options.model_path,
            tokenizer=options.tokenizer_path,
            statistics=options.dataset_statistics_path,
            model_options=options.model_options,
            readout_options=options.rl_head_config,
            action_dim=options.action_dim,
            chunks=options.num_action_chunks,
            denoising_steps=options.denoising_steps,
            env_type=options.env_type,
            device=torch.device(options.device),
            dtype=torch_dtype,
        )
        return policy, 0.0

    if spec is None:
        raise ValueError(f"{family} needs a Torch model recipe or an RL constructor")
    policy = build_from_recipe(
        spec,
        options.model_options,
        checkpoint_path=options.model_path,
        tokenizer_path=options.tokenizer_path,
        device=torch.device(options.device),
        torch_dtype=torch_dtype,
    )
    return policy, 0.0
