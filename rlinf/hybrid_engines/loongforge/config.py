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

"""Merge host optimizer and batch settings into LoongForge training arguments."""

from __future__ import annotations

from dataclasses import asdict, fields
from math import isfinite
from typing import TypeAlias, get_args, get_origin

from loongforge.training.torch_args import TrainingArgs, validate_tensor_wise_args
from omegaconf import DictConfig, OmegaConf
from pydantic import JsonValue

ConfigurationValue: TypeAlias = JsonValue

HOST_TRAINING_FIELDS: dict[str, str] = {
    "lr": "lr_base",
    "adam_beta1": "adam_beta1",
    "adam_beta2": "adam_beta2",
    "adam_eps": "adam_eps",
    "weight_decay": "weight_decay",
    "clip_grad": "clip_grad",
    "total_training_steps": "train_iters",
    "lr_scheduler": "lr_decay_style",
    "lr_warmup_steps": "lr_warmup_iters",
    "min_lr": "min_lr",
    "num_cycles": "num_cycles",
}


def resolve_optimizer_overrides(
    optimizer_config: DictConfig | dict[str, ConfigurationValue],
    training_args: TrainingArgs,
) -> dict[str, ConfigurationValue]:
    """Translate host optimizer settings without copying runtime defaults."""
    overrides = {
        training_name: optimizer_config[host_name]
        for host_name, training_name in HOST_TRAINING_FIELDS.items()
        if host_name in optimizer_config
    }
    warmup_steps = overrides.get("lr_warmup_iters", training_args.lr_warmup_iters)
    if not isinstance(warmup_steps, int) or isinstance(warmup_steps, bool):
        raise ValueError("lr_warmup_steps must be an integer.")
    if warmup_steps < 0:
        warmup_ratio = optimizer_config.get("lr_warmup_steps_ratio", 0.0)
        if (
            not isinstance(warmup_ratio, (int, float))
            or isinstance(warmup_ratio, bool)
            or not isfinite(warmup_ratio)
            or not 0 <= warmup_ratio <= 1
        ):
            raise ValueError("lr_warmup_steps_ratio must be finite and lie in [0, 1].")
        training_steps = overrides.get("train_iters", training_args.train_iters)
        if (
            not isinstance(training_steps, int)
            or isinstance(training_steps, bool)
            or training_steps < 0
        ):
            raise ValueError("total_training_steps must be a non-negative integer.")
        warmup_steps = int(warmup_ratio * training_steps)
        overrides["lr_warmup_iters"] = warmup_steps
    scheduler = optimizer_config.get("lr_scheduler")
    if scheduler == "constant" and warmup_steps > 0:
        overrides["lr_decay_style"] = "constant_with_warmup"
    elif scheduler == "cosine":
        overrides["lr_decay_style"] = "cosine_with_min_lr"
    minimum_learning_rate_ratio = optimizer_config.get("min_lr_rate")
    if minimum_learning_rate_ratio is not None:
        if (
            not isinstance(minimum_learning_rate_ratio, (int, float))
            or isinstance(minimum_learning_rate_ratio, bool)
            or not isfinite(minimum_learning_rate_ratio)
            or not 0 <= minimum_learning_rate_ratio <= 1
        ):
            raise ValueError("min_lr_rate must be finite and lie in [0, 1].")
        learning_rate = overrides.get("lr_base", training_args.lr_base)
        if (
            not isinstance(learning_rate, (int, float))
            or isinstance(learning_rate, bool)
            or learning_rate <= 0
        ):
            raise ValueError("lr must be finite and positive.")
        overrides["min_lr"] = minimum_learning_rate_ratio * learning_rate
    return overrides


def build_training_args(cfg: DictConfig, world_size: int) -> TrainingArgs:
    """Resolve runtime overrides and reject conflicting host settings."""
    if world_size <= 0:
        raise ValueError(f"Expected positive actor world size, got {world_size}.")
    micro_batch_size = cfg.actor.micro_batch_size
    global_batch_size = cfg.actor.global_batch_size
    if (
        not isinstance(micro_batch_size, int)
        or isinstance(micro_batch_size, bool)
        or not isinstance(global_batch_size, int)
        or isinstance(global_batch_size, bool)
        or micro_batch_size <= 0
        or global_batch_size <= 0
        or global_batch_size % (micro_batch_size * world_size)
    ):
        raise ValueError(
            "actor.global_batch_size must be positive and divisible by "
            f"actor.micro_batch_size * actor world size, got {global_batch_size}, "
            f"{micro_batch_size}, {world_size}."
        )
    runtime_config = cfg.actor.get("loongforge_config", {})
    if not isinstance(runtime_config, (DictConfig, dict)):
        raise ValueError("actor.loongforge_config must be a mapping.")
    overrides: dict[str, ConfigurationValue] = (
        OmegaConf.to_container(runtime_config, resolve=True)
        if isinstance(runtime_config, DictConfig)
        else dict(runtime_config)
    )
    training_fields = {
        training_field.name: training_field for training_field in fields(TrainingArgs)
    }
    unknown_fields = set(overrides) - training_fields.keys()
    if unknown_fields:
        raise ValueError(
            f"Unknown actor.loongforge_config fields: {sorted(unknown_fields)}."
        )
    host_values: dict[str, ConfigurationValue] = {
        "per_device_batch_size": micro_batch_size,
        "gradient_accumulation_steps": global_batch_size
        // micro_batch_size
        // world_size,
    }
    if cfg.actor.model.get("precision") is not None:
        from rlinf.config import torch_dtype_from_precision

        host_values["dtype"] = str(
            torch_dtype_from_precision(cfg.actor.model.precision)
        ).removeprefix("torch.")
    if "seed" in cfg.actor:
        host_values["seed"] = cfg.actor.seed
    host_values.update(
        resolve_optimizer_overrides(cfg.actor.get("optim", {}), TrainingArgs())
    )
    if "is_lora" in cfg.actor.model:
        host_values["use_lora"] = cfg.actor.model.is_lora
    for training_name, host_value in host_values.items():
        if training_name in overrides and overrides[training_name] != host_value:
            raise ValueError(
                f"actor.loongforge_config.{training_name}={overrides[training_name]!r} "
                f"conflicts with host setting {host_value!r}."
            )
    overrides.update(host_values)
    defaults = asdict(TrainingArgs())
    for training_name, training_value in overrides.items():
        default = defaults[training_name]
        if isinstance(default, bool) and not isinstance(training_value, bool):
            raise ValueError(
                f"actor.loongforge_config.{training_name} must be boolean."
            )
        if isinstance(default, int) and not isinstance(default, bool):
            if not isinstance(training_value, int) or isinstance(training_value, bool):
                raise ValueError(
                    f"actor.loongforge_config.{training_name} must be an integer."
                )
        if isinstance(default, float):
            if not isinstance(training_value, (int, float)) or isinstance(
                training_value, bool
            ):
                raise ValueError(
                    f"actor.loongforge_config.{training_name} must be numeric."
                )
            if not isfinite(training_value):
                raise ValueError(
                    f"actor.loongforge_config.{training_name} must be finite."
                )
        if isinstance(default, str) and not isinstance(training_value, str):
            raise ValueError(
                f"actor.loongforge_config.{training_name} must be a string."
            )
        declared_types = get_args(training_fields[training_name].type)
        if default is None and training_value is not None:
            if str in declared_types and not isinstance(training_value, str):
                raise ValueError(
                    f"actor.loongforge_config.{training_name} must be a string or null."
                )
            if int in declared_types and (
                not isinstance(training_value, int) or isinstance(training_value, bool)
            ):
                raise ValueError(
                    f"actor.loongforge_config.{training_name} must be an integer or null."
                )
        list_types = [
            annotation
            for annotation in (training_fields[training_name].type, *declared_types)
            if get_origin(annotation) is list
        ]
        if list_types and training_value is not None:
            element_type = get_args(list_types[0])[0]
            if not isinstance(training_value, list) or any(
                not isinstance(element, element_type)
                or element_type is int
                and isinstance(element, bool)
                for element in training_value
            ):
                raise ValueError(
                    f"actor.loongforge_config.{training_name} must be a list of {element_type.__name__}."
                )
        choices = training_fields[training_name].metadata.get("choices")
        if choices and training_value not in choices:
            raise ValueError(
                f"actor.loongforge_config.{training_name} must be one of {choices}."
            )
    if overrides.get("cuda_graph_impl") == "local":
        overrides.setdefault("cuda_graph_scope", "per_microbatch")
    if overrides.get("use_tensor_wise_optimizer") or overrides.get("async_save"):
        overrides.setdefault("save_format", "dcp")
    training_args = TrainingArgs(**overrides)
    optimizer_config = cfg.actor.get("optim", {})
    critic_warmup_steps = optimizer_config.get("critic_warmup_steps", 0)
    if critic_warmup_steps is None:
        critic_warmup_steps = 0
    if (
        not isinstance(critic_warmup_steps, int)
        or isinstance(critic_warmup_steps, bool)
        or critic_warmup_steps < 0
    ):
        raise ValueError(
            "actor.optim.critic_warmup_steps must be a non-negative integer."
        )
    value_learning_rate = optimizer_config.get("value_lr", training_args.lr_base)
    if (
        not isinstance(value_learning_rate, (int, float))
        or isinstance(value_learning_rate, bool)
        or not isfinite(value_learning_rate)
        or value_learning_rate <= 0
    ):
        raise ValueError("actor.optim.value_lr must be finite and positive.")
    component_updates = cfg.algorithm.loss_type in {"embodied_sac", "rlt_ac", "rlt_td3"}
    if training_args.distributed_strategy == "deepspeed":
        if not training_args.deepspeed_config:
            raise ValueError(
                "DeepSpeed requires actor.loongforge_config.deepspeed_config."
            )
        if optimizer_config.get("use_fp32_master_params", False):
            raise ValueError("DeepSpeed manages its own master weights.")
        if component_updates or critic_warmup_steps:
            raise ValueError(
                "DeepSpeed requires full-policy updates without critic warmup."
            )
        if cfg.actor.get("enable_offload", False):
            raise ValueError(
                "Use DeepSpeed offload instead of actor.enable_offload with ZeRO-2."
            )
        if training_args.init_on_meta or training_args.async_save:
            raise ValueError(
                "DeepSpeed requires eager initialization and synchronous checkpoints."
            )
    if training_args.init_on_meta and training_args.distributed_strategy != "fsdp":
        raise ValueError("init_on_meta requires distributed_strategy=fsdp.")
    if training_args.optimizer.lower() == "dmuon" and (
        training_args.init_on_meta or training_args.async_save
    ):
        raise ValueError(
            "DMuon requires materialized weights and synchronous PT checkpoints."
        )
    if training_args.use_tensor_wise_optimizer:
        validate_tensor_wise_args(
            training_args, str(cfg.actor.model.model_type).removeprefix("loongforge_")
        )
        if component_updates:
            raise ValueError(
                "TensorWise requires one optimizer for all trainable parameters."
            )
    if training_args.optimizer.lower() == "muon" and (
        training_args.distributed_strategy != "ddp" or training_args.zero_optimizer
    ):
        raise ValueError(
            "Muon requires unsharded parameters with distributed_strategy=ddp."
        )
    if training_args.async_save and training_args.save_format != "dcp":
        raise ValueError("async_save requires save_format=dcp.")
    if training_args.hsdp_shard_size is not None and (
        training_args.hsdp_shard_size <= 0 or world_size % training_args.hsdp_shard_size
    ):
        raise ValueError(
            "hsdp_shard_size must be positive and divide actor world size."
        )
    if (
        training_args.hsdp_shard_size is not None
        and training_args.distributed_strategy != "fsdp"
    ):
        raise ValueError("hsdp_shard_size requires distributed_strategy=fsdp.")
    if training_args.zero_optimizer and training_args.distributed_strategy != "ddp":
        raise ValueError("zero_optimizer requires distributed_strategy=ddp.")
    if training_args.optimizer.lower() == "dmuon" and training_args.dtype == "float16":
        raise ValueError("DMuon requires float32 or bfloat16 training.")
    if training_args.optimizer.lower() == "dmuon" and critic_warmup_steps:
        raise ValueError(
            "DMuon critic warmup requires a dedicated parameter-subset gradient protocol."
        )
    if training_args.optimizer.lower() == "dmuon" and component_updates:
        raise ValueError(
            "DMuon component optimizers require a dedicated parameter-subset gradient protocol."
        )
    if training_args.fp8_min_dim <= 0 or training_args.fsdp_delta_fp8_block <= 0:
        raise ValueError("FP8 minimum dimension and Delta-FP8 block must be positive.")
    if not 0 <= training_args.adam_beta1 < 1 or not 0 <= training_args.adam_beta2 < 1:
        raise ValueError("Adam betas must lie in [0, 1).")
    if (
        training_args.adam_eps <= 0
        or training_args.weight_decay < 0
        or training_args.lr_warmup_iters < 0
    ):
        raise ValueError(
            "Optimizer epsilon must be positive; weight decay and warmup steps must be non-negative."
        )
    if (
        training_args.lr_base <= 0
        or training_args.clip_grad < 0
        or training_args.train_iters < 0
    ):
        raise ValueError(
            "Learning rate must be positive; gradient clip and training steps must be non-negative."
        )
    if training_args.train_iters == 0 and training_args.lr_decay_style not in {
        "constant",
        "constant_with_warmup",
    }:
        raise ValueError(
            "A non-constant scheduler requires positive total training steps."
        )
    reshard_values = [training_args.fsdp_reshard_default]
    reshard_overrides = training_args.fsdp_reshard_module_overrides
    if reshard_overrides is not None:
        if not isinstance(reshard_overrides, dict) or any(
            not isinstance(name, str) or not name for name in reshard_overrides
        ):
            raise ValueError(
                "fsdp_reshard_module_overrides must map module names to reshard settings."
            )
        reshard_values.extend(reshard_overrides.values())
    for reshard in reshard_values:
        if (
            reshard is not None
            and not isinstance(reshard, bool)
            and (not isinstance(reshard, int) or reshard <= 1)
        ):
            raise ValueError(
                "FSDP reshard settings must be boolean, null, or an integer greater than one."
            )
    return training_args
