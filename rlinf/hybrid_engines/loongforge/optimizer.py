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

"""Preserve host policy and value learning rates on canonical model parameters."""

from __future__ import annotations

from math import isfinite
from typing import Protocol, runtime_checkable

from loongforge.engines.torch.optimizer.lr_scheduler import build_param_groups
from loongforge.engines.torch.optimizer.optimizer import OptimizerParamGroup
from loongforge.training.torch_args import TrainingArgs
from omegaconf import DictConfig
from torch import nn


@runtime_checkable
class LearningRateMultipliers(Protocol):
    lr_multipliers: dict[str, float]


def build_parameter_groups(
    model: nn.Module, cfg: DictConfig, training_args: TrainingArgs
) -> list[OptimizerParamGroup]:
    """Group trainable parameters once, before distributed wrapping."""
    optimizer_config = cfg.actor.get("optim", {})
    value_learning_rate = optimizer_config.get("value_lr", training_args.lr_base)
    if (
        not isinstance(value_learning_rate, (int, float))
        or isinstance(value_learning_rate, bool)
        or not isfinite(value_learning_rate)
        or value_learning_rate <= 0
    ):
        raise ValueError("actor.optim.value_lr must be finite and positive.")
    learning_rate_multipliers = (
        model.lr_multipliers if isinstance(model, LearningRateMultipliers) else {}
    )

    def fallback_lr(name: str) -> float:
        if "value_head" in name:
            return float(value_learning_rate)
        for pattern, multiplier in learning_rate_multipliers.items():
            if pattern in name:
                if not isfinite(multiplier) or multiplier <= 0:
                    raise ValueError(
                        f"Expected positive finite lr multiplier for {pattern!r}."
                    )
                return training_args.lr_base * multiplier
        return training_args.lr_base

    names = {parameter: name for name, parameter in model.named_parameters()}
    grouped_parameters: dict[tuple[str, float, float], list[nn.Parameter]] = {}
    for group in build_param_groups(model, training_args, fallback_lr=fallback_lr):
        decay = group.get("weight_decay", training_args.weight_decay)
        for parameter in group["params"]:
            role = "critic" if "value_head" in names[parameter] else "actor"
            grouped_parameters.setdefault((role, group["lr"], decay), []).append(
                parameter
            )
    if not grouped_parameters:
        raise ValueError("The actor policy has no trainable parameters.")
    return [
        {
            "params": parameters,
            "lr": rate,
            "betas": (training_args.adam_beta1, training_args.adam_beta2),
            "weight_decay": decay,
            "eps": training_args.adam_eps,
            "name": role,
        }
        for (role, rate, decay), parameters in sorted(grouped_parameters.items())
    ]
