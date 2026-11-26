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

from loongforge.embodied.engine.engine import OptimizerParamGroup
from loongforge.embodied.train.training_args import TrainingArgs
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
    grouped_parameters: dict[float, list[nn.Parameter]] = {}
    value_parameters: list[nn.Parameter] = []
    for parameter_name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if "value_head" in parameter_name:
            value_parameters.append(parameter)
            continue
        multiplier = 1.0
        for pattern, configured_multiplier in learning_rate_multipliers.items():
            if pattern in parameter_name:
                if not isfinite(configured_multiplier) or configured_multiplier <= 0:
                    raise ValueError(
                        f"Expected positive finite lr multiplier for {pattern!r}."
                    )
                multiplier = float(configured_multiplier)
                break
        grouped_parameters.setdefault(training_args.lr_base * multiplier, []).append(
            parameter
        )
    parameter_groups: list[OptimizerParamGroup] = [
        {
            "params": parameters,
            "lr": learning_rate,
            "betas": (training_args.adam_beta1, training_args.adam_beta2),
            "weight_decay": training_args.weight_decay,
            "eps": training_args.adam_eps,
            "name": "actor",
        }
        for learning_rate, parameters in sorted(grouped_parameters.items())
    ]
    if value_parameters:
        parameter_groups.append(
            {
                "params": value_parameters,
                "lr": float(value_learning_rate),
                "betas": (training_args.adam_beta1, training_args.adam_beta2),
                "weight_decay": training_args.weight_decay,
                "eps": training_args.adam_eps,
                "name": "critic",
            }
        )
    if not parameter_groups:
        raise ValueError("The actor policy has no trainable parameters.")
    return parameter_groups
