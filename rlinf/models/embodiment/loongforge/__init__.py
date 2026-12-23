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

"""LoongForge embodied policy package and built-in RLinf model registration."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from loongforge.models.catalog import ModelSpec
    from omegaconf import DictConfig

    from .policy import LoongForgePolicy

__all__ = ["get_recipes", "build_model", "register"]


def get_recipes() -> dict[str, ModelSpec]:
    """Load packaged LoongForge Torch recipes without importing model implementations."""
    from loongforge.models.catalog import (
        MODEL_CONFIG_REGISTRY,
        ModelSpec,
        TrainingEngine,
    )

    return {
        f"loongforge_{name}": ModelSpec(
            engine=TrainingEngine.TORCH, model_family=family, yaml_file=filename
        )
        for family, recipes in MODEL_CONFIG_REGISTRY[TrainingEngine.TORCH].items()
        for name, filename in recipes.items()
    }


def build_model(cfg: DictConfig, torch_dtype: torch.dtype) -> LoongForgePolicy:
    """Build a policy with LoongForge device placement and adapter setup."""
    from .policy import get_model

    return get_model(cfg, torch_dtype)


def register() -> None:
    """Register LoongForge recipe names in the current process's RLinf model registry."""
    from rlinf.config import SupportedModel
    from rlinf.models import register_model

    for name in get_recipes():
        if name not in SupportedModel.models:
            register_model(name, build_model, builder_owns_setup=True)
    # Older configurations and out-of-tree policies use the generic selector.
    register_model("loongforge", build_model, force=True, builder_owns_setup=True)
