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

"""LoongForge policy entry point for the built-in RLinf model registry."""

import torch
from loongforge.integrations.rlinf.policy import (
    LoongForgePolicy,
    PolicyConfig,
    build_policy,
    resolve_lora_config,
)
from loongforge.models.embodied.registry import build_rl_model
from omegaconf import DictConfig

__all__ = ["PolicyConfig", "resolve_lora_config", "LoongForgePolicy", "get_model"]


def get_model(cfg: DictConfig, torch_dtype: torch.dtype) -> LoongForgePolicy:
    """Build a policy with the same model factory as the external extension."""
    return build_policy(cfg, torch_dtype, build_rl_model)
