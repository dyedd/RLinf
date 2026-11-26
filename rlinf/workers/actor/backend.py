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

"""Registration and selection of embodied training backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from omegaconf import DictConfig

if TYPE_CHECKING:
    from rlinf.scheduler.worker.worker import Worker


class EmbodiedActorSelector(Protocol):
    def __call__(self, cfg: DictConfig) -> type[Worker]: ...


class EmbodiedBackendValidator(Protocol):
    def __call__(self, cfg: DictConfig) -> DictConfig: ...


@dataclass(frozen=True, kw_only=True)
class EmbodiedBackend:
    actor_selector: EmbodiedActorSelector
    validator: EmbodiedBackendValidator


EMBODIED_BACKENDS: dict[str, EmbodiedBackend] = {}


def register_embodied_backend(
    name: str,
    actor_selector: EmbodiedActorSelector,
    validator: EmbodiedBackendValidator,
) -> None:
    """Register an external backend's worker selector and root-config validator."""
    if not name or name in ("fsdp", "megatron"):
        raise ValueError(f"Expected an external backend name, got {name!r}.")
    if not callable(actor_selector) or not callable(validator):
        raise TypeError("Backend actor_selector and validator must be callable.")
    if name in EMBODIED_BACKENDS:
        raise ValueError(f"Embodied backend {name!r} is already registered.")
    EMBODIED_BACKENDS[name] = EmbodiedBackend(
        actor_selector=actor_selector, validator=validator
    )


def get_embodied_backend(name: str) -> EmbodiedBackend | None:
    """Load the selected builtin backend or return an external registration."""
    if name == "loongforge" and name not in EMBODIED_BACKENDS:
        from rlinf.hybrid_engines.loongforge.extension import register

        register()
    return EMBODIED_BACKENDS.get(name)
