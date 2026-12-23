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

"""RLT update-budget metadata shared by synchronous and asynchronous workers."""

from __future__ import annotations

from loongforge.engines.torch.distributed.checkpoint import CheckpointValue

from rlinf.scheduler.worker.worker import WorkerMeta


class LoongForgeRLTCheckpoint(metaclass=WorkerMeta):
    def get_algorithm_checkpoint_state(self) -> dict[str, CheckpointValue]:
        state = super().get_algorithm_checkpoint_state()
        state["rlt_counters"] = {
            "transitions_since_train": self.transitions_since_train,
            "episodes_since_train": self.episodes_since_train,
            "total_transitions_added": self.total_transitions_added,
            "total_episodes_added": self.total_episodes_added,
            "warmup_ready_total_transitions": self._warmup_ready_total_transitions,
            "warmup_ready_total_episodes": self._warmup_ready_total_episodes,
            "pending_update_budget": self.pending_update_budget,
        }
        return state

    def restore_algorithm_checkpoint_state(
        self, state: dict[str, CheckpointValue]
    ) -> None:
        super().restore_algorithm_checkpoint_state(state)
        counters = state["rlt_counters"]
        if not isinstance(counters, dict):
            raise ValueError("Checkpoint RLT counters must be a mapping.")
        required_counters = (
            "transitions_since_train",
            "episodes_since_train",
            "total_transitions_added",
            "total_episodes_added",
            "pending_update_budget",
        )
        if any(
            not isinstance(counters[name], int) or counters[name] < 0
            for name in required_counters
        ):
            raise ValueError("Checkpoint RLT counters must be non-negative integers.")
        warmup_transitions = counters["warmup_ready_total_transitions"]
        warmup_episodes = counters["warmup_ready_total_episodes"]
        if (
            warmup_transitions is not None
            and not isinstance(warmup_transitions, int)
            or warmup_episodes is not None
            and not isinstance(warmup_episodes, int)
        ):
            raise ValueError("Checkpoint RLT warmup counters must be integers or null.")
        self.transitions_since_train = counters["transitions_since_train"]
        self.episodes_since_train = counters["episodes_since_train"]
        self.total_transitions_added = counters["total_transitions_added"]
        self.total_episodes_added = counters["total_episodes_added"]
        self.pending_update_budget = counters["pending_update_budget"]
        self._warmup_ready_total_transitions = warmup_transitions
        self._warmup_ready_total_episodes = warmup_episodes
