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

"""Delegate actor training state and lifecycle to the LoongForge engine."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch
from loongforge.engines.torch.distributed.checkpoint import CheckpointValue
from loongforge.engines.torch.distributed.utils import freeze_modules
from loongforge.engines.torch.optimizer.tensor_wise_optimizer.config import (
    TensorWiseConfig,
)
from loongforge.engines.torch.runner import (
    ModelArgument,
    ModelResult,
    TorchEngine,
)
from loongforge.models.embodied.rl.interface import RLRequest, RLResult
from omegaconf import DictConfig, open_dict
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from rlinf.hybrid_engines.loongforge.config import build_training_args
from rlinf.hybrid_engines.loongforge.optimizer import build_parameter_groups
from rlinf.hybrid_engines.weight_syncer.base import WeightSyncer
from rlinf.hybrid_engines.weight_syncer.patch_syncer import PatchWeightSyncer
from rlinf.models import get_model
from rlinf.models.embodiment.base_policy import compile_policy_blocks
from rlinf.models.embodiment.loongforge.capabilities import (
    get_policy_owner,
    validate_policy_capabilities,
)
from rlinf.models.embodiment.loongforge.policy import LoongForgePolicy
from rlinf.scheduler.cluster.cluster import Cluster
from rlinf.scheduler.worker.worker import Worker, WorkerMeta
from rlinf.utils.utils import collect_param_names_need_sync


def build_role_policy(model_config: DictConfig) -> nn.Module:
    """Construct the configured role through its registered model owner."""
    model = get_model(model_config)
    if not isinstance(model, nn.Module):
        raise ValueError(
            f"Expected an embodied policy builder for {model_config.model_type!r}."
        )
    get_policy_owner(model)
    return model


class LoongForgeActorRuntime(metaclass=WorkerMeta):
    engine: TorchEngine
    cfg: DictConfig
    replay_with_previous_logprobs: bool
    policy_model: nn.Module
    weight_syncer: WeightSyncer
    param_names_need_sync: list[str]
    critic_warmup_steps: int
    version: int
    _logger: logging.Logger

    def initialize_training_engine(
        self, cfg: DictConfig, world_size: int, rank: int
    ) -> None:
        self.cfg = cfg
        self._logger = Worker.logger
        training_args = build_training_args(cfg, world_size)
        if Worker.torch_platform is not None and Worker.torch_platform.is_available():
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            Worker.torch_platform.set_device(local_rank)
            device = torch.device(Worker.torch_device_type, local_rank)
        else:
            device = torch.device("cpu")
        tensor_wise_config = None
        if training_args.use_tensor_wise_optimizer:
            options = cfg.actor.model.get("model_options", {}).get("tensor_wise", {})
            tensor_wise_config = TensorWiseConfig(**options)
        self.engine = TorchEngine(
            training_args,
            device=device,
            rank=rank,
            world_size=world_size,
            timeout=Cluster.get_collective_timeout(),
            tensor_wise_config=tensor_wise_config,
        )
        self.engine.initialize_runtime()
        self.critic_warmup_steps = int(
            cfg.actor.get("optim", {}).get("critic_warmup_steps", 0) or 0
        )
        self.param_names_need_sync = []

    @property
    def model(self) -> nn.Module:
        assert self.engine.model is not None
        return self.engine.model

    @property
    def optimizer(self) -> Optimizer:
        assert self.engine.optimizer is not None
        return self.engine.optimizer

    @property
    def lr_scheduler(self) -> LRScheduler:
        assert self.engine.scheduler is not None
        return self.engine.scheduler

    @property
    def grad_scaler(self) -> torch.amp.GradScaler:
        return self.engine.scaler

    @property
    def optimizer_steps(self) -> int:
        return self.engine.completed_steps

    @property
    def device(self) -> torch.device:
        return self.engine.device

    @property
    def is_weight_offloaded(self) -> bool:
        return self.engine.model_offloaded

    @property
    def is_optimizer_offloaded(self) -> bool:
        return self.engine.optimizer_offloaded

    def model_provider_func(self) -> nn.Module:
        model_config = self.cfg.actor.model
        if self.engine.training_args.init_on_meta:
            model_config = deepcopy(model_config)
            with open_dict(model_config):
                model_config.device = "cpu"
                model_config.load_to_device = False
        model = build_role_policy(model_config)
        self.replay_with_previous_logprobs = isinstance(
            get_policy_owner(model), LoongForgePolicy
        )
        checkpoint_path = self.cfg.runner.get("ckpt_path")
        if checkpoint_path:
            weights = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model.load_state_dict(weights, strict=True)
        if self.engine.training_args.freeze_modules:
            freeze_modules(model, self.engine.training_args.freeze_modules)
        return model

    def _syncer_filters_frozen_params(self) -> bool:
        return (
            isinstance(self.weight_syncer, PatchWeightSyncer)
            and self.weight_syncer.init_sync_enabled
            and self.weight_syncer.init_sync_prefixes is None
        )

    def setup_model_and_optimizer(self) -> None:
        model = self.model_provider_func()
        validate_policy_capabilities(model, self.cfg)
        if self.critic_warmup_steps and not any(
            "value_head" in name and parameter.requires_grad
            for name, parameter in model.named_parameters()
        ):
            raise ValueError(
                "critic_warmup_steps requires trainable value_head parameters."
            )
        if self._syncer_filters_frozen_params():
            self.param_names_need_sync = collect_param_names_need_sync(model)
        else:
            self.param_names_need_sync = list(model.state_dict())
        self.policy_model = model
        self.engine.setup(
            model,
            param_groups=build_parameter_groups(
                model, self.cfg, self.engine.training_args
            ),
            use_fp32_master_weights=self.cfg.actor.get("optim", {}).get(
                "use_fp32_master_params", False
            ),
        )

    def get_policy_model(self) -> nn.Module:
        return get_policy_owner(self.policy_model)

    def compile_training_models(self) -> None:
        if self.engine.training_args.cuda_graph_impl != "none":
            return
        if not compile_policy_blocks(self.get_policy_model(), role="actor"):
            self.engine.compile_model(self.model)

    def forward_model(
        self,
        arguments: dict[str, ModelArgument | RLRequest],
        *,
        model: nn.Module | None = None,
    ) -> ModelResult | RLResult:
        if model is not None and model is not self.model:
            with self.engine.inference_context(model) as resident_model:
                return self.engine.forward(arguments, model=resident_model)
        return self.engine.forward(arguments, model=model)

    def forward_context(self) -> AbstractContextManager[None]:
        return nullcontext()

    def before_micro_batch(
        self, model: nn.Module, is_last_micro_batch: bool
    ) -> AbstractContextManager[None]:
        return self.engine.before_micro_batch(is_last=is_last_micro_batch, model=model)

    def backward(self, loss: torch.Tensor) -> None:
        self.engine.backward(loss)

    def optimizer_step(self) -> tuple[float, list[float]]:
        if self.optimizer_steps >= self.critic_warmup_steps:
            return self.engine.optimizer_step()

        gradient_norm, learning_rates = self.engine.optimizer_step(
            active_group="critic"
        )
        if self.optimizer_steps >= self.critic_warmup_steps:
            self.engine.reset_optimizer(
                param_groups=build_parameter_groups(
                    self.policy_model, self.cfg, self.engine.training_args
                ),
                use_fp32_master_weights=self.cfg.actor.optim.get(
                    "use_fp32_master_params", False
                ),
            )
            self.critic_warmup_steps = 0
        return gradient_norm, [0.0] * len(learning_rates)

    def build_optimizer_step_metrics(
        self, grad_norm: float, lr_list: list[float]
    ) -> dict[str, float]:
        metrics = {"actor/grad_norm": grad_norm}
        for group, rate in zip(self.optimizer.param_groups, lr_list):
            role = group.get("semantic_group_name", group.get("name", "actor"))
            metrics.setdefault(f"{role}/lr", rate)
        return metrics

    def step_scheduler(self) -> None:
        self.engine.scheduler_step()

    def get_model_state_dict(
        self, cpu_offload: bool, full_state_dict: bool
    ) -> dict[str, torch.Tensor]:
        return self.engine.export_weights(
            cpu_offload=cpu_offload, full_state_dict=full_state_dict
        )

    def load_model_with_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        cpu_offload: bool,
        full_state_dict: bool,
    ) -> None:
        self.engine.load_weights(state_dict)

    def offload_param_and_grad(self, offload_grad: bool = False) -> None:
        self.engine.offload_model(include_gradients=offload_grad)

    def load_param_and_grad(
        self, device_id: int | torch.device, load_grad: bool = False
    ) -> None:
        if isinstance(device_id, torch.device) and device_id != self.device:
            raise ValueError(f"Expected engine device {self.device}, got {device_id}.")
        self.engine.onload_model(include_gradients=load_grad)

    def offload_optimizer(self) -> None:
        self.engine.offload_optimizer()

    def load_optimizer(self, device_id: int | torch.device) -> None:
        if isinstance(device_id, torch.device) and device_id != self.device:
            raise ValueError(f"Expected engine device {self.device}, got {device_id}.")
        self.engine.onload_optimizer()

    def get_algorithm_checkpoint_state(self) -> dict[str, CheckpointValue]:
        state: dict[str, CheckpointValue] = {
            "critic_warmup_steps": self.critic_warmup_steps
        }
        if self.cfg.actor.get("enable_sft_co_train", False):
            state["train_epoch"] = self.train_epoch
        return state

    def restore_algorithm_checkpoint_state(
        self, state: dict[str, CheckpointValue]
    ) -> None:
        warmup_steps = state["critic_warmup_steps"]
        if not isinstance(warmup_steps, int):
            raise ValueError("Checkpoint critic_warmup_steps must be an integer.")
        self.critic_warmup_steps = warmup_steps
        if self.cfg.actor.get("enable_sft_co_train", False):
            train_epoch = state["train_epoch"]
            if not isinstance(train_epoch, int):
                raise ValueError("Checkpoint train_epoch must be an integer.")
            self.train_epoch = train_epoch
            self.data_loader.set_epoch(train_epoch)
            self.sft_iterator = iter(self.data_loader)

    @contextmanager
    def checkpoint_context(self) -> Iterator[None]:
        restore_model_offload = self.is_weight_offloaded
        restore_optimizer_offload = self.is_optimizer_offloaded
        try:
            if restore_model_offload:
                self.load_param_and_grad(self.device)
            if restore_optimizer_offload:
                self.load_optimizer(self.device)
            yield
        finally:
            if restore_model_offload and not self.is_weight_offloaded:
                self.offload_param_and_grad(True)
            if restore_optimizer_offload and not self.is_optimizer_offloaded:
                self.offload_optimizer()

    def save_checkpoint(self, save_path: str, step: int = 0) -> None:
        args = self.engine.training_args
        if args.use_lora and args.save_training_state:
            # Resume also needs the value head and any other trainable policy parameters.
            args = replace(args, use_lora=False)
        with self.checkpoint_context():
            self.engine.save_checkpoint(
                Path(save_path),
                step=step,
                training_args=args,
                wait=not args.async_save
                or step >= self.cfg.runner.get("max_epochs", 0)
                or step == self.cfg.runner.get("max_steps"),
                extra_state={
                    "actor_version": self.version,
                    "algorithm_state": self.get_algorithm_checkpoint_state(),
                },
            )

    def load_checkpoint(self, load_path: str) -> None:
        with self.checkpoint_context():
            extra_state = self.engine.load_checkpoint(Path(load_path))
            actor_version = extra_state["actor_version"]
            algorithm_state = extra_state["algorithm_state"]
            if not isinstance(actor_version, int) or isinstance(actor_version, bool):
                raise ValueError("Checkpoint actor_version must be an integer.")
            if not isinstance(algorithm_state, dict):
                raise ValueError("Checkpoint algorithm_state must be a mapping.")
            self.set_global_step(actor_version)
            self.restore_algorithm_checkpoint_state(algorithm_state)

    def close(self) -> None:
        self.engine.close()
