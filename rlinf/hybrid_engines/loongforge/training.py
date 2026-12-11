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
from dataclasses import replace
from pathlib import Path

import torch
from loongforge.engines.torch.engine import (
    CheckpointValue,
    ModelArgument,
    ModelResult,
    TorchEngine,
)
from loongforge.models.embodied.rl_interface import RLRequest
from omegaconf import DictConfig
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from rlinf.config import SupportedModel
from rlinf.hybrid_engines.loongforge.config import build_training_args
from rlinf.hybrid_engines.loongforge.optimizer import build_parameter_groups
from rlinf.models import get_model as get_native_model
from rlinf.models.embodiment.loongforge.capabilities import (
    get_policy_owner,
    validate_policy_capabilities,
)
from rlinf.models.embodiment.loongforge.policy import get_model
from rlinf.scheduler.cluster.cluster import Cluster
from rlinf.scheduler.worker.worker import Worker, WorkerMeta


def build_role_policy(
    model_config: DictConfig, compute_dtype: torch.dtype
) -> nn.Module:
    """Construct the configured role through its registered model owner."""
    if model_config.model_type == "loongforge":
        model = get_model(model_config, torch_dtype=compute_dtype)
    else:
        model = get_native_model(model_config)
    if not isinstance(model, nn.Module):
        raise ValueError(
            f"Expected an embodied policy builder for {model_config.model_type!r}."
        )
    get_policy_owner(model)
    return model


class LoongForgeActorRuntime(metaclass=WorkerMeta):
    engine: TorchEngine
    cfg: DictConfig
    policy_model: nn.Module
    param_names_need_sync: list[str]
    critic_warmup_steps: int
    version: int
    _logger: logging.Logger

    def initialize_training_engine(
        self, cfg: DictConfig, world_size: int, rank: int
    ) -> None:
        from rlinf.hybrid_engines.loongforge.extension import register

        register()
        self.cfg = cfg
        self._logger = Worker.logger
        training_args = build_training_args(cfg, world_size)
        if Worker.torch_platform is not None and Worker.torch_platform.is_available():
            Worker.torch_platform.set_device(int(os.environ.get("LOCAL_RANK", "0")))
            device = torch.device(
                Worker.torch_device_type, int(os.environ.get("LOCAL_RANK", "0"))
            )
        else:
            device = torch.device("cpu")
        self.engine = TorchEngine(
            training_args,
            device=device,
            rank=rank,
            world_size=world_size,
            timeout=Cluster.get_collective_timeout(),
        )
        self.critic_warmup_steps = int(
            cfg.actor.get("optim", {}).get("critic_warmup_steps", 0) or 0
        )
        if self.critic_warmup_steps < 0:
            raise ValueError("actor.optim.critic_warmup_steps must be non-negative.")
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
        return (
            self.engine.model_residency is not None
            and self.engine.model_residency.offloaded
        )

    @property
    def is_optimizer_offloaded(self) -> bool:
        return self.engine.optimizer_offloaded

    def model_provider_func(self) -> nn.Module:
        model = build_role_policy(self.cfg.actor.model, self.engine.compute_dtype)
        checkpoint_path = self.cfg.runner.get("ckpt_path")
        if checkpoint_path:
            weights = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model.load_state_dict(weights, strict=True)
        return model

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
        self.engine.compile_model(self.model)

    def forward_model(
        self,
        arguments: dict[str, ModelArgument | RLRequest],
        *,
        model: nn.Module | None = None,
    ) -> ModelResult:
        if model is not None and model is not self.model:
            prepared_model = self.engine.prepare_inference_model(model)
            with self.engine.inference_context(prepared_model):
                return self.engine.forward(arguments, model=prepared_model)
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
        warming_up_critic = self.optimizer_steps < self.critic_warmup_steps
        actor_learning_rates: list[tuple[dict[str, ModelArgument], float]] = []
        if warming_up_critic:
            for parameter_group in self.optimizer.param_groups:
                if parameter_group["name"] == "actor":
                    actor_learning_rates.append(
                        (parameter_group, parameter_group["lr"])
                    )
                    parameter_group["lr"] = 0.0
                    if self.engine.training_args.optimizer.lower() != "dmuon":
                        for parameter in parameter_group["params"]:
                            parameter.grad = None
        try:
            gradient_norm, learning_rates = self.engine.optimizer_step()
        finally:
            for parameter_group, learning_rate in actor_learning_rates:
                parameter_group["lr"] = learning_rate
        if warming_up_critic:
            learning_rates = [0.0 for _ in self.optimizer.param_groups]
            if self.optimizer_steps >= self.critic_warmup_steps:
                self.engine.optimizer = self.engine.build_optimizer(
                    self.model,
                    param_groups=build_parameter_groups(
                        self.policy_model, self.cfg, self.engine.training_args
                    ),
                    use_fp32_master_weights=self.cfg.actor.get("optim", {}).get(
                        "use_fp32_master_params", False
                    ),
                )
                self.engine.scheduler = self.engine.build_scheduler(self.optimizer)
                self.critic_warmup_steps = 0
        return gradient_norm, learning_rates

    def build_optimizer_step_metrics(
        self, grad_norm: float, lr_list: list[float]
    ) -> dict[str, float]:
        metrics = {"actor/grad_norm": grad_norm, "actor/lr": lr_list[0]}
        if len(lr_list) > 1:
            metrics["critic/lr"] = lr_list[1]
        return metrics

    def step_scheduler(self) -> None:
        self.engine.scheduler_step()

    def get_forward_kwargs(
        self, prev_logprobs: torch.Tensor | None = None, *, recompute: bool = False
    ) -> dict[str, torch.Tensor | float | int]:
        if self.cfg.actor.model.model_type == "loongforge":
            return (
                {}
                if recompute or prev_logprobs is None
                else {"prev_logprobs": prev_logprobs}
            )
        model_type = SupportedModel(self.cfg.actor.model.model_type)
        if recompute:
            if model_type not in {SupportedModel.OPENVLA, SupportedModel.OPENVLA_OFT}:
                return {}
            sampling_config = self.cfg.rollout.sampling_params
            return {
                "temperature": sampling_config.temperature_train,
                "top_k": sampling_config.top_k,
            }
        if model_type in {
            SupportedModel.OPENVLA,
            SupportedModel.OPENVLA_OFT,
            SupportedModel.PI0_FAST,
        }:
            sampling_config = self.cfg.rollout.sampling_params
            temperature = sampling_config.temperature_train
            if model_type == SupportedModel.PI0_FAST and not sampling_config.do_sample:
                temperature = 1.0
            return {"temperature": temperature, "top_k": sampling_config.top_k}
        if (
            not recompute
            and prev_logprobs is not None
            and model_type
            in {
                SupportedModel.GR00T,
                SupportedModel.GR00T_N1D6,
                SupportedModel.GR00T_N1D7,
                SupportedModel.ABOT_M0,
            }
        ):
            return {"prev_logprobs": prev_logprobs}
        return {}

    def select_previous_logprobs(
        self, output: dict[str, torch.Tensor], prev_logprobs: torch.Tensor
    ) -> torch.Tensor:
        if self.cfg.actor.model.model_type == "loongforge":
            previous_logprobs = output.get("prev_logprobs")
            return prev_logprobs if previous_logprobs is None else previous_logprobs
        if SupportedModel(self.cfg.actor.model.model_type) in {
            SupportedModel.GR00T,
            SupportedModel.GR00T_N1D6,
            SupportedModel.GR00T_N1D7,
            SupportedModel.ABOT_M0,
        }:
            return output["prev_logprobs"]
        return prev_logprobs

    def reshape_recompute_logprob_gap(self, logprob_gap: torch.Tensor) -> torch.Tensor:
        if self.cfg.actor.model.model_type == "loongforge":
            return logprob_gap
        model_type = SupportedModel(self.cfg.actor.model.model_type)
        if model_type in {
            SupportedModel.OPENVLA,
            SupportedModel.OPENVLA_OFT,
            SupportedModel.LINGBOTVLAV2,
        }:
            return logprob_gap.reshape(
                *logprob_gap.shape[:-1], -1, self.cfg.actor.model.action_dim
            )
        return logprob_gap

    def get_loss_options(self) -> dict[str, float]:
        if self.cfg.actor.model.model_type != "loongforge" and SupportedModel(
            self.cfg.actor.model.model_type
        ) not in {
            SupportedModel.GR00T_N1D6,
            SupportedModel.GR00T_N1D7,
            SupportedModel.PI0_FAST,
            SupportedModel.LINGBOTVLAV2,
        }:
            return {}
        options = {
            name: self.cfg.algorithm[name]
            for name in ("clip_ratio_c", "clip_log_ratio_min", "clip_log_ratio_max")
            if self.cfg.algorithm.get(name) is not None
        }
        if self.cfg.actor.model.model_type != "loongforge":
            options.setdefault("clip_ratio_c", 3.0)
        return options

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
        with self.checkpoint_context():
            self.engine.save_checkpoint(
                Path(save_path),
                step=step,
                training_args=replace(
                    self.engine.training_args, save_training_state=True, use_lora=False
                ),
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
