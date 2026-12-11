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

"""SAC optimizer, target and checkpoint lifecycle for the LoongForge engine."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Literal

import torch
from loongforge.engines.torch.engine import (
    CheckpointValue,
    ModelArgument,
    ModelResult,
    OptimizerParamGroup,
)
from loongforge.models.embodied.rl_interface import RLRequest
from loongforge.training.torch_args import TrainingArgs
from omegaconf import DictConfig
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from rlinf.data.storage.replay.dataset import (
    PreloadReplayBufferDataset,
    ReplayBufferDataset,
)
from rlinf.hybrid_engines.loongforge.config import resolve_optimizer_overrides
from rlinf.hybrid_engines.loongforge.optimizer import build_parameter_groups
from rlinf.hybrid_engines.loongforge.training import build_role_policy
from rlinf.models.embodiment.loongforge.capabilities import validate_policy_capabilities
from rlinf.models.embodiment.modules.entropy_tunning import EntropyTemperature
from rlinf.scheduler.worker.worker import WorkerMeta

SACComponent = Literal["actor", "critic", "alpha"]


class LoongForgeSACLifecycle(metaclass=WorkerMeta):
    qf_optimizer: Optimizer
    qf_lr_scheduler: LRScheduler
    alpha_optimizer: Optimizer | None
    alpha_lr_scheduler: LRScheduler | None
    target_model: nn.Module
    target_model_initialized: bool
    entropy_temp: EntropyTemperature
    target_shadow: dict[str, torch.Tensor]
    component_clip_norms: dict[SACComponent, float]
    critic_training_args: TrainingArgs
    alpha_training_args: TrainingArgs | None
    buffer_dataset: ReplayBufferDataset | None

    def __init__(self, cfg: DictConfig) -> None:
        self.buffer_dataset = None
        super().__init__(cfg)

    @property
    def torch_dtype(self) -> torch.dtype:
        return self.engine.compute_dtype

    def setup_model_and_optimizer(self, initialize_target: bool = False) -> None:
        policy = self.model_provider_func()
        validate_policy_capabilities(policy, self.cfg)
        self.policy_model = policy
        self.param_names_need_sync = list(policy.state_dict())
        openpi_config = self.cfg.actor.model.get("openpi", {})
        self.use_dsrl = (
            bool(openpi_config.get("use_dsrl", False))
            or openpi_config.get("task") == "dsrl"
        )
        critic_patterns = (
            ("critic_image_encoder", "critic_state_encoder", "q_head")
            if self.use_dsrl
            else ("encoders", "encoder", "q_head", "state_proj")
        )
        actor_parameter_names: list[str] = []
        critic_parameter_names: list[str] = []
        for name, parameter in policy.named_parameters():
            if not parameter.requires_grad:
                continue
            if any(pattern in name for pattern in critic_patterns):
                critic_parameter_names.append(name)
            else:
                actor_parameter_names.append(name)
        if not actor_parameter_names or not critic_parameter_names:
            raise ValueError(
                "SAC requires distinct trainable actor and Q-function parameters."
            )
        critic_parameters = {
            policy.get_parameter(name) for name in critic_parameter_names
        }
        actor_groups = build_parameter_groups(
            policy, self.cfg, self.engine.training_args
        )
        actor_groups = [
            {
                **group,
                "params": [
                    parameter
                    for parameter in group["params"]
                    if parameter not in critic_parameters
                ],
                "name": "actor",
            }
            for group in actor_groups
            if any(parameter not in critic_parameters for parameter in group["params"])
        ]
        self.engine.setup(
            policy,
            param_groups=actor_groups,
            use_fp32_master_weights=self.cfg.actor.optim.get(
                "use_fp32_master_params", False
            ),
        )
        critic_overrides = resolve_optimizer_overrides(
            self.cfg.actor.critic_optim, self.engine.training_args
        )
        critic_training_args = replace(self.engine.training_args, **critic_overrides)
        self.critic_training_args = critic_training_args
        critic_groups: list[OptimizerParamGroup] = [
            {
                "params": [
                    policy.get_parameter(name) for name in critic_parameter_names
                ],
                "name": "critic",
                "lr": critic_training_args.lr_base,
            }
        ]
        self.qf_optimizer = self.engine.build_optimizer(
            self.model,
            training_args=critic_training_args,
            param_groups=critic_groups,
            use_fp32_master_weights=self.cfg.actor.critic_optim.get(
                "use_fp32_master_params", False
            ),
        )
        self.component_clip_norms = {
            "actor": self.engine.training_args.clip_grad,
            "critic": critic_training_args.clip_grad,
        }
        entropy_config = self.cfg.algorithm.entropy_tuning
        alpha_type = entropy_config.get("alpha_type", "softplus")
        self.entropy_temp = EntropyTemperature(
            initial_alpha=entropy_config.get("initial_alpha", 0.01),
            alpha_type=alpha_type,
            device=self.device,
            dtype=torch.float32
            if self.torch_dtype == torch.float16
            else self.torch_dtype,
            num_temperatures=len(self._rollout_geometry.layout.specs),
        )
        self.alpha_optimizer = None
        self.alpha_lr_scheduler = None
        self.alpha_training_args = None
        if alpha_type != "fixed_alpha":
            self.target_entropy = entropy_config.get(
                "target_entropy", -self.cfg.actor.model.action_dim
            )
            alpha_overrides = resolve_optimizer_overrides(
                entropy_config.optim, self.engine.training_args
            )
            alpha_training_args = replace(
                self.engine.training_args,
                optimizer="Adam",
                zero_optimizer=False,
                **alpha_overrides,
            )
            self.alpha_training_args = alpha_training_args
            self.alpha_optimizer = torch.optim.Adam(
                [{"params": list(self.entropy_temp.parameters()), "name": "alpha"}],
                lr=alpha_training_args.lr_base,
            )
            self.component_clip_norms["alpha"] = alpha_training_args.clip_grad
        self.build_lr_schedulers()
        self.target_shadow = {}
        self.target_model_initialized = False
        if initialize_target:
            target_policy = build_role_policy(
                self.cfg.actor.reference_model, self.engine.compute_dtype
            )
            target_policy.eval()
            target_policy.requires_grad_(False)
            self.target_model = self.engine.prepare_inference_model(target_policy)
            self.target_model_initialized = True

    def build_lr_schedulers(self) -> None:
        if self.engine.scheduler is None:
            raise RuntimeError(
                "SAC scheduler construction requires initialized optimizer components."
            )
        self.qf_lr_scheduler = self.engine.build_scheduler(
            self.qf_optimizer, training_args=self.critic_training_args
        )
        if self.alpha_optimizer is not None:
            assert self.alpha_training_args is not None
            self.alpha_lr_scheduler = self.engine.build_scheduler(
                self.alpha_optimizer, training_args=self.alpha_training_args
            )

    def compile_training_models(self) -> None:
        super().compile_training_models()
        self.target_model = self.engine.compile_model(self.target_model)

    def forward_model(
        self,
        arguments: dict[str, ModelArgument | RLRequest],
        *,
        model: nn.Module | None = None,
    ) -> ModelResult:
        if model is not None and model is not self.model:
            with self.engine.inference_context(model):
                return self.engine.forward(arguments, model=model)
        return self.engine.forward(arguments)

    def sac_optimizer_step(self, component: SACComponent) -> torch.Tensor:
        if component == "actor":
            optimizer = self.optimizer
            model = self.model
        elif component == "critic":
            optimizer = self.qf_optimizer
            model = self.model
        else:
            if self.alpha_optimizer is None:
                raise RuntimeError("The fixed-alpha policy has no alpha optimizer.")
            optimizer = self.alpha_optimizer
            model = self.entropy_temp
        norm, learning_rates = self.engine.step_optimizer(
            optimizer,
            model=model,
            clip_grad=self.component_clip_norms[component],
            count_attempt=component == "actor",
        )
        if component == "actor":
            self.step_scheduler()
        elif component == "critic":
            self.engine.scheduler_step(self.qf_lr_scheduler)
        else:
            assert self.alpha_lr_scheduler is not None
            self.engine.scheduler_step(self.alpha_lr_scheduler)
        return torch.tensor(norm, device=self.device)

    def _init_target_shadow(self) -> None:
        with self.engine.inference_context(self.target_model):
            self.target_shadow = {
                name: tensor.detach().float().clone()
                for name, tensor in self.engine.export_weights(
                    cpu_offload=False, full_state_dict=True, model=self.target_model
                ).items()
                if name in dict(self.policy_model.named_parameters())
            }

    def soft_update_target_model(self, tau: float | None = None) -> None:
        if not self.target_model_initialized:
            raise RuntimeError(
                "SAC target model must be initialized before its update."
            )
        update_rate = self.cfg.algorithm.tau if tau is None else tau
        if not 0 <= update_rate <= 1:
            raise ValueError("SAC target update rate must lie in [0, 1].")
        with self.engine.inference_context(self.target_model), torch.no_grad():
            current = self.engine.export_weights(
                cpu_offload=False, full_state_dict=True
            )
            target = self.engine.export_weights(
                cpu_offload=False, full_state_dict=True, model=self.target_model
            )
            for name, parameter in self.policy_model.named_parameters():
                rate = (
                    update_rate
                    if "q_head" in name or self.target_update_type == "all"
                    else 1.0
                )
                if self.target_shadow:
                    shadow = self.target_shadow[name].to(current[name].device)
                    shadow.lerp_(current[name].float(), rate)
                    self.target_shadow[name] = shadow
                    target[name] = shadow.to(target[name].dtype)
                else:
                    target[name] = target[name].lerp(current[name], rate)
            self.engine.load_weights(target, model=self.target_model)

    def offload_optimizer(self) -> None:
        super().offload_optimizer()
        self.engine.move_optimizer_state(self.qf_optimizer, device=torch.device("cpu"))
        if self.alpha_optimizer is not None:
            self.engine.move_optimizer_state(
                self.alpha_optimizer, device=torch.device("cpu")
            )
        self.entropy_temp.to("cpu")
        self.target_shadow = {
            name: tensor.to("cpu") for name, tensor in self.target_shadow.items()
        }

    def load_optimizer(self, device_id: int | torch.device) -> None:
        super().load_optimizer(device_id)
        self.engine.move_optimizer_state(self.qf_optimizer, device=self.device)
        if self.alpha_optimizer is not None:
            self.engine.move_optimizer_state(self.alpha_optimizer, device=self.device)
        self.entropy_temp.to(self.device)
        self.target_shadow = {
            name: tensor.to(self.device) for name, tensor in self.target_shadow.items()
        }

    def get_algorithm_checkpoint_state(self) -> dict[str, CheckpointValue]:
        state = super().get_algorithm_checkpoint_state()
        state["sac_update_step"] = self.update_step
        state["sac_critic_optimizer"] = self.engine.optimizer_checkpoint_state(
            self.qf_optimizer
        )
        state["sac_critic_scheduler"] = self.qf_lr_scheduler.state_dict()
        state["sac_alpha_weights"] = self.entropy_temp.state_dict()
        with self.engine.inference_context(self.target_model):
            state["sac_target_weights"] = {
                name: tensor.detach().cpu()
                for name, tensor in self.engine.export_weights(
                    cpu_offload=False, full_state_dict=True, model=self.target_model
                ).items()
            }
        state["sac_target_shadow"] = {
            name: tensor.cpu() for name, tensor in self.target_shadow.items()
        }
        if self.alpha_optimizer is not None:
            state["sac_alpha_optimizer"] = self.engine.optimizer_checkpoint_state(
                self.alpha_optimizer, model=self.entropy_temp
            )
            assert self.alpha_lr_scheduler is not None
            state["sac_alpha_scheduler"] = self.alpha_lr_scheduler.state_dict()
        return state

    def restore_algorithm_checkpoint_state(
        self, state: dict[str, CheckpointValue]
    ) -> None:
        super().restore_algorithm_checkpoint_state(state)
        update_step = state["sac_update_step"]
        if not isinstance(update_step, int):
            raise ValueError("Checkpoint SAC update_step must be an integer.")
        self.update_step = update_step
        critic_optimizer_state = state["sac_critic_optimizer"]
        if not isinstance(critic_optimizer_state, dict):
            raise ValueError("Checkpoint SAC critic optimizer state must be a mapping.")
        self.engine.load_optimizer_checkpoint_state(
            self.qf_optimizer, critic_optimizer_state
        )
        self.qf_lr_scheduler.load_state_dict(state["sac_critic_scheduler"])
        self.entropy_temp.load_state_dict(state["sac_alpha_weights"], strict=True)
        with self.engine.inference_context(self.target_model):
            self.engine.load_weights(
                state["sac_target_weights"], model=self.target_model
            )
        self.target_shadow = state["sac_target_shadow"]
        if self.alpha_optimizer is not None:
            alpha_optimizer_state = state["sac_alpha_optimizer"]
            if not isinstance(alpha_optimizer_state, dict):
                raise ValueError(
                    "Checkpoint SAC alpha optimizer state must be a mapping."
                )
            self.engine.load_optimizer_checkpoint_state(
                self.alpha_optimizer, alpha_optimizer_state, model=self.entropy_temp
            )
            assert self.alpha_lr_scheduler is not None
            self.alpha_lr_scheduler.load_state_dict(state["sac_alpha_scheduler"])

    def save_checkpoint(self, save_path: str, step: int = 0) -> None:
        super().save_checkpoint(save_path, step)
        self.replay_buffer.save_checkpoint(
            str(Path(save_path) / "sac_components/replay_buffer" / f"rank_{self._rank}")
        )
        if self.demo_buffer is not None:
            self.demo_buffer.save_checkpoint(
                str(
                    Path(save_path)
                    / "sac_components/demo_buffer"
                    / f"rank_{self._rank}"
                )
            )

    def load_checkpoint(self, load_path: str) -> None:
        super().load_checkpoint(load_path)
        self.replay_buffer.load_checkpoint(
            str(Path(load_path) / "sac_components/replay_buffer" / f"rank_{self._rank}")
        )
        if self.demo_buffer is not None:
            self.demo_buffer.load_checkpoint(
                str(
                    Path(load_path)
                    / "sac_components/demo_buffer"
                    / f"rank_{self._rank}"
                )
            )

    def close(self) -> None:
        if self.engine.closed:
            return
        try:
            if isinstance(self.buffer_dataset, PreloadReplayBufferDataset):
                self.buffer_dataset.close()
            if self.replay_buffer is not None:
                self.replay_buffer.close()
            if self.demo_buffer is not None:
                self.demo_buffer.close()
        finally:
            super().close()
