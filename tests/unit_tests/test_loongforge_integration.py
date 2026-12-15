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

"""Exercise registered policies and real LF training with simulated CPU placement."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Iterator
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
import torch
from loongforge.models.embodied.registry import register_model
from loongforge.models.embodied.rl_interface import (
    EnvironmentObservation,
    LeRobotSupervisedBatch,
    NFTRequest,
    NFTResult,
    ObservationBatch,
    PolicyMode,
    ReplayRequest,
    ReplayResult,
    RLCapabilities,
    RLModelConfig,
    RLPolicyMixin,
    SampleResult,
    SupervisedRequest,
    SupervisedResult,
)
from omegaconf import DictConfig, OmegaConf
from torch import nn

import rlinf.scheduler.cluster.cluster
import rlinf.workers.actor.embodied_fsdp_actor_worker as actor_methods
from rlinf.hybrid_engines.loongforge.config import build_training_args
from rlinf.hybrid_engines.loongforge.extension import (
    get_actor_worker,
    register,
    validate_cfg,
)
from rlinf.models import get_model as get_host_model
from rlinf.models.embodiment.loongforge.capabilities import validate_policy_capabilities
from rlinf.scheduler import Worker
from rlinf.scheduler.hardware import AcceleratorType
from rlinf.scheduler.manager import Tracer
from rlinf.workers.actor.loongforge_actor_worker import (
    LoongForgeEmbodiedActor,
    LoongForgeEmbodiedDaggerActor,
    LoongForgeEmbodiedNFTActor,
    LoongForgeEmbodiedSACActor,
)


@register_model("IntegrationGaussian")
class GaussianPolicy(RLPolicyMixin):
    def __init__(self, config: RLModelConfig) -> None:
        super().__init__()
        self.rl_model_config = replace(config, num_steps=2)
        self.action_head = nn.Linear(
            3, config.env_action_dim * config.output_action_chunks
        )
        self.value_head = nn.Linear(3, 1)
        self.log_standard_deviation = nn.Parameter(torch.zeros(config.env_action_dim))
        self.register_buffer("normalization", torch.ones(3))

    @classmethod
    def from_rl_config(cls, config: RLModelConfig) -> GaussianPolicy:
        return cls(config)

    @property
    def rl_capabilities(self) -> RLCapabilities:
        return RLCapabilities(
            sample=True,
            replay=True,
            values=True,
            entropy=True,
            supervised=True,
            nft=True,
        )

    def prepare_observation(
        self, observation: EnvironmentObservation, *, mode: PolicyMode
    ) -> ObservationBatch:
        return ObservationBatch(
            inputs={"state": observation.state}, mode=mode, compute_values=True
        )

    def decode_actions(
        self, actions: torch.Tensor, observation: EnvironmentObservation
    ) -> torch.Tensor:
        return actions

    def forward(
        self, request: ObservationBatch | ReplayRequest | SupervisedRequest | NFTRequest
    ) -> SampleResult | ReplayResult | SupervisedResult | NFTResult:
        state = request.inputs["state"] * self.normalization
        mean = self.action_head(state).reshape(
            state.shape[0],
            self.rl_model_config.output_action_chunks,
            self.rl_model_config.env_action_dim,
        )
        distribution = torch.distributions.Normal(
            mean, self.log_standard_deviation.exp()
        )
        values = self.value_head(state)
        if isinstance(request, ObservationBatch):
            actions = distribution.rsample() if request.mode == "train" else mean
            return SampleResult(
                actions=actions,
                record={"state": state, "sampled_actions": actions.detach()},
                logprobs=distribution.log_prob(actions),
                values=values,
            )
        if isinstance(request, ReplayRequest):
            return ReplayResult(
                logprobs=distribution.log_prob(request.inputs["sampled_actions"])
                if request.compute_logprobs
                else None,
                previous_logprobs=request.previous_logprobs,
                values=values if request.compute_values else None,
                entropy=distribution.entropy() if request.compute_entropy else None,
            )
        if isinstance(request, SupervisedRequest):
            return SupervisedResult(
                loss=(mean - request.inputs["action"]).square().mean(), metrics={}
            )
        return NFTResult(
            velocity=mean + request.x_t * request.timesteps.reshape(-1, 1, 1),
            x_t=request.x_t,
            timesteps=request.timesteps,
            values=None,
        )


@register_model("IntegrationLeRobotGaussian")
class LeRobotGaussianPolicy(GaussianPolicy):
    @property
    def rl_capabilities(self) -> RLCapabilities:
        return replace(super().rl_capabilities, lerobot_supervised=True)

    def prepare_lerobot_supervised(
        self, batch: LeRobotSupervisedBatch
    ) -> SupervisedRequest:
        return SupervisedRequest(
            inputs={"state": batch.observation.state, "action": batch.actions}
        )


class CPUCluster:
    @staticmethod
    def get_collective_timeout() -> timedelta:
        return timedelta(seconds=30)


class CPUPlacement:
    def __init__(self, cfg: DictConfig, cluster: CPUCluster) -> None:
        self.world_size = 1

    def get_world_size(self, component: str) -> int:
        return self.world_size


class CPUPlatform:
    @staticmethod
    def is_available() -> bool:
        return False

    @staticmethod
    def current_device() -> torch.device:
        return torch.device("cpu")

    @staticmethod
    def synchronize() -> None:
        return None

    @staticmethod
    def empty_cache() -> None:
        return None

    @staticmethod
    def ipc_collect() -> None:
        return None


def initialize_cpu_worker(worker: Worker) -> None:
    worker._rank = 0
    worker._world_size = 1
    worker._timer_metrics = {}
    worker._accelerator_type = AcceleratorType.NO_ACCEL
    worker._worker_address = None


def ignore_trace_event(name: str, cat: str = "default") -> None:
    return None


@pytest.fixture
def cpu_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Worker, "__init__", initialize_cpu_worker)
    monkeypatch.setattr(Worker, "torch_platform", CPUPlatform)
    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    monkeypatch.setattr(Tracer, "trace_begin", ignore_trace_event)
    monkeypatch.setattr(Tracer, "trace_end", ignore_trace_event)
    monkeypatch.setattr(rlinf.scheduler.cluster.cluster, "Cluster", CPUCluster)
    monkeypatch.setattr(actor_methods, "Cluster", CPUCluster)
    monkeypatch.setattr("rlinf.scheduler.cluster.Cluster", CPUCluster)
    monkeypatch.setattr(actor_methods, "HybridComponentPlacement", CPUPlacement)
    monkeypatch.setattr("rlinf.utils.placement.HybridComponentPlacement", CPUPlacement)
    monkeypatch.setattr("rlinf.hybrid_engines.loongforge.training.Cluster", CPUCluster)


@pytest.fixture
def root_config(tmp_path: Path) -> DictConfig:
    return OmegaConf.create(
        {
            "actor": {
                "training_backend": "loongforge",
                "group_name": "actor",
                "micro_batch_size": 2,
                "global_batch_size": 4,
                "seed": 42,
                "model": {
                    "model_type": "loongforge",
                    "loongforge_model_type": "IntegrationGaussian",
                    "model_path": str(tmp_path),
                    "precision": "fp32",
                    "action_dim": 2,
                    "num_action_chunks": 2,
                    "embodiment_tag": "test",
                    "is_lora": False,
                },
                "optim": {
                    "lr": 0.01,
                    "value_lr": 0.02,
                    "lr_scheduler": "constant",
                    "lr_warmup_steps": 0,
                },
                "loongforge_config": {
                    "distributed_strategy": "ddp",
                    "save_format": "pt",
                },
            },
            "runner": {"task_type": "embodied", "val_check_interval": -1},
            "algorithm": {
                "loss_type": "actor_critic",
                "adv_type": "gae",
                "entropy_bonus": 0.0,
                "logprob_type": "action_level",
                "reward_type": "chunk_level",
                "clip_ratio_low": 0.2,
                "clip_ratio_high": 0.2,
                "update_epoch": 1,
            },
            "env": {
                "group_name": "env",
                "train": {
                    "env_type": "test",
                    "max_episode_steps": 20,
                    "total_num_envs": 1,
                    "rollout_epoch": 1,
                    "max_steps_per_rollout_epoch": 4,
                },
            },
            "rollout": {
                "group_name": "rollout",
                "model": "${actor.model}",
                "pipeline_stage_num": 1,
                "expert_model": {"model_type": "loongforge"},
            },
            "weight_syncer": {
                "type": "bucket",
                "bucket": {"bucket_size": 1024, "bucket_device": "cpu"},
            },
        }
    )


@pytest.fixture
def actor(
    cpu_hardware: None, root_config: DictConfig
) -> Iterator[LoongForgeEmbodiedActor]:
    register()
    cfg = validate_cfg(root_config)
    worker = LoongForgeEmbodiedActor(cfg)
    worker.init_worker()
    try:
        yield worker
    finally:
        worker.close()


@pytest.mark.parametrize(
    ("loss_type", "is_async", "class_name"),
    [
        ("actor_critic", False, "LoongForgeEmbodiedActor"),
        ("embodied_dagger", False, "LoongForgeEmbodiedDaggerActor"),
        ("embodied_nft", False, "LoongForgeEmbodiedNFTActor"),
        ("embodied_sac", False, "LoongForgeEmbodiedSACActor"),
        ("rlt_ac", False, "LoongForgeEmbodiedRLTActor"),
        ("rlt_td3", False, "LoongForgeEmbodiedTD3Actor"),
        ("embodied_dagger", True, "LoongForgeAsyncDaggerActor"),
        ("embodied_sac", True, "LoongForgeAsyncSACActor"),
        ("rlt_ac", True, "LoongForgeAsyncRLTActor"),
        ("rlt_td3", True, "LoongForgeAsyncTD3Actor"),
        ("decoupled_actor_critic", True, "LoongForgeAsyncPPOActor"),
    ],
)
def test_static_worker_selection(
    root_config: DictConfig, loss_type: str, is_async: bool, class_name: str
) -> None:
    root_config.algorithm.loss_type = loss_type
    root_config.runner.is_async = is_async
    worker_class = get_actor_worker(root_config)
    assert worker_class.__name__ == class_name
    assert all(base.__name__ != "FSDPModelManager" for base in worker_class.__mro__)


def test_role_views_and_host_defaults(
    cpu_hardware: None, root_config: DictConfig
) -> None:
    root_config.algorithm.loss_type = "embodied_nft"
    original = OmegaConf.to_container(root_config, resolve=True)
    cfg = validate_cfg(root_config)
    assert OmegaConf.to_container(root_config, resolve=True) == original
    assert (
        cfg.actor.model.role,
        cfg.rollout.model.role,
        cfg.actor.reference_model.role,
        cfg.rollout.expert_model.role,
    ) == (
        "actor",
        "rollout",
        "reference",
        "expert",
    )
    assert cfg.actor.model.env_type == cfg.rollout.model.env_type == "test"
    training_args = build_training_args(cfg, 1)
    assert training_args.gradient_accumulation_steps == 2
    root_config.actor.loongforge_config.lr_base = 0.5
    with pytest.raises(ValueError, match="conflicts"):
        build_training_args(root_config, 1)


def test_recipe_name_selects_the_builder_and_preserves_native_fastwam(
    cpu_hardware: None, root_config: DictConfig
) -> None:
    from loongforge.integrations.rlinf import build_model

    from rlinf.models import get_model_builder

    assert get_model_builder("loongforge_pi05") is build_model
    assert get_model_builder("pi05") is not build_model
    assert get_model_builder("loongforge_fastwam") is build_model
    assert get_model_builder("fastwam") not in (None, build_model)

    model = root_config.actor.model
    del model.loongforge_model_type
    model.model_type = "loongforge_gr00t_n1_6"
    root_config.rollout.expert_model = None
    cfg = validate_cfg(root_config)
    assert cfg.rollout.model.model_type == "loongforge_gr00t_n1_6"
    assert "loongforge_model_type" not in cfg.actor.model
    root_config.rollout.model = {"action_dim": 3}
    with pytest.raises(ValueError, match="same action_dim"):
        validate_cfg(root_config)


def test_registered_builder_serves_training_and_rollout_roles(
    monkeypatch: pytest.MonkeyPatch, cpu_hardware: None, root_config: DictConfig
) -> None:
    """A process-local override must also build the actor and its reference."""
    from loongforge.integrations import rlinf as extension

    import rlinf.models as models
    from rlinf.hybrid_engines.loongforge.training import build_role_policy

    build_model = extension.build_model
    calls = []

    def builder(cfg: DictConfig, torch_dtype: torch.dtype) -> nn.Module:
        calls.append((cfg.role, torch_dtype))
        return build_model(cfg, torch_dtype)

    monkeypatch.setattr(models, "_MODEL_REGISTRY", models._MODEL_REGISTRY.copy())
    monkeypatch.setattr(extension, "build_model", builder)
    extension.register()
    root_config.algorithm.loss_type = "embodied_nft"
    root_config.actor.reference_model = {"precision": "bf16"}
    cfg = validate_cfg(root_config)
    actor = build_role_policy(cfg.actor.model)
    reference = build_role_policy(cfg.actor.reference_model)
    rollout = get_host_model(cfg.rollout.model)
    expert = get_host_model(cfg.rollout.expert_model)
    assert calls == [
        ("actor", torch.float32),
        ("reference", torch.float32),
        ("rollout", torch.float32),
        ("expert", torch.float32),
    ]
    assert actor.training
    for frozen in (reference, rollout, expert):
        assert not frozen.training
        frozen.load_state_dict(actor.state_dict(), strict=True)


def test_role_interpolations_and_expert_config(
    cpu_hardware: None, root_config: DictConfig
) -> None:
    root_config.actor.model.role = "actor"
    root_config.actor.reference_model = "${actor.model}"
    root_config.rollout.expert_model = {
        "model_type": "mlp_policy",
        "obs_dim": 5,
        "action_dim": 3,
        "num_action_chunks": 1,
        "precision": "fp32",
        "is_lora": False,
    }
    cfg = validate_cfg(root_config)
    assert cfg.rollout.model.role == "rollout"
    assert cfg.actor.reference_model.role == "reference"
    assert cfg.rollout.expert_model.role == "expert"
    assert cfg.rollout.expert_model.action_dim == 3
    assert "loongforge_model_type" not in cfg.rollout.expert_model
    assert "model_path" not in cfg.rollout.expert_model
    root_config.rollout.expert_model.role = "actor"
    with pytest.raises(ValueError, match="rollout.expert_model.role"):
        validate_cfg(root_config)


@pytest.mark.parametrize(
    "model_field",
    [
        "model_type",
        "loongforge_model_type",
        "action_dim",
        "num_action_chunks",
        "is_lora",
    ],
)
def test_learner_model_configuration_matches_weight_receiver(
    cpu_hardware: None, root_config: DictConfig, model_field: str
) -> None:
    rollout_model = OmegaConf.create(
        OmegaConf.to_container(root_config.actor.model, resolve=True)
    )
    mismatched_values = {
        "model_type": "mlp_policy",
        "loongforge_model_type": "OtherRegisteredPolicy",
        "action_dim": 3,
        "num_action_chunks": 3,
        "is_lora": True,
    }
    rollout_model[model_field] = mismatched_values[model_field]
    root_config.rollout.model = rollout_model
    with pytest.raises(ValueError, match=f"same {model_field}"):
        validate_cfg(root_config)


@pytest.mark.parametrize(
    ("configuration_path", "configuration_value", "message"),
    [
        ("algorithm.loss_type", "opd", "OpenVLA action-token teacher"),
        ("algorithm.adv_type", "opd", "OpenVLA action-token teacher"),
        ("actor.enable_sft_co_train", True, "OpenPI dataset loader"),
    ],
)
def test_algorithm_requires_its_teacher_or_dataset_contract(
    cpu_hardware: None,
    root_config: DictConfig,
    configuration_path: str,
    configuration_value: str | bool,
    message: str,
) -> None:
    OmegaConf.update(
        root_config, configuration_path, configuration_value, force_add=True
    )
    with pytest.raises(ValueError, match=message):
        validate_cfg(root_config)


@pytest.mark.parametrize("model_type", ["openvla", "openvla_oft", "openpi"])
def test_native_teacher_and_dataset_configuration_remains_available(
    cpu_hardware: None, root_config: DictConfig, model_type: str
) -> None:
    root_config.actor.model.model_type = model_type
    root_config.rollout.expert_model = {"model_type": model_type}
    if model_type == "openpi":
        root_config.actor.enable_sft_co_train = True
    else:
        root_config.algorithm.loss_type = "opd"
        root_config.algorithm.adv_type = "opd"
    assert validate_cfg(root_config).actor.model.model_type == model_type


@pytest.mark.parametrize(
    "rollout_overrides",
    [
        {"lora_rank": 4},
        {"lora_alpha": 8},
        {"lora_target_modules": ["value_head"]},
    ],
)
def test_learner_lora_configuration_preserves_parameter_and_density_schema(
    cpu_hardware: None,
    root_config: DictConfig,
    rollout_overrides: dict[str, int | list[str]],
) -> None:
    root_config.actor.model.is_lora = True
    root_config.actor.model.lora_rank = 2
    root_config.actor.model.lora_alpha = 2
    root_config.actor.model.lora_target_modules = "all-linear"
    root_config.rollout.model = {"model_type": "loongforge", **rollout_overrides}
    with pytest.raises(ValueError, match="same effective LoRA configuration"):
        validate_cfg(root_config)


def test_saved_adapter_configuration_owns_effective_learner_lora_schema(
    cpu_hardware: None, root_config: DictConfig, tmp_path: Path
) -> None:
    from peft import LoraConfig

    actor_adapter = tmp_path / "actor_adapter"
    different_adapter = tmp_path / "different_adapter"
    LoraConfig(r=2, lora_alpha=2, target_modules="all-linear").save_pretrained(
        actor_adapter
    )
    LoraConfig(r=4, lora_alpha=4, target_modules="all-linear").save_pretrained(
        different_adapter
    )
    root_config.actor.model.is_lora = True
    root_config.actor.model.lora_path = str(actor_adapter)
    root_config.actor.model.lora_rank = 3
    root_config.rollout.model = {
        "model_type": "loongforge",
        "lora_path": str(actor_adapter),
        "lora_rank": 7,
    }
    configuration = validate_cfg(root_config)
    assert configuration.rollout.model.lora_rank == 7
    root_config.rollout.model.lora_path = str(different_adapter)
    with pytest.raises(ValueError, match="same effective LoRA configuration"):
        validate_cfg(root_config)


@pytest.mark.parametrize("saved_role", ["actor", "rollout"])
@pytest.mark.parametrize(
    "saved_overrides",
    [
        {},
        {"lora_rank": 4},
        {"lora_alpha": 8},
        {"lora_target_modules": ["value_head"]},
    ],
)
def test_materialized_saved_adapter_preserves_learner_schema(
    cpu_hardware: None,
    root_config: DictConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    saved_role: str,
    saved_overrides: dict[str, int | list[str]],
) -> None:
    """Equivalent saved targets synchronize; incompatible adapters cannot construct."""
    from peft.utils.save_and_load import get_peft_model_state_dict

    register()
    root_config.actor.model.is_lora = True
    root_config.actor.model.lora_rank = 2
    root_config.actor.model.lora_alpha = 2
    root_config.actor.model.lora_target_modules = "all-linear"
    root_config.rollout.expert_model = None
    initial_configuration = validate_cfg(root_config)
    adapter_source = get_host_model(
        OmegaConf.merge(initial_configuration.actor.model, saved_overrides)
    )
    with torch.no_grad():
        for name, parameter in adapter_source.named_parameters():
            if "lora_B" in name:
                parameter.fill_(0.2)
    adapter_directory = tmp_path / "saved_adapter"
    adapter_source.policy.peft_config["default"].save_pretrained(adapter_directory)
    torch.save(
        get_peft_model_state_dict(adapter_source.policy),
        adapter_directory / "adapter_model.bin",
    )
    if saved_role == "actor":
        root_config.actor.model.lora_path = str(adapter_directory)
        root_config.rollout.model = {"model_type": "loongforge", "lora_path": None}
    else:
        root_config.rollout.model = {
            "model_type": "loongforge",
            "lora_path": str(adapter_directory),
        }

    def reject_startup_model_loading(configuration: RLModelConfig) -> RLPolicyMixin:
        pytest.fail("Root validation must not construct a model or load its weights.")

    if saved_overrides:
        with pytest.raises(ValueError, match="same effective LoRA configuration"):
            with monkeypatch.context() as startup_patch:
                startup_patch.setattr(
                    "rlinf.models.embodiment.loongforge.policy.build_rl_model",
                    reject_startup_model_loading,
                )
                configuration = validate_cfg(root_config)
            get_host_model(configuration[saved_role].model)
        return
    with monkeypatch.context() as startup_patch:
        startup_patch.setattr(
            "rlinf.models.embodiment.loongforge.policy.build_rl_model",
            reject_startup_model_loading,
        )
        configuration = validate_cfg(root_config)
    actor_policy = get_host_model(configuration.actor.model)
    rollout_policy = get_host_model(configuration.rollout.model)
    assert set(actor_policy.state_dict()) == set(rollout_policy.state_dict())
    rollout_policy.load_state_dict(actor_policy.state_dict(), strict=True)
    for name, tensor in rollout_policy.state_dict().items():
        torch.testing.assert_close(
            tensor, actor_policy.state_dict()[name], rtol=0, atol=0
        )
    observation = EnvironmentObservation(
        state=torch.ones(2, 3), instructions=["move", "move"], images=[[], []]
    )
    _, record = rollout_policy.predict_action_batch(observation)
    logprobs = actor_policy.default_forward(forward_inputs=record["forward_inputs"])[
        "logprobs"
    ]
    torch.testing.assert_close(logprobs, record["prev_logprobs"], rtol=0, atol=0)


def test_runtime_defaults_and_host_warmup(root_config: DictConfig) -> None:
    root_config.actor.pop("loongforge_config")
    root_config.actor.optim.lr_warmup_steps = -1
    root_config.actor.optim.lr_warmup_steps_ratio = 0.2
    root_config.actor.optim.total_training_steps = 10
    constant = build_training_args(root_config, 1)
    assert constant.lr_decay_style == "constant_with_warmup"
    assert constant.lr_warmup_iters == 2
    root_config.actor.optim.lr_scheduler = "cosine"
    root_config.actor.optim.min_lr_rate = 0.1
    cosine = build_training_args(root_config, 1)
    assert cosine.lr_decay_style == "cosine_with_min_lr"
    assert cosine.min_lr == pytest.approx(0.001)


def test_pipeline_and_model_capability_validation(
    cpu_hardware: None, root_config: DictConfig
) -> None:
    root_config.runner.use_training_pipeline = True
    assert get_actor_worker(root_config).__name__ == "LoongForgeEmbodiedPipelineActor"
    root_config.algorithm.loss_type = "embodied_sac"
    with pytest.raises(ValueError, match="use_training_pipeline"):
        get_actor_worker(root_config)
    root_config.runner.use_training_pipeline = False
    with pytest.raises(ValueError, match="Q-function"):
        validate_cfg(root_config)


@pytest.mark.parametrize(
    "overrides",
    [{"fp8": "true"}, {"unknown_fp8_field": False}, {"ddp_bucket_cap_mb": 1.5}],
)
def test_invalid_runtime_config(
    root_config: DictConfig, overrides: dict[str, str | bool | float]
) -> None:
    root_config.actor.loongforge_config = overrides
    with pytest.raises(ValueError):
        build_training_args(root_config, 1)


@pytest.mark.parametrize(
    ("loss_type", "warmup_steps", "message"),
    [
        ("actor_critic", 2, "DMuon critic warmup"),
        ("embodied_sac", 0, "DMuon component optimizers"),
        ("rlt_ac", 0, "DMuon component optimizers"),
        ("rlt_td3", 0, "DMuon component optimizers"),
    ],
)
def test_dmuon_requires_subset_gradient_protocol(
    cpu_hardware: None,
    root_config: DictConfig,
    loss_type: str,
    warmup_steps: int,
    message: str,
) -> None:
    root_config.algorithm.loss_type = loss_type
    root_config.actor.optim.critic_warmup_steps = warmup_steps
    root_config.actor.loongforge_config.optimizer = "dmuon"
    with pytest.raises(ValueError, match=message):
        validate_cfg(root_config)
    root_config.algorithm.loss_type = "actor_critic"
    root_config.actor.optim.critic_warmup_steps = 0
    assert build_training_args(validate_cfg(root_config), 1).optimizer == "dmuon"


@pytest.mark.parametrize("failure", [SystemExit(17), ValueError("hardware failure")])
def test_inherited_worker_failure_and_trace_contract(
    actor: LoongForgeEmbodiedActor,
    monkeypatch: pytest.MonkeyPatch,
    failure: SystemExit | ValueError,
) -> None:
    trace_events: list[tuple[str, str]] = []

    def begin_trace(name: str, cat: str = "default") -> None:
        trace_events.append(("begin", name))

    def end_trace(name: str, cat: str = "default") -> None:
        trace_events.append(("end", name))

    def fail_hardware_cleanup() -> None:
        raise failure

    monkeypatch.setattr(Tracer, "trace_begin", begin_trace)
    monkeypatch.setattr(Tracer, "trace_end", end_trace)
    monkeypatch.setattr(CPUPlatform, "empty_cache", fail_hardware_cleanup)
    expected_exception = RuntimeError if isinstance(failure, SystemExit) else ValueError
    expected_message = (
        "SystemExit caught" if isinstance(failure, SystemExit) else "hardware failure"
    )
    with pytest.raises(expected_exception, match=expected_message):
        actor.finish_global_batch({})
    with pytest.raises(expected_exception, match=expected_message):
        asyncio.run(actor.recv_rollout_trajectories(None))
    assert trace_events == [("begin", "actor/recv_traj"), ("end", "actor/recv_traj")]
    assert "actor/recv_traj" in actor.pop_execution_times()
    assert inspect.iscoroutinefunction(type(actor).recv_rollout_trajectories)
    assert (
        inspect.unwrap(type(actor).recv_rollout_trajectories).__name__
        == "recv_rollout_trajectories"
    )


def test_inherited_runtime_catches_system_exit(
    actor: LoongForgeEmbodiedActor, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_collective_timeout() -> timedelta:
        raise SystemExit(19)

    monkeypatch.setattr(CPUCluster, "get_collective_timeout", fail_collective_timeout)
    with pytest.raises(
        RuntimeError,
        match="LoongForgeActorRuntime's function initialize_training_engine",
    ):
        actor.initialize_training_engine(actor.cfg, 1, 0)


def test_lerobot_capability_and_owner_preprocessing(
    cpu_hardware: None, root_config: DictConfig
) -> None:
    root_config.algorithm.loss_type = "embodied_dagger"
    root_config.algorithm.adv_type = "none"
    root_config.algorithm.dagger = {"online_lerobot": {"enabled": True}}
    root_config.rollout.expert_model = None
    register()
    cfg = validate_cfg(root_config)
    policy = get_host_model(cfg.actor.model)
    with pytest.raises(ValueError, match="LeRobot supervised capability"):
        validate_policy_capabilities(policy, cfg)
    root_config.actor.model.loongforge_model_type = "IntegrationLeRobotGaussian"
    worker = LoongForgeEmbodiedDaggerActor(validate_cfg(root_config))
    worker.setup_model_and_optimizer()
    try:
        batch = {
            "state": torch.ones(2, 3),
            "actions": torch.zeros(2, 2, 2),
            "task": ["move", "stop"],
            "image": torch.zeros(2, 8, 8, 3),
        }
        prepared = worker.get_policy_model().prepare_lerobot_sft_batch(batch)
        assert isinstance(prepared, SupervisedRequest)
        with worker.before_micro_batch(worker.model, True):
            loss = worker.forward_model({"forward_type": "sft", "data": prepared})
            assert isinstance(loss, torch.Tensor)
            worker.backward(loss)
        initial = {
            name: tensor.clone()
            for name, tensor in worker.get_model_state_dict(False, True).items()
        }
        worker.dagger_optimizer_step()
        assert any(
            not torch.equal(tensor, initial[name])
            for name, tensor in worker.get_model_state_dict(False, True).items()
        )
    finally:
        worker.close()


def test_gaussian_registration_replay_and_checkpoint(
    actor: LoongForgeEmbodiedActor, tmp_path: Path
) -> None:
    register()
    cfg = actor.cfg
    rollout = get_host_model(cfg.rollout.model)
    assert set(rollout.state_dict()) == set(actor.param_names_need_sync)
    assert all(name.startswith("policy.") for name in actor.param_names_need_sync)
    observations = EnvironmentObservation(
        images=[[torch.zeros(8, 8, 3)] for _ in range(4)],
        instructions=["move"] * 4,
        state=torch.arange(12, dtype=torch.float32).reshape(4, 3) / 12,
    )
    actions, record = actor.get_policy_model().predict_action_batch(
        observations, mode="train"
    )
    replay = actor.forward_model(
        {
            "forward_inputs": record["forward_inputs"],
            "prev_logprobs": record["prev_logprobs"],
            "compute_logprobs": True,
            "compute_values": True,
            "compute_entropy": True,
            "use_cache": False,
        }
    )
    assert isinstance(replay, dict)
    torch.testing.assert_close(replay["logprobs"], record["prev_logprobs"])
    assert actions.shape == (4, 2, 2)
    before = {
        name: tensor.clone()
        for name, tensor in actor.get_model_state_dict(False, True).items()
    }
    scheduler_step = actor.lr_scheduler.last_epoch
    with actor.before_micro_batch(actor.model, True):
        training_output = actor.forward_model(
            {
                "forward_inputs": record["forward_inputs"],
                "prev_logprobs": record["prev_logprobs"],
                "compute_values": True,
            }
        )
        actor.backward(
            -training_output["logprobs"].mean()
            + training_output["values"].square().mean()
        )
    actor.optimizer_step()
    assert actor.optimizer_steps == 1
    assert actor.lr_scheduler.last_epoch == scheduler_step
    actor.step_scheduler()
    assert actor.lr_scheduler.last_epoch == scheduler_step + 1
    actor.optimizer.zero_grad()
    actor.set_global_step(7)
    directory = tmp_path / "runner_target"
    actor.save_checkpoint(str(directory), step=13)
    expected = {
        name: tensor.clone()
        for name, tensor in actor.get_model_state_dict(False, True).items()
    }
    assert any(
        not torch.equal(before[name], tensor) for name, tensor in expected.items()
    )
    actor.engine.load_weights(before)
    actor.set_global_step(99)
    actor.load_checkpoint(str(directory))
    assert actor.version == 7
    assert actor.get_policy_model().global_step == 7
    assert actor.optimizer_steps == 1
    for name, tensor in actor.get_model_state_dict(False, True).items():
        torch.testing.assert_close(tensor, expected[name])
    assert not (directory / "iter_000013").exists()


def test_native_dagger_updates_through_engine(
    cpu_hardware: None, root_config: DictConfig
) -> None:
    cfg = root_config
    cfg.algorithm.loss_type = "embodied_dagger"
    cfg.algorithm.adv_type = "none"
    cfg.actor.model = {
        "model_type": "mlp_policy",
        "obs_dim": 3,
        "action_dim": 2,
        "num_action_chunks": 1,
        "add_value_head": False,
        "add_q_head": False,
        "precision": "fp32",
        "is_lora": False,
    }
    cfg.rollout.expert_model = None
    register()
    worker = LoongForgeEmbodiedDaggerActor(validate_cfg(cfg))
    worker.setup_model_and_optimizer()
    try:
        before = worker.get_model_state_dict(False, True)
        before = {name: tensor.clone() for name, tensor in before.items()}
        scheduler_epoch = worker.lr_scheduler.last_epoch
        batch = {"states": torch.randn(2, 3), "action": torch.ones(2, 2)}
        with worker.before_micro_batch(worker.model, True):
            loss = worker.forward_actor(batch)
            worker.backward(loss)
        worker.dagger_optimizer_step()
        assert worker.lr_scheduler.last_epoch == scheduler_epoch + 1
        assert worker.optimizer_steps == 1
        assert any(
            not torch.equal(before[name], tensor)
            for name, tensor in worker.get_model_state_dict(False, True).items()
        )
    finally:
        worker.close()


def test_owned_lora_uses_matching_actor_and_rollout_trees(
    cpu_hardware: None, root_config: DictConfig
) -> None:
    root_config.actor.model.is_lora = True
    root_config.actor.model.lora_rank = 2
    root_config.actor.model.lora_target_modules = "all-linear"
    root_config.rollout.expert_model = None
    worker = LoongForgeEmbodiedActor(validate_cfg(root_config))
    worker.init_worker()
    try:
        rollout = get_host_model(worker.cfg.rollout.model)
        assert set(rollout.state_dict()) == set(worker.param_names_need_sync)
        trainable_names = [
            name
            for name, parameter in worker.get_policy_model().named_parameters()
            if parameter.requires_grad
        ]
        assert trainable_names and all("lora_" in name for name in trainable_names)
        initial = {
            name: tensor.clone()
            for name, tensor in worker.get_model_state_dict(False, True).items()
        }
        with worker.before_micro_batch(worker.model, True):
            output = worker.forward_model(
                {
                    "forward_inputs": {
                        "state": torch.ones(2, 3),
                        "sampled_actions": torch.zeros(2, 2, 2),
                    },
                    "compute_values": True,
                }
            )
            worker.backward(
                -output["logprobs"].mean() + output["values"].square().mean()
            )
        worker.optimizer_step()
        current = worker.get_model_state_dict(False, True)
        assert any(
            not torch.equal(current[name], initial[name]) for name in trainable_names
        )
        rollout.load_state_dict(current, strict=True)
        for name, tensor in rollout.state_dict().items():
            torch.testing.assert_close(tensor, current[name])
    finally:
        worker.close()


@pytest.mark.parametrize("tau", [1.0, 0.5])
def test_nft_reference_ema_and_resume(
    cpu_hardware: None, root_config: DictConfig, tmp_path: Path, tau: float
) -> None:
    root_config.algorithm.loss_type = "embodied_nft"
    root_config.algorithm.nft_tau = tau
    register()
    worker = LoongForgeEmbodiedNFTActor(validate_cfg(root_config))
    worker.init_worker()
    try:
        inputs = {"state": torch.linspace(0, 1, 12).reshape(4, 3)}
        xcur = torch.ones(4, 2, 2)
        timesteps = torch.full((4,), 0.5)
        initial = worker._recompute_v_old(inputs, xcur, timesteps)
        weights = worker.get_model_state_dict(False, True)
        updated = {
            name: tensor + 0.1
            if tensor.is_floating_point() and "normalization" not in name
            else tensor
            for name, tensor in weights.items()
        }
        worker.engine.load_weights(updated)
        current = worker.forward_model(
            {
                "forward_type": "nft",
                "forward_inputs": inputs,
                "nft_inputs": {"x_t": xcur, "timesteps": timesteps},
            }
        )["v_theta"].detach()
        reference = worker._recompute_v_old(inputs, xcur, timesteps)
        torch.testing.assert_close(reference, current if tau == 1.0 else initial)
        worker.soft_update_rollout_model()
        reference = worker._recompute_v_old(inputs, xcur, timesteps)
        torch.testing.assert_close(
            reference, current if tau == 1.0 else (initial + current) / 2
        )
        assert not worker.is_weight_offloaded
        worker.set_global_step(5)
        directory = tmp_path / "nft_checkpoint"
        worker.save_checkpoint(str(directory), step=5)
        worker.engine.load_weights(weights)
        worker.load_checkpoint(str(directory))
        assert worker.version == 5
        torch.testing.assert_close(
            worker._recompute_v_old(inputs, xcur, timesteps), reference
        )
    finally:
        worker.close()


@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_overflow_counts_optimizer_attempt(
    cpu_hardware: None, root_config: DictConfig, precision: str
) -> None:
    root_config.actor.model.precision = precision
    root_config.actor.optim.critic_warmup_steps = 1
    register()
    worker = LoongForgeEmbodiedActor(validate_cfg(root_config))
    worker.init_worker()
    try:
        before = {
            name: tensor.clone()
            for name, tensor in worker.get_model_state_dict(False, True).items()
        }
        scheduler_epoch = worker.lr_scheduler.last_epoch
        with worker.before_micro_batch(worker.model, True):
            value_parameter = next(
                parameter
                for name, parameter in worker.get_policy_model().named_parameters()
                if "value_head" in name
            )
            worker.backward(value_parameter.sum() * float("inf"))
        worker.optimizer_step()
        assert worker.optimizer_steps == 1
        assert worker.critic_warmup_steps == 0
        assert worker.engine.successful_steps == 0
        assert worker.lr_scheduler.last_epoch == scheduler_epoch
        for name, tensor in worker.get_model_state_dict(False, True).items():
            torch.testing.assert_close(tensor, before[name])
    finally:
        worker.close()


@pytest.mark.parametrize(
    ("loss_type", "model_type"),
    [("rlt_ac", "rlt_mlp_policy"), ("rlt_td3", "rlt_td3_mlp_policy")],
)
def test_native_rlt_updates_and_budget_checkpoint(
    cpu_hardware: None,
    root_config: DictConfig,
    tmp_path: Path,
    loss_type: str,
    model_type: str,
) -> None:
    root_config.algorithm.loss_type = loss_type
    root_config.algorithm.adv_type = "none"
    root_config.algorithm.gamma = 0.99
    root_config.algorithm.tau = 0.1
    root_config.algorithm.entropy_tuning = {
        "alpha_type": "fixed_alpha",
        "initial_alpha": 0.0,
    }
    root_config.algorithm.replay_buffer = {
        "enable_cache": False,
        "cache_size": 0,
        "sample_window_size": 8,
        "min_buffer_size": 1,
    }
    root_config.actor.model = {
        "model_type": model_type,
        "z_dim": 2,
        "proprio_dim": 3,
        "action_dim": 2,
        "num_action_chunks": 2,
        "precision": "fp32",
        "add_q_head": True,
        "is_lora": False,
    }
    root_config.actor.critic_optim = {
        "lr": 0.03,
        "lr_scheduler": "constant",
        "clip_grad": 1.0,
    }
    root_config.runner.logger = {"log_path": str(tmp_path)}
    root_config.rollout.expert_model = None
    register()
    cfg = validate_cfg(root_config)
    worker = get_actor_worker(cfg)(cfg)
    try:
        worker.init_worker()
        initial = {
            name: tensor.clone()
            for name, tensor in worker.get_model_state_dict(False, True).items()
        }
        observations = {
            "z_rl": torch.ones(2, 2),
            "proprio": torch.zeros(2, 3),
            "ref_chunk": torch.ones(2, 2, 2),
        }
        batch = {
            "curr_obs": observations,
            "next_obs": observations,
            "actions": torch.zeros(2, 2, 2),
            "rewards": torch.ones(2, 2),
            "terminations": torch.zeros(2, 2, dtype=torch.bool),
            "dones": torch.zeros(2, 2, dtype=torch.bool),
        }
        with worker.before_micro_batch(worker.model, True):
            actor_loss, entropy, metrics = worker.forward_actor(batch)
            worker.backward(actor_loss)
        worker.sac_optimizer_step("actor")
        worker.qf_optimizer.zero_grad()
        with worker.before_micro_batch(worker.model, True):
            critic_loss, critic_metrics = worker.forward_critic(batch)
            worker.backward(critic_loss)
        worker.sac_optimizer_step("critic")
        assert worker.optimizer_steps == 1
        assert any(
            not torch.equal(tensor, initial[name])
            for name, tensor in worker.get_model_state_dict(False, True).items()
        )
        worker.transitions_since_train = 3
        worker.total_transitions_added = 7
        worker.pending_update_budget = 2
        worker.set_global_step(6)
        directory = tmp_path / "rlt_checkpoint"
        worker.save_checkpoint(str(directory), step=6)
        worker.transitions_since_train = 0
        worker.total_transitions_added = 0
        worker.pending_update_budget = 0
        worker.load_checkpoint(str(directory))
        assert worker.version == 6
        assert worker.transitions_since_train == 3
        assert worker.total_transitions_added == 7
        assert worker.pending_update_budget == 2
    finally:
        worker.close()


def test_critic_warmup_uses_optimizer_attempts(
    cpu_hardware: None, root_config: DictConfig
) -> None:
    root_config.actor.optim.critic_warmup_steps = 2
    worker = LoongForgeEmbodiedActor(validate_cfg(root_config))
    worker.init_worker()
    try:
        initial = {
            name: tensor.clone()
            for name, tensor in worker.get_model_state_dict(False, True).items()
        }
        state = torch.ones(2, 3)
        for attempt in range(1, 4):
            worker.optimizer.zero_grad()
            with worker.before_micro_batch(worker.model, True):
                replay_output = worker.forward_model(
                    {
                        "forward_inputs": {
                            "state": state,
                            "sampled_actions": torch.zeros(2, 2, 2),
                        },
                        "compute_values": True,
                    }
                )
                worker.backward(
                    -replay_output["logprobs"].mean()
                    + replay_output["values"].square().mean()
                )
            worker.optimizer_step()
            assert worker.optimizer_steps == attempt
            current = worker.get_model_state_dict(False, True)
            if attempt <= 2:
                for name in ("policy.action_head.weight", "policy.action_head.bias"):
                    torch.testing.assert_close(current[name], initial[name])
            else:
                assert not torch.equal(
                    current["policy.action_head.weight"],
                    initial["policy.action_head.weight"],
                )
        assert worker.critic_warmup_steps == 0
        assert not torch.equal(
            current["policy.value_head.weight"], initial["policy.value_head.weight"]
        )
    finally:
        worker.close()


def test_nft_reference_failure_restores_training_model(
    cpu_hardware: None, root_config: DictConfig
) -> None:
    root_config.algorithm.loss_type = "embodied_nft"
    root_config.algorithm.nft_tau = 0.5
    worker = LoongForgeEmbodiedNFTActor(validate_cfg(root_config))
    worker.init_worker()
    try:
        worker.cfg.actor.reference_model.loongforge_model_type = "MissingNFTReference"
        with pytest.raises(KeyError, match="Unknown embodied RL model"):
            worker._recompute_v_old(
                {"state": torch.zeros(2, 3)},
                torch.zeros(2, 2, 2),
                torch.full((2,), 0.5),
            )
        assert not worker.is_weight_offloaded
        output = worker.forward_model(
            {
                "forward_type": "nft",
                "forward_inputs": {"state": torch.zeros(2, 3)},
                "nft_inputs": {
                    "x_t": torch.zeros(2, 2, 2),
                    "timesteps": torch.full((2,), 0.5),
                },
            }
        )
        assert output["v_theta"].shape == (2, 2, 2)
    finally:
        worker.close()


@pytest.mark.parametrize("alpha_type", ["fixed_alpha", "softplus"])
@pytest.mark.parametrize("use_fp32_masters", [False, True])
def test_native_sac_parameter_groups_and_checkpoint(
    cpu_hardware: None,
    root_config: DictConfig,
    tmp_path: Path,
    alpha_type: str,
    use_fp32_masters: bool,
) -> None:
    root_config.algorithm.loss_type = "embodied_sac"
    root_config.algorithm.adv_type = "none"
    root_config.algorithm.tau = 0.1
    root_config.algorithm.entropy_tuning = {
        "alpha_type": alpha_type,
        "initial_alpha": 0.01,
        "optim": {
            "lr": 0.005,
            "lr_scheduler": "constant",
            "lr_warmup_steps": 0,
            "clip_grad": 1.0,
        },
    }
    root_config.algorithm.gamma = 0.99
    root_config.algorithm.replay_buffer = {
        "enable_cache": False,
        "cache_size": 0,
        "sample_window_size": 8,
        "min_buffer_size": 1,
    }
    root_config.actor.model = {
        "model_type": "mlp_policy",
        "obs_dim": 3,
        "action_dim": 2,
        "num_action_chunks": 1,
        "add_value_head": False,
        "add_q_head": True,
        "precision": "bf16" if use_fp32_masters else "fp32",
        "is_lora": False,
    }
    root_config.actor.optim.use_fp32_master_params = use_fp32_masters
    root_config.actor.critic_optim = {
        "lr": 0.03,
        "lr_scheduler": "constant",
        "clip_grad": 1.0,
        "use_fp32_master_params": use_fp32_masters,
    }
    root_config.runner.logger = {"log_path": str(tmp_path)}
    root_config.rollout.expert_model = None
    register()
    worker = LoongForgeEmbodiedSACActor(validate_cfg(root_config))
    try:
        worker.init_worker()
        actor_parameters = {
            id(parameter)
            for group in worker.optimizer.param_groups
            for parameter in group["params"]
        }
        critic_parameters = {
            id(parameter)
            for group in worker.qf_optimizer.param_groups
            for parameter in group["params"]
        }
        assert (
            actor_parameters
            and critic_parameters
            and actor_parameters.isdisjoint(critic_parameters)
        )
        assert worker.optimizer.param_groups[0]["lr"] == 0.01
        assert worker.qf_optimizer.param_groups[0]["lr"] == 0.03
        with worker.before_micro_batch(worker.model, True):
            loss, entropy, metrics = worker.forward_actor(
                {"curr_obs": {"states": torch.randn(2, 3)}}
            )
            worker.backward(loss)
        scheduler_epoch = worker.lr_scheduler.last_epoch
        worker.sac_optimizer_step("actor")
        assert worker.optimizer_steps == 1
        assert worker.lr_scheduler.last_epoch == scheduler_epoch + 1
        worker.qf_optimizer.zero_grad()
        with worker.before_micro_batch(worker.model, True):
            critic_loss, critic_metrics = worker.forward_critic(
                {
                    "curr_obs": {"states": torch.randn(2, 3)},
                    "next_obs": {"states": torch.randn(2, 3)},
                    "actions": torch.zeros(2, 2),
                    "rewards": torch.ones(2, 1),
                    "terminations": torch.zeros(2, 1, dtype=torch.bool),
                }
            )
            worker.backward(critic_loss)
        critic_scheduler_epoch = worker.qf_lr_scheduler.last_epoch
        worker.sac_optimizer_step("critic")
        assert worker.qf_lr_scheduler.last_epoch == critic_scheduler_epoch + 1
        assert worker.optimizer_steps == 1
        if worker.alpha_optimizer is not None:
            worker.alpha_optimizer.zero_grad()
            alpha_loss = worker.forward_alpha(
                {"curr_obs": {"states": torch.randn(2, 3)}}
            )
            worker.backward(alpha_loss)
            alpha_scheduler_epoch = worker.alpha_lr_scheduler.last_epoch
            worker.sac_optimizer_step("alpha")
            assert worker.alpha_lr_scheduler.last_epoch == alpha_scheduler_epoch + 1
            assert worker.optimizer_steps == 1
        expected = {
            name: tensor.clone()
            for name, tensor in worker.get_model_state_dict(False, True).items()
        }
        expected_alpha = {
            name: tensor.clone()
            for name, tensor in worker.entropy_temp.state_dict().items()
        }
        worker._init_target_shadow()
        worker.soft_update_target_model()
        expected_shadow = {
            name: tensor.clone() for name, tensor in worker.target_shadow.items()
        }
        with worker.engine.inference_context(worker.target_model):
            expected_target = {
                name: tensor.clone()
                for name, tensor in worker.engine.export_weights(
                    cpu_offload=False, full_state_dict=True, model=worker.target_model
                ).items()
            }
        worker.set_global_step(9)
        directory = tmp_path / "sac_checkpoint"
        worker.save_checkpoint(str(directory), step=9)
        worker.engine.load_weights(
            {name: tensor + 0.1 for name, tensor in expected.items()}
        )
        worker.load_checkpoint(str(directory))
        assert worker.version == 9
        for name, tensor in worker.entropy_temp.state_dict().items():
            torch.testing.assert_close(tensor, expected_alpha[name])
        for name, tensor in worker.get_model_state_dict(False, True).items():
            torch.testing.assert_close(tensor, expected[name])
        for name, tensor in worker.target_shadow.items():
            torch.testing.assert_close(tensor, expected_shadow[name])
        with worker.engine.inference_context(worker.target_model):
            for name, tensor in worker.engine.export_weights(
                cpu_offload=False, full_state_dict=True, model=worker.target_model
            ).items():
                torch.testing.assert_close(tensor, expected_target[name])

        def continue_critic_training() -> dict[str, torch.Tensor]:
            torch.manual_seed(71)
            worker.qf_optimizer.zero_grad()
            with worker.before_micro_batch(worker.model, True):
                loss, metrics = worker.forward_critic(
                    {
                        "curr_obs": {"states": torch.ones(2, 3)},
                        "next_obs": {"states": torch.zeros(2, 3)},
                        "actions": torch.zeros(2, 2),
                        "rewards": torch.ones(2, 1),
                        "terminations": torch.zeros(2, 1, dtype=torch.bool),
                    }
                )
                worker.backward(loss)
            worker.sac_optimizer_step("critic")
            return {
                name: tensor.clone()
                for name, tensor in worker.get_model_state_dict(False, True).items()
            }

        continued_weights = continue_critic_training()
        worker.load_checkpoint(str(directory))
        for name, tensor in continue_critic_training().items():
            torch.testing.assert_close(tensor, continued_weights[name], rtol=0, atol=0)
    finally:
        worker.close()
