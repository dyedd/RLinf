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

"""External actor selection, model setup ownership, and policy prediction."""

import asyncio
import inspect
import json
import os
import subprocess
import sys
from contextlib import AbstractContextManager, nullcontext
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from typing import Literal

import pytest
import torch
from omegaconf import DictConfig, OmegaConf, open_dict
from torch import nn
from torch.nn.parallel import DistributedDataParallel

import rlinf.config as config_module
import rlinf.workers.actor.backend as backend_module
from rlinf.data.schema.embodied_trajectory import RolloutGeometry
from rlinf.data.storage.replay.buffer import TrajectoryReplayBuffer
from rlinf.envs.layout import EnvLayout
from rlinf.models import get_model, register_model
from rlinf.models.embodiment.base_policy import (
    BasePolicy,
    ForwardArgument,
    ForwardResult,
    ForwardType,
    PredictionKwargs,
    TensorBatch,
    compile_policy_blocks,
)
from rlinf.models.embodiment.modules.entropy_tunning import EntropyTemperature
from rlinf.models.embodiment.openpi.tasks.dagger import Pi0DAgger
from rlinf.models.embodiment.openpi.tasks.dsrl import Pi0DSRL
from rlinf.models.embodiment.openpi.tasks.eval import Pi0Eval
from rlinf.models.embodiment.openpi.tasks.rl import Pi0RL
from rlinf.scheduler import Worker
from rlinf.scheduler.cluster.node import NodeGroupInfo, NodeInfo
from rlinf.scheduler.hardware import Accelerator, HardwareInfo, HardwareResource
from rlinf.scheduler.worker.worker import WorkerMeta
from rlinf.utils.utils import get_loss_agg_func
from rlinf.workers.actor import get_actor_worker
from rlinf.workers.actor.async_fsdp_dagger_policy_worker import AsyncDAggerMethods
from rlinf.workers.actor.async_fsdp_sac_policy_worker import (
    AsyncEmbodiedSACFSDPPolicy,
    AsyncSACMethods,
)
from rlinf.workers.actor.async_ppo_fsdp_worker import AsyncPPOMethods
from rlinf.workers.actor.backend import (
    get_embodied_backend,
    register_embodied_backend,
)
from rlinf.workers.actor.embodied_fsdp_actor_worker import (
    EmbodiedActorMethods,
    EmbodiedFSDPActor,
)
from rlinf.workers.actor.fsdp_actor_worker_pipeline import PipelineMethods
from rlinf.workers.actor.fsdp_dagger_policy_worker import DAggerMethods
from rlinf.workers.actor.fsdp_nft_policy_worker import EmbodiedNFTFSDPPolicy, NFTMethods
from rlinf.workers.actor.fsdp_rlt_ac_policy_worker import (
    AsyncRLTACMethods,
    RLTACMethods,
)
from rlinf.workers.actor.fsdp_sac_policy_worker import EmbodiedSACFSDPPolicy, SACMethods
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker


class ExternalActor(Worker):
    pass


class ExternalAsyncActor(Worker):
    pass


def select_external_actor(cfg: DictConfig) -> type[Worker]:
    return ExternalAsyncActor if cfg.runner.get("is_async", False) else ExternalActor


def validate_external_backend(cfg: DictConfig) -> DictConfig:
    with open_dict(cfg.actor):
        cfg.actor.engine_validated = True
    return cfg


@pytest.fixture
def external_backend(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(backend_module, "EMBODIED_BACKENDS", {})
    register_embodied_backend(
        "external", select_external_actor, validate_external_backend
    )
    return "external"


@pytest.mark.parametrize("name", ["", "fsdp", "megatron"])
def test_native_backend_names_cannot_be_overridden(name: str) -> None:
    with pytest.raises(ValueError, match="external backend name"):
        register_embodied_backend(
            name, select_external_actor, validate_external_backend
        )
    assert get_embodied_backend(name) is None


def test_external_selector_is_embodied_only(external_backend: str) -> None:
    cfg = OmegaConf.create(
        {
            "runner": {"task_type": "embodied", "use_training_pipeline": True},
            "actor": {"training_backend": external_backend},
            "algorithm": {"loss_type": "embodied_dagger"},
        }
    )
    assert get_actor_worker(cfg) is ExternalActor
    cfg.runner.task_type = "reasoning"
    with pytest.raises(ValueError, match="Unsupported training backend"):
        get_actor_worker(cfg)
    with pytest.raises(ValueError, match="already registered"):
        register_embodied_backend(
            external_backend, select_external_actor, validate_external_backend
        )


@pytest.mark.parametrize(
    ("task_type", "pipeline", "expected_class"),
    [
        ("reasoning", False, "FSDPActor"),
        ("embodied", False, "FSDPActor"),
        ("embodied", True, "PipelineEmbodiedFSDPActor"),
    ],
)
def test_native_fsdp_selector(
    task_type: str, pipeline: bool, expected_class: str
) -> None:
    pytest.importorskip("sortedcontainers")
    cfg = OmegaConf.create(
        {
            "runner": {
                "task_type": task_type,
                "use_training_pipeline": pipeline,
            },
            "actor": {"training_backend": "fsdp"},
            "algorithm": {"loss_type": "actor_critic"},
        }
    )
    assert get_actor_worker(cfg).__name__ == expected_class


class HardwareCluster:
    def __init__(
        self,
        cluster_cfg: DictConfig | None = None,
        distributed_log_dir: str | None = None,
    ) -> None:
        node = NodeInfo(
            node_labels=[],
            node_rank=0,
            ray_id="backend-test-node",
            node_ip="127.0.0.1",
            num_cpus=2,
            python_interpreter_path="python",
            default_env_vars={},
            env_vars={},
            hardware_resources=[
                HardwareResource(
                    type=Accelerator.HW_TYPE,
                    infos=[
                        HardwareInfo(type=Accelerator.HW_TYPE, model="NV_GPU:Test")
                        for _ in range(2)
                    ],
                )
            ],
        )
        self.node_group = NodeGroupInfo(label="default", nodes=[node])

    def get_node_group(self, label: str | None = None) -> NodeGroupInfo:
        return self.node_group


def backend_config(backend: str) -> DictConfig:
    return OmegaConf.create(
        {
            "runner": {"task_type": "embodied"},
            "cluster": {
                "component_placement": {
                    "actor": "0-1",
                    "rollout": "0",
                    "env": "0",
                }
            },
            "actor": {
                "training_backend": backend,
                "global_batch_size": 4,
                "micro_batch_size": 1,
                "model": {
                    "model_type": "mlp_policy",
                    "num_action_chunks": 1,
                    "action_dim": 2,
                    "precision": "fp32",
                },
            },
            "rollout": {"pipeline_stage_num": 1},
            "algorithm": {
                "loss_type": "actor",
                "adv_type": "gae",
                "group_size": 1,
            },
            "env": {
                "train": {
                    "env_type": "libero",
                    "total_num_envs": 4,
                    "auto_reset": True,
                    "ignore_terminations": False,
                    "rollout_epoch": 1,
                    "group_size": 1,
                    "max_steps_per_rollout_epoch": 4,
                    "max_episode_steps": 4,
                }
            },
        }
    )


@pytest.mark.parametrize("global_batch_size", [4, 3])
def test_external_validation_preserves_public_batch_checks(
    external_backend: str,
    monkeypatch: pytest.MonkeyPatch,
    global_batch_size: int,
) -> None:
    monkeypatch.setattr(config_module, "Cluster", HardwareCluster)
    cfg = backend_config(external_backend)
    cfg.actor.global_batch_size = global_batch_size
    if global_batch_size == 3:
        with pytest.raises(AssertionError, match="actor.global_batch_size"):
            config_module.validate_cfg(cfg)
    else:
        validated = config_module.validate_cfg(cfg)
        assert validated.actor.engine_validated
        assert "fsdp_config" not in validated.actor


@pytest.mark.parametrize("is_async", [False, True])
def test_external_selector_receives_entry_execution_mode(
    external_backend: str, monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    monkeypatch.setattr(config_module, "Cluster", HardwareCluster)
    cfg = config_module.validate_cfg(
        backend_config(external_backend), is_async=is_async
    )
    expected_actor = ExternalAsyncActor if is_async else ExternalActor
    assert get_actor_worker(cfg) is expected_actor
    cfg.runner.is_async = not is_async
    with pytest.raises(ValueError, match="conflicts with the selected entry point"):
        config_module.validate_cfg(cfg, is_async=is_async)


def test_external_backend_owns_replay_and_value_configuration(
    external_backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config_module, "Cluster", HardwareCluster)
    cfg = backend_config(external_backend)
    cfg.algorithm.loss_type = "actor_critic"
    cfg.algorithm.recompute_logprobs = True
    validated = config_module.validate_cfg(cfg)
    assert validated.actor.engine_validated
    assert "add_value_head" not in validated.actor.model
    cfg.algorithm.adv_type = "opd"
    with pytest.raises(AssertionError, match="not supported with adv_type=opd"):
        config_module.validate_cfg(cfg)


@pytest.mark.parametrize("reward_type", ["chunk_level", "action_level"])
def test_external_native_model_validation_preserves_reward_checks(
    external_backend: str, monkeypatch: pytest.MonkeyPatch, reward_type: str
) -> None:
    monkeypatch.setattr(config_module, "Cluster", HardwareCluster)
    cfg = backend_config(external_backend)
    cfg.actor.model.model_type = config_module.SupportedModel.LINGBOTVLAV2.value
    cfg.rollout.model = {"precision": "bf16"}
    cfg.algorithm.reward_type = reward_type
    if reward_type == "action_level":
        with pytest.raises(
            ValueError, match="expected algorithm.reward_type=chunk_level"
        ):
            config_module.validate_cfg(cfg)
    else:
        validated = config_module.validate_cfg(cfg)
        assert validated.actor.engine_validated
        assert "fsdp_config" not in validated.actor


@pytest.mark.parametrize("builder_owns_setup", [False, True])
def test_model_builder_owns_device_and_peft_setup(
    monkeypatch: pytest.MonkeyPatch, builder_owns_setup: bool
) -> None:
    model = nn.Linear(2, 2)
    parameter = model.weight
    moves: list[str] = []
    real_to = model.to

    def move_model(device: str) -> nn.Module:
        moves.append(device)
        return real_to(device)

    def build_model(cfg: DictConfig, torch_dtype: torch.dtype) -> nn.Module:
        assert torch_dtype == torch.float32
        return model

    monkeypatch.setattr(model, "to", move_model)
    monkeypatch.setattr(Worker, "torch_platform", torch.cpu)
    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    model_type = f"backend_setup_{builder_owns_setup}"
    register_model(
        model_type, build_model, force=True, builder_owns_setup=builder_owns_setup
    )
    cfg = OmegaConf.create(
        {
            "model_type": model_type,
            "precision": "fp32",
            "is_lora": builder_owns_setup,
            "load_to_device": True,
        }
    )
    assert get_model(cfg) is model
    assert model.weight is parameter
    assert moves == ([] if builder_owns_setup else ["cpu"])
    register_model(model_type, build_model, force=True)
    cfg.is_lora = False
    get_model(cfg)
    assert moves[-1] == "cpu"


def test_owned_builder_preserves_real_peft_parameter_tree() -> None:
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model

    prepared_policy = get_peft_model(
        nn.Sequential(nn.Linear(4, 4)),
        LoraConfig(r=2, lora_alpha=2, target_modules=["0"]),
    )
    parameters = dict(prepared_policy.named_parameters())

    def build_model(cfg: DictConfig, torch_dtype: torch.dtype) -> nn.Module:
        return prepared_policy

    register_model(
        "backend_owned_peft",
        build_model,
        force=True,
        builder_owns_setup=True,
    )
    cfg = OmegaConf.create(
        {
            "model_type": "backend_owned_peft",
            "precision": "fp32",
            "is_lora": True,
            "lora_rank": 2,
        }
    )
    policy = get_model(cfg)
    assert policy is prepared_policy
    assert dict(policy.named_parameters()).keys() == parameters.keys()
    assert all(
        parameter is parameters[name] for name, parameter in policy.named_parameters()
    )
    policy(torch.ones(2, 4)).sum().backward()
    assert any(
        parameter.grad is not None
        for name, parameter in policy.named_parameters()
        if "lora_" in name
    )


class PredictionPolicy(nn.Module, BasePolicy):
    def __init__(self, scale: float, explicit_mode: bool = False) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale))
        self.explicit_mode = explicit_mode
        self.prediction_options: list[PredictionKwargs] = []

    def default_forward(self, state: torch.Tensor) -> torch.Tensor:
        return state * self.scale

    def predict_action_kwargs(
        self, *, mode: str, default_kwargs: PredictionKwargs
    ) -> PredictionKwargs:
        options = {"mode": mode} if self.explicit_mode else default_kwargs
        self.prediction_options.append(dict(options))
        return options

    def predict_action_batch(
        self,
        env_obs: dict[str, torch.Tensor],
        mode: str | None = None,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 0,
    ) -> tuple[torch.Tensor, dict[str, TensorBatch]]:
        actions = self.default_forward(env_obs["state"])
        return actions, {"forward_inputs": {"action": actions, "model_action": actions}}


@pytest.mark.parametrize("beta", [0.0, 1.0])
@pytest.mark.parametrize("explicit_mode", [False, True])
def test_prediction_uses_acting_and_relabel_policy_options(
    beta: float, explicit_mode: bool
) -> None:
    worker = MultiStepRolloutWorker.__new__(MultiStepRolloutWorker)
    worker.hf_model = PredictionPolicy(1.0, explicit_mode=explicit_mode)
    worker.expert_model = PredictionPolicy(2.0)
    worker.rollout_model_config = OmegaConf.create({"model_type": "gr00t_n1d6"})
    worker.expert_model_config = OmegaConf.create({"model_type": "openvla"})
    worker.enable_dagger = True
    worker.algorithm_cfg = OmegaConf.create({"dagger": {"only_save_expert": False}})
    worker._dagger_sampling_params = {"beta": beta}
    worker._train_sampling_params = {
        "do_sample": True,
        "temperature": 0.7,
        "top_k": 10,
    }
    worker._eval_sampling_params = {"do_sample": False}
    actions, result = inspect.unwrap(MultiStepRolloutWorker.predict)(
        worker, {"state": torch.ones(2, 2)}, mode="train"
    )
    assert torch.equal(actions, torch.full((2, 2), 1.0 if beta == 0 else 2.0))
    assert torch.equal(result["forward_inputs"]["action"], torch.full((2, 2), 2.0))
    assert worker.expert_model.prediction_options == [worker._train_sampling_params]
    expected_learner_options = {"mode": "train" if explicit_mode else "eval"}
    assert worker.hf_model.prediction_options == (
        [expected_learner_options] if beta == 0 else []
    )


@pytest.mark.parametrize("policy_class", [Pi0Eval, Pi0RL, Pi0DAgger, Pi0DSRL])
@pytest.mark.parametrize(
    ("mode", "enable_dagger", "expected_mode"),
    [("train", False, "train"), ("eval", False, "eval"), ("train", True, "eval")],
)
def test_native_openpi_prediction_defaults_without_optional_hook(
    policy_class: type[nn.Module],
    mode: str,
    enable_dagger: bool,
    expected_mode: str,
) -> None:
    """Native OpenPI policies accept prediction options without a BasePolicy hook."""
    policy = policy_class.__new__(policy_class)
    nn.Module.__init__(policy)
    worker = MultiStepRolloutWorker.__new__(MultiStepRolloutWorker)
    worker.enable_dagger = enable_dagger
    worker._train_sampling_params = {"do_sample": True}
    worker._eval_sampling_params = {"do_sample": False}
    options = worker.get_predict_action_kwargs(
        policy, OmegaConf.create({"model_type": "openpi"}), mode
    )
    assert options == {"mode": expected_mode}
    bound = inspect.signature(policy.predict_action_batch).bind(env_obs={}, **options)
    assert bound.arguments["mode"] == expected_mode


@pytest.mark.parametrize("beta", [0.0, 1.0])
def test_native_openpi_expert_acting_and_relabel(
    beta: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HF prediction reaches a native expert without requiring a prediction hook."""
    expert = Pi0Eval.__new__(Pi0Eval)
    nn.Module.__init__(expert)
    expert.eval_seed = None
    expert.eval_batch_size = None
    expert_observations: list[TensorBatch] = []

    def prepare_observation(
        env_obs: TensorBatch, *, env_name: str | None = None
    ) -> TensorBatch:
        return env_obs

    def predict_expert(
        observation: TensorBatch,
        *,
        env_name: str | None = None,
        noise: torch.Tensor | None = None,
        rng: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, TensorBatch]]:
        expert_observations.append(observation)
        actions = observation["state"] * 2
        return actions, {"forward_inputs": {"action": actions, "model_action": actions}}

    monkeypatch.setattr(expert, "env_obs_to_observation", prepare_observation)
    monkeypatch.setattr(expert, "_predict_eval", predict_expert)
    worker = MultiStepRolloutWorker.__new__(MultiStepRolloutWorker)
    worker.hf_model = PredictionPolicy(1.0, explicit_mode=True)
    worker.expert_model = expert
    worker.rollout_model_config = OmegaConf.create({"model_type": "gr00t_n1d6"})
    worker.expert_model_config = OmegaConf.create({"model_type": "openpi"})
    worker.enable_dagger = True
    worker.algorithm_cfg = OmegaConf.create({"dagger": {"only_save_expert": False}})
    worker._dagger_sampling_params = {"beta": beta}
    worker._train_sampling_params = {"do_sample": True}
    worker._eval_sampling_params = {"do_sample": False}
    worker._timer_metrics = {}
    worker._accelerator_type = Worker.accelerator_type
    actions, result = worker.predict({"state": torch.ones(2, 2)}, mode="train")
    assert len(expert_observations) == 1
    assert worker.hf_model.prediction_options == (
        [{"mode": "train"}] if beta == 0 else []
    )
    torch.testing.assert_close(actions, torch.full((2, 2), 1.0 if beta == 0 else 2.0))
    torch.testing.assert_close(
        result["forward_inputs"]["action"], torch.full((2, 2), 2.0)
    )
    assert result["expert_label_flag"] is True
    assert "predict" in worker._timer_metrics


def test_prediction_hook_attribute_error_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy = PredictionPolicy(1.0)
    failure = AttributeError("policy prediction setup failed")

    def fail_prediction_hook(
        *, mode: str, default_kwargs: PredictionKwargs
    ) -> PredictionKwargs:
        raise failure

    monkeypatch.setattr(policy, "predict_action_kwargs", fail_prediction_hook)
    worker = MultiStepRolloutWorker.__new__(MultiStepRolloutWorker)
    worker.enable_dagger = False
    worker._train_sampling_params = {"do_sample": True}
    worker._eval_sampling_params = {"do_sample": False}
    with pytest.raises(AttributeError) as captured:
        worker.get_predict_action_kwargs(
            policy, OmegaConf.create({"model_type": "openvla"}), "train"
        )
    assert captured.value is failure


@pytest.mark.parametrize(
    "methods_class",
    [
        EmbodiedActorMethods,
        DAggerMethods,
        NFTMethods,
        PipelineMethods,
        AsyncDAggerMethods,
        AsyncSACMethods,
        AsyncPPOMethods,
        SACMethods,
        RLTACMethods,
        AsyncRLTACMethods,
    ],
)
def test_extracted_worker_methods_keep_failure_wrappers(
    methods_class: type,
) -> None:
    assert type(methods_class) is WorkerMeta
    for method_name, method in vars(methods_class).items():
        if inspect.isfunction(method) and (
            not method_name.startswith("_") or method_name == "__init__"
        ):
            wrapped = method.__wrapped__
            assert inspect.signature(method) == inspect.signature(wrapped)
            assert inspect.iscoroutinefunction(method) == inspect.iscoroutinefunction(
                wrapped
            )


class BoundaryPolicy(nn.Module):
    def __init__(self, failure: SystemExit | ValueError | None) -> None:
        super().__init__()
        self.failure = failure
        self.global_step: int | None = None
        self.closed: bool = False

    def set_global_step(self, global_step: int) -> None:
        self.global_step = global_step
        if self.failure is not None:
            raise self.failure

    def close(self) -> None:
        self.closed = True
        if self.failure is not None:
            raise self.failure


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("failure_kind", ["return", "value_error", "system_exit"])
def test_native_worker_entry_failure_contract(
    is_async: bool, failure_kind: Literal["return", "value_error", "system_exit"]
) -> None:
    """Sync and async native entries convert SystemExit and preserve other outcomes."""
    if failure_kind == "system_exit":
        failure = SystemExit(17)
    elif failure_kind == "value_error":
        failure = ValueError("policy boundary failed")
    else:
        failure = None
    policy = BoundaryPolicy(failure)
    actor = (
        AsyncEmbodiedSACFSDPPolicy.__new__(AsyncEmbodiedSACFSDPPolicy)
        if is_async
        else EmbodiedFSDPActor.__new__(EmbodiedFSDPActor)
    )
    actor.model = policy
    actor.buffer_dataset = policy
    if failure is None:
        result = asyncio.run(actor.stop()) if is_async else actor.set_global_step(7)
        assert result is None
    else:
        expected_exception = (
            RuntimeError if failure_kind == "system_exit" else ValueError
        )
        with pytest.raises(expected_exception) as captured:
            if is_async:
                asyncio.run(actor.stop())
            else:
                actor.set_global_step(7)
        if failure_kind == "system_exit":
            assert captured.value.__context__ is failure
            assert "SystemExit caught" in str(captured.value)
            assert ("stop" if is_async else "set_global_step") in str(captured.value)
        else:
            assert captured.value is failure
    assert policy.closed if is_async else policy.global_step == 7
    if not is_async:
        assert actor.version == 7


def test_ppo_no_sync_covers_forward_loss_and_backward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Policy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.logprob = nn.Parameter(torch.tensor(0.1))

        def forward(
            self,
            forward_inputs: TensorBatch,
            compute_logprobs: bool,
            compute_entropy: bool,
            compute_values: bool,
            use_cache: bool,
        ) -> dict[str, torch.Tensor]:
            return {"logprobs": self.logprob.expand(1, 1, 2)}

    class Actor(EmbodiedActorMethods):
        def before_micro_batch(
            self, model: nn.Module, is_last_micro_batch: bool
        ) -> AbstractContextManager[None]:
            return nullcontext() if is_last_micro_batch else model.no_sync()

        def forward_context(self) -> AbstractContextManager[None]:
            return nullcontext()

        def forward_model(self, arguments: dict[str, ForwardArgument]) -> ForwardResult:
            return self.model(**arguments)

        def get_forward_kwargs(
            self, prev_logprobs: torch.Tensor
        ) -> dict[str, torch.Tensor]:
            return {}

        def select_previous_logprobs(
            self, output: dict[str, torch.Tensor], prev_logprobs: torch.Tensor
        ) -> torch.Tensor:
            return prev_logprobs

        def get_loss_options(self) -> dict[str, float]:
            return {}

        def backward(self, loss: torch.Tensor) -> None:
            loss.backward()

    torch.distributed.init_process_group(
        "gloo",
        init_method=(tmp_path / "rendezvous").as_uri(),
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=30),
    )
    try:
        actor = Actor.__new__(Actor)
        actor.model = DistributedDataParallel(Policy())
        actor.cfg = backend_config("external")
        actor.cfg.algorithm.update(
            {
                "adv_type": "reinpp",
                "logprob_type": "token_level",
                "reward_type": "chunk_level",
                "clip_ratio_high": 0.2,
                "clip_ratio_low": 0.2,
                "entropy_bonus": 0.0,
            }
        )
        actor.device = torch.device("cpu")
        actor.gradient_accumulation = 2
        actor.optimizer_steps = 0
        actor.critic_warmup_steps = 0
        actor.enable_sft_co_train = False
        actor.loss_agg_func = get_loss_agg_func("token-mean")
        sync_during_backward: list[bool] = []
        sync_during_forward: list[bool] = []

        def record_gradient(gradient: torch.Tensor) -> torch.Tensor:
            sync_during_backward.append(actor.model.require_backward_grad_sync)
            return gradient

        def record_forward(
            model: nn.Module, arguments: tuple[torch.Tensor, ...]
        ) -> None:
            sync_during_forward.append(actor.model.require_backward_grad_sync)

        actor.model.module.logprob.register_hook(record_gradient)
        actor.model.module.register_forward_pre_hook(record_forward)
        monkeypatch.setattr(Worker, "torch_platform", torch.cpu)
        batch = {
            "forward_inputs": {},
            "advantages": torch.ones(1, 1, 1),
            "prev_logprobs": torch.zeros(1, 1, 2),
        }
        metrics: dict[str, list[float]] = {}
        actor.train_micro_batch(batch, metrics, is_last=False)
        actor.train_micro_batch(batch, metrics, is_last=True)
        assert sync_during_forward == [False, True]
        assert sync_during_backward == [False, True]
        assert torch.isfinite(actor.model.module.logprob.grad)
        assert len(metrics["actor/total_loss"]) == 2
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("strategy", ["fsdp", "fsdp2"])
def test_native_engine_initialization_uses_actor_config(
    strategy: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(Worker, "torch_platform", torch.cpu)
    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    torch.distributed.init_process_group(
        "gloo",
        init_method=(tmp_path / "native-rendezvous").as_uri(),
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=30),
    )
    try:
        cfg = backend_config("fsdp")
        cfg.actor.fsdp_config = {
            "strategy": strategy,
            "amp_autocast": {"enabled": False},
        }
        actor = EmbodiedFSDPActor.__new__(EmbodiedFSDPActor)
        actor.initialize_training_engine(cfg, world_size=1, rank=0)
        assert actor._cfg is cfg.actor
        assert actor._strategy.world_size == 1
        assert actor.torch_dtype == torch.float32
        assert actor._dp_group is actor._device_mesh["fsdp"].get_group()
        assert actor._strategy._dp_group is actor._dp_group
        assert not actor.is_weight_offloaded
        assert not actor.is_optimizer_offloaded
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("component", ["actor", "critic", "alpha"])
def test_native_sac_step_preserves_clipping_scheduler_and_gradients(
    component: Literal["actor", "critic", "alpha"],
) -> None:
    class Policy(nn.Linear):
        def clip_grad_norm_(self, max_norm: float) -> torch.Tensor:
            return torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm)

    actor = EmbodiedSACFSDPPolicy.__new__(EmbodiedSACFSDPPolicy)
    actor.model = Policy(2, 2)
    actor.entropy_temp = EntropyTemperature(0.1, device="cpu")
    actor.cfg = backend_config("fsdp")
    actor.cfg.actor.optim = {"clip_grad": 0.2}
    actor.cfg.actor.critic_optim = {"clip_grad": 0.3}
    actor.cfg.algorithm.entropy_tuning = {"optim": {"clip_grad": 0.4}}
    actor.optimizer = torch.optim.SGD([actor.model.weight], lr=0.1)
    actor.qf_optimizer = torch.optim.SGD([actor.model.bias], lr=0.2)
    actor.alpha_optimizer = torch.optim.SGD(actor.entropy_temp.parameters(), lr=0.3)
    actor.lr_scheduler = torch.optim.lr_scheduler.StepLR(actor.optimizer, 1, 0.5)
    actor.qf_lr_scheduler = torch.optim.lr_scheduler.StepLR(actor.qf_optimizer, 1, 0.5)
    actor.alpha_lr_scheduler = torch.optim.lr_scheduler.StepLR(
        actor.alpha_optimizer, 1, 0.5
    )
    reference_model = deepcopy(actor.model)
    reference_alpha = deepcopy(actor.entropy_temp)
    if component == "actor":
        optimizer, scheduler = actor.optimizer, actor.lr_scheduler
        parameters = [reference_model.weight]
        clip_grad = 0.2
    elif component == "critic":
        optimizer, scheduler = actor.qf_optimizer, actor.qf_lr_scheduler
        parameters = [reference_model.bias]
        clip_grad = 0.3
    else:
        optimizer, scheduler = actor.alpha_optimizer, actor.alpha_lr_scheduler
        parameters = list(reference_alpha.parameters())
        clip_grad = 0.4
    reference_optimizer = torch.optim.SGD(
        parameters, lr=optimizer.param_groups[0]["lr"]
    )
    reference_scheduler = torch.optim.lr_scheduler.StepLR(reference_optimizer, 1, 0.5)
    loss = actor.model(torch.ones(2, 2)).sum() + actor.entropy_temp.base_alpha
    actor.backward(loss)
    reference_loss = (
        reference_model(torch.ones(2, 2)).sum() + reference_alpha.base_alpha
    )
    reference_loss.backward()
    clipped_parameters = (
        reference_alpha.base_alpha
        if component == "alpha"
        else reference_model.parameters()
    )
    expected_norm = torch.nn.utils.clip_grad_norm_(clipped_parameters, clip_grad)
    reference_optimizer.step()
    reference_scheduler.step()
    gradient_norm = actor.sac_optimizer_step(component)
    torch.testing.assert_close(gradient_norm, expected_norm)
    torch.testing.assert_close(actor.model.weight, reference_model.weight)
    torch.testing.assert_close(actor.model.bias, reference_model.bias)
    torch.testing.assert_close(
        actor.entropy_temp.base_alpha, reference_alpha.base_alpha
    )
    assert optimizer.param_groups[0]["lr"] == reference_optimizer.param_groups[0]["lr"]
    assert scheduler.last_epoch == reference_scheduler.last_epoch == 1
    assert actor.model.weight.grad is not None
    assert actor.model.bias.grad is not None
    assert actor.entropy_temp.base_alpha.grad is not None


@pytest.mark.parametrize("compile_actor", [False, True])
@pytest.mark.parametrize("compile_rollout", [False, True])
def test_policy_block_compilation_is_local_to_each_role(
    compile_actor: bool, compile_rollout: bool
) -> None:
    class ActionBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bias: nn.Parameter = nn.Parameter(torch.zeros(()))

        def forward(self, state: torch.Tensor) -> torch.Tensor:
            return state + self.bias + int(torch.compiler.is_compiling())

    class BlockPolicy(PredictionPolicy):
        compile_block_types: tuple[type[nn.Module], ...] = (ActionBlock,)

        def __init__(self) -> None:
            super().__init__(2.0)
            self.block: ActionBlock = ActionBlock()

        def default_forward(self, state: torch.Tensor) -> torch.Tensor:
            return self.block(state) * self.scale

    actor = EmbodiedFSDPActor.__new__(EmbodiedFSDPActor)
    actor.model = BlockPolicy()
    rollout = deepcopy(actor.model).eval()
    parameter = actor.model.block.bias
    keys = set(actor.model.state_dict())
    if compile_actor:
        actor.compile_training_models()
    if compile_rollout:
        rollout.enable_torch_compile(mode="default")

    assert actor.model.block.bias is parameter
    assert set(actor.model.state_dict()) == keys
    rollout.load_state_dict(actor.model.state_dict(), strict=True)
    state = torch.ones(2)
    output = actor.model.default_forward(state)
    output.sum().backward()
    torch.testing.assert_close(output, (state + int(compile_actor)) * 2)
    torch.testing.assert_close(parameter.grad, torch.tensor(4.0))
    actions, _ = rollout.predict_action_batch({"state": state})
    torch.testing.assert_close(actions, (state + int(compile_rollout)) * 2)


def test_compile_policy_blocks_selects_rollout_vs_actor_and_headroom() -> None:
    class InnerBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bias: nn.Parameter = nn.Parameter(torch.zeros(()))

        def forward(self, state: torch.Tensor) -> torch.Tensor:
            return state + self.bias + int(torch.compiler.is_compiling())

    class OuterBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers: nn.ModuleList = nn.ModuleList([InnerBlock(), InnerBlock()])

        def forward(self, state: torch.Tensor) -> torch.Tensor:
            out = state + 10 * int(torch.compiler.is_compiling())
            for layer in self.layers:
                out = layer(out)
            return out

    class SplitCompilePolicy(PredictionPolicy):
        compile_block_types: tuple[type[nn.Module], ...] = (InnerBlock,)
        rollout_compile_block_types: tuple[type[nn.Module], ...] = (OuterBlock,)

        def __init__(self) -> None:
            super().__init__(1.0)
            self.outer: OuterBlock = OuterBlock()

        def default_forward(self, state: torch.Tensor) -> torch.Tensor:
            return self.outer(state)

    class FallbackCompilePolicy(PredictionPolicy):
        compile_block_types: tuple[type[nn.Module], ...] = (InnerBlock,)

        def __init__(self) -> None:
            super().__init__(1.0)
            self.outer: OuterBlock = OuterBlock()

        def default_forward(self, state: torch.Tensor) -> torch.Tensor:
            return self.outer(state)

    class WrappedCompilePolicy(PredictionPolicy):
        compile_block_types: tuple[type[nn.Module], ...] = (InnerBlock,)

        def __init__(self) -> None:
            super().__init__(1.0)
            self.policy: SplitCompilePolicy = SplitCompilePolicy()

        def default_forward(self, state: torch.Tensor) -> torch.Tensor:
            return self.policy.default_forward(state)

    original_cache_limit = torch._dynamo.config.cache_size_limit
    torch._dynamo.config.cache_size_limit = 8
    try:
        actor = EmbodiedFSDPActor.__new__(EmbodiedFSDPActor)
        actor.model = SplitCompilePolicy()
        actor.compile_training_models()
        assert torch._dynamo.config.cache_size_limit >= 64
        # Actor compiles only InnerBlock (not OuterBlock): 0*10 + 1 + 1 = +2.
        state = torch.zeros(2)
        actor_out = actor.model.default_forward(state)
        torch.testing.assert_close(actor_out, torch.full((2,), 2.0))
        actor_out.sum().backward()
        for layer in actor.model.outer.layers:
            assert isinstance(layer, InnerBlock)
            assert layer.bias.grad is not None

        # Rollout prefers rollout_compile_block_types (OuterBlock): outer+inner trace -> 10 + 1 + 1 = +12,
        # and inner block forward attributes remain untouched (compiled only at outer boundary).
        rollout = SplitCompilePolicy().eval()
        rollout.enable_torch_compile(mode="default")
        assert "forward" in rollout.outer.__dict__
        assert all("forward" not in layer.__dict__ for layer in rollout.outer.layers)
        rollout_actions, _ = rollout.predict_action_batch({"state": state})
        torch.testing.assert_close(rollout_actions, torch.full((2,), 12.0))

        # Empty rollout_compile_block_types falls back to compile_block_types.
        fallback_rollout = FallbackCompilePolicy().eval()
        fallback_rollout.enable_torch_compile(mode="default")
        assert "forward" not in fallback_rollout.outer.__dict__
        assert all(
            "forward" in layer.__dict__ for layer in fallback_rollout.outer.layers
        )
        fallback_actions, _ = fallback_rollout.predict_action_batch({"state": state})
        torch.testing.assert_close(fallback_actions, torch.full((2,), 2.0))

        # Wrapper policy without copied rollout_compile_block_types forwards inner policy's attribute.
        wrapped_rollout = WrappedCompilePolicy().eval()
        wrapped_rollout.enable_torch_compile(mode="default")
        assert "forward" in wrapped_rollout.policy.outer.__dict__
        assert all(
            "forward" not in layer.__dict__
            for layer in wrapped_rollout.policy.outer.layers
        )
        wrapped_actions, _ = wrapped_rollout.predict_action_batch({"state": state})
        torch.testing.assert_close(wrapped_actions, torch.full((2,), 12.0))

        # Explicit block_types override and invalid role validation.
        explicit_policy = FallbackCompilePolicy().eval()
        assert compile_policy_blocks(
            explicit_policy, mode="default", block_types=(OuterBlock,)
        )
        explicit_actions, _ = explicit_policy.predict_action_batch({"state": state})
        torch.testing.assert_close(explicit_actions, torch.full((2,), 12.0))

        with pytest.raises(ValueError, match="Expected role"):
            compile_policy_blocks(explicit_policy, role="unknown")  # type: ignore[arg-type]
    finally:
        torch._dynamo.config.cache_size_limit = original_cache_limit


@pytest.mark.parametrize("gc_after_training", [False, True])
def test_actor_gc_after_training_controls_explicit_gc_and_validation(
    external_backend: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gc_after_training: bool,
) -> None:
    import gc

    monkeypatch.setattr(config_module, "Cluster", HardwareCluster)
    cfg = backend_config(external_backend)
    cfg.actor.seed = 42
    cfg.actor.gc_after_training = gc_after_training
    cfg.rollout.gc_after_weight_sync = gc_after_training
    validated = config_module.validate_cfg(cfg)
    assert validated.actor.gc_after_training is gc_after_training
    assert validated.rollout.gc_after_weight_sync is gc_after_training

    bad_actor_cfg = backend_config(external_backend)
    bad_actor_cfg.actor.gc_after_training = "false"
    with pytest.raises(ValueError, match="actor.gc_after_training"):
        config_module.validate_cfg(bad_actor_cfg)

    bad_rollout_cfg = backend_config(external_backend)
    bad_rollout_cfg.rollout.gc_after_weight_sync = 1
    with pytest.raises(ValueError, match="rollout.gc_after_weight_sync"):
        config_module.validate_cfg(bad_rollout_cfg)

    class _NoopPlatform:
        @staticmethod
        def synchronize() -> None:
            return None

        @staticmethod
        def ipc_collect() -> None:
            return None

        @staticmethod
        def empty_cache() -> None:
            return None

    class _ZeroShardGeometry:
        @staticmethod
        def shards_per_actor() -> int:
            return 0

        class layout:
            specs: tuple[object, ...] = ()

    class _ChannelStub:
        async def get(self, async_op: bool = True) -> None:
            del async_op
            raise AssertionError("Zero shards should not read from channel.")

    monkeypatch.setattr(Worker, "torch_platform", _NoopPlatform)
    actor = EmbodiedFSDPActor.__new__(EmbodiedFSDPActor)
    actor.cfg = validated
    actor._gc_after_training = gc_after_training
    actor._rollout_geometry = _ZeroShardGeometry()
    actor._timer_metrics = {}
    actor._accelerator_type = Worker.accelerator_type
    actor.is_weight_offloaded = False
    actor.is_optimizer_offloaded = False
    actor.model = nn.Linear(2, 2)
    actor.optimizer = torch.optim.SGD(actor.model.parameters(), lr=0.1)
    actor.lr_scheduler = torch.optim.lr_scheduler.StepLR(actor.optimizer, 1, 1.0)
    actor._rank = 0
    actor._world_size = 1
    actor._training_round = 0
    actor._pool_env_names = []
    actor.rollout_batches = []
    with open_dict(actor.cfg.algorithm):
        actor.cfg.algorithm.update_epoch = 0

    gc_starts: list[int] = []

    def _observe_gc(phase: str, info: dict[str, int]) -> None:
        if phase == "start":
            gc_starts.append(int(info.get("generation", -1)))

    torch.distributed.init_process_group(
        "gloo",
        init_method=(tmp_path / f"gc-rendezvous-{int(gc_after_training)}").as_uri(),
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=30),
    )
    was_enabled = gc.isenabled()
    gc.disable()
    gc.callbacks.append(_observe_gc)
    try:
        asyncio.run(actor.recv_rollout_trajectories(_ChannelStub()))
        if gc_after_training:
            assert len(gc_starts) >= 1
        else:
            assert gc_starts == []

        gc_starts.clear()
        actor.run_training()
        if gc_after_training:
            assert len(gc_starts) >= 1
        else:
            assert gc_starts == []
    finally:
        gc.callbacks.remove(_observe_gc)
        if was_enabled:
            gc.enable()
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("actor_class", [EmbodiedFSDPActor, EmbodiedSACFSDPPolicy])
def test_native_compile_preserves_default_mode_and_parameter_identity(
    actor_class: type[EmbodiedFSDPActor], monkeypatch: pytest.MonkeyPatch
) -> None:
    real_compile = torch.compile
    compile_modes: list[str] = []

    def compile_policy(model: nn.Module, *, mode: str) -> nn.Module:
        compile_modes.append(mode)
        return real_compile(model, mode=mode, backend="eager")

    monkeypatch.setattr(torch, "compile", compile_policy)
    actor = actor_class.__new__(actor_class)
    actor.model = nn.Linear(2, 2)
    original_model = actor.model
    original_parameters = list(original_model.parameters())
    observation = torch.ones(1, 2)
    expected = original_model(observation)
    if actor_class is EmbodiedSACFSDPPolicy:
        actor.target_model = deepcopy(original_model)
        original_target = actor.target_model
        target_parameters = list(original_target.parameters())
    actor.compile_training_models()
    assert actor.model is not original_model
    assert all(
        actual is original
        for actual, original in zip(
            actor.model.parameters(), original_parameters, strict=True
        )
    )
    torch.testing.assert_close(actor.model(observation), expected)
    if actor_class is EmbodiedSACFSDPPolicy:
        assert actor.target_model is not original_target
        assert all(
            actual is original
            for actual, original in zip(
                actor.target_model.parameters(), target_parameters, strict=True
            )
        )
        torch.testing.assert_close(actor.target_model(observation), expected)
        assert compile_modes == ["default", "default"]
    else:
        assert compile_modes == ["default"]


class CompileRuntime(EmbodiedActorMethods):
    def __init__(self, cfg: DictConfig) -> None:
        self.cfg: DictConfig = cfg
        self._rollout_geometry = RolloutGeometry(
            layout=EnvLayout(cfg.env.train, 1, "env.train"),
            stage_num=1,
            num_action_chunks=cfg.actor.model.num_action_chunks,
            actor_world_size=1,
        )
        self.model_owner: nn.Module = nn.Linear(2, 2)
        self.compile_calls: int = 0
        self.target_model: nn.Module | None = None
        self.target_model_initialized: bool = False
        self.device: torch.device = torch.device("cpu")
        self._rank: int = 0
        self._world_size: int = 1
        self.use_dsrl: bool = False

    @property
    def model(self) -> nn.Module:
        return self.model_owner

    def setup_model_and_optimizer(self, initialize_target: bool = False) -> None:
        if initialize_target:
            self.target_model = deepcopy(self.model_owner)
            self.target_model_initialized = True

    def compile_training_models(self) -> None:
        self.compile_calls += 1
        self.model_owner = torch.compile(
            self.model_owner, mode="default", backend="eager"
        )
        if self.target_model_initialized:
            self.target_model = torch.compile(
                self.target_model, mode="default", backend="eager"
            )


@pytest.mark.parametrize("algorithm", ["dagger", "sac"])
@pytest.mark.parametrize("compile_enabled", [False, True])
def test_algorithm_compile_uses_the_owner_of_a_readonly_model(
    algorithm: Literal["dagger", "sac"], compile_enabled: bool, tmp_path: Path
) -> None:
    class DAggerActor(DAggerMethods, CompileRuntime):
        pass

    class SACActor(SACMethods, CompileRuntime):
        pass

    cfg = backend_config("external")
    cfg.actor.compile_model = compile_enabled
    cfg.algorithm.replay_buffer = {
        "enable_cache": True,
        "cache_size": 8,
        "sample_window_size": 1,
        "auto_save": False,
        "auto_save_path": str(tmp_path),
        "min_buffer_size": 1,
        "prefetch_size": 1,
    }
    actor = DAggerActor(cfg) if algorithm == "dagger" else SACActor(cfg)
    original_model = actor.model
    original_parameters = list(original_model.parameters())
    observation = torch.ones(1, 2)
    expected = original_model(observation)
    actor.init_worker()
    assert isinstance(actor.replay_buffer.buffers[None], TrajectoryReplayBuffer)
    assert actor.compile_calls == int(compile_enabled)
    assert all(
        actual is original
        for actual, original in zip(
            actor.model.parameters(), original_parameters, strict=True
        )
    )
    torch.testing.assert_close(actor.model(observation), expected)
    if algorithm == "sac":
        torch.testing.assert_close(actor.target_model(observation), expected)


class NFTVelocityPolicy(nn.Module):
    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale, dtype=torch.float64))
        self.config = OmegaConf.create(
            {"num_steps": 4, "compile_transformer_forward": True}
        )
        self.batch_sizes: list[int] = []
        self.forward_states: list[tuple[bool, bool, bool]] = []
        self.reference_preparations: int = 0

    def prepare_nft_reference_model(self) -> None:
        self.reference_preparations += 1

    def forward(
        self,
        forward_type: ForwardType,
        forward_inputs: TensorBatch,
        nft_inputs: dict[str, torch.Tensor],
        compute_values: bool,
    ) -> dict[str, torch.Tensor]:
        assert forward_type is ForwardType.NFT
        assert compute_values is False
        assert forward_inputs["tag"] == "static"
        self.batch_sizes.append(nft_inputs["x_t"].shape[0])
        self.forward_states.append(
            (torch.is_grad_enabled(), torch.is_autocast_enabled("cpu"), self.training)
        )
        observation = forward_inputs["observation"]
        offset = observation["offset"].reshape(-1, 1, 1)
        return {
            "v_theta": self.scale * nft_inputs["x_t"]
            + offset
            + nft_inputs["timesteps"].reshape(-1, 1, 1)
        }


class NativeNFTReferenceActor(EmbodiedNFTFSDPPolicy):
    def model_provider_func(self) -> nn.Module:
        self.reference_lifecycle.append("build")
        return self.reference_model

    def offload_param_and_grad(self, offload_grad: bool = False) -> None:
        self.reference_lifecycle.append("offload")
        self.model.to("cpu")
        self.is_weight_offloaded = True

    def load_param_and_grad(
        self, device_id: int | torch.device, load_grad: bool = False
    ) -> None:
        self.reference_lifecycle.append("load")
        self.model.to(device_id)
        self.is_weight_offloaded = False


class ExternalNFTReferenceActor(NFTMethods):
    def nft_reference_context(self) -> AbstractContextManager[nn.Module]:
        self.reference_context_entries += 1
        return nullcontext(self.reference_model)

    def forward_model(
        self, arguments: dict[str, ForwardArgument], *, model: nn.Module | None = None
    ) -> ForwardResult:
        assert model is self.reference_model
        return model(**arguments)

    def get_nft_num_steps(self) -> int:
        return self.model.config.num_steps


@pytest.fixture
def nft_cpu_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    def clear_device_cache() -> None:
        return None

    monkeypatch.setattr(Worker, "torch_platform", torch.cpu)
    monkeypatch.setattr(torch.cpu, "ipc_collect", clear_device_cache, raising=False)
    monkeypatch.setattr(torch.cpu, "empty_cache", clear_device_cache, raising=False)


def nft_reference_actor(
    backend: Literal["native", "external"],
    tau: float,
    initially_offloaded: bool,
    micro_batch_size: int,
) -> NativeNFTReferenceActor | ExternalNFTReferenceActor:
    actor_class = (
        NativeNFTReferenceActor if backend == "native" else ExternalNFTReferenceActor
    )
    actor = actor_class.__new__(actor_class)
    actor.cfg = OmegaConf.create(
        {
            "actor": {"micro_batch_size": micro_batch_size},
            "algorithm": {"nft_tau": tau, "recompute_v": True},
        }
    )
    actor.model = NFTVelocityPolicy(1.0)
    actor.reference_model = NFTVelocityPolicy(3.0)
    actor.rollout_model_state_dict = {"scale": torch.tensor(3.0, dtype=torch.float64)}
    actor._cached_ref_model = None
    actor.device = torch.device("cpu")
    actor.is_weight_offloaded = initially_offloaded
    actor.reference_lifecycle = []
    actor.reference_context_entries = 0
    return actor


@pytest.mark.parametrize(
    ("backend", "tau", "initially_offloaded"),
    [
        ("native", 1.0, False),
        ("native", 0.5, False),
        ("native", 0.5, True),
        ("external", 0.5, False),
    ],
)
@pytest.mark.parametrize("micro_batch_size", [2, 8])
def test_nft_shared_reference_loop_matches_full_batch(
    backend: Literal["native", "external"],
    tau: float,
    initially_offloaded: bool,
    micro_batch_size: int,
    nft_cpu_hardware: None,
) -> None:
    """Native and external contexts use one NFT loop with identical batch results."""
    actor = nft_reference_actor(backend, tau, initially_offloaded, micro_batch_size)
    xcur = torch.arange(30, dtype=torch.float64).reshape(5, 2, 3).requires_grad_()
    steps = torch.tensor([0, 1, 2, 3, 0])
    t = torch.tensor([1.0, 0.75, 0.5, 0.25, 1.0], dtype=torch.float64)
    inputs = {
        "nft_xcur": xcur,
        "nft_step_index": steps,
        "observation": {"offset": torch.arange(5, dtype=torch.float64)},
        "tag": "static",
    }
    reference = actor.model if tau >= 1.0 else actor.reference_model
    with torch.no_grad():
        expected = reference(
            forward_type=ForwardType.NFT,
            forward_inputs=inputs,
            nft_inputs={"x_t": xcur, "timesteps": t},
            compute_values=False,
        )["v_theta"]
    reference.batch_sizes.clear()
    reference.forward_states.clear()
    actor.rollout_batch = {"forward_inputs": inputs}
    for _ in range(2):
        actor._precompute_nft_training_inputs()
        velocity = actor.rollout_batch["forward_inputs"]["nft_v"]
        torch.testing.assert_close(velocity, expected)
        assert velocity.device == xcur.device
        assert velocity.dtype == xcur.dtype
        assert velocity.requires_grad is False
        assert velocity.grad_fn is None
        assert actor.is_weight_offloaded is initially_offloaded
    assert reference.batch_sizes == ([2, 2, 1] if micro_batch_size == 2 else [5]) * 2
    expected_training = not (backend == "native" and tau < 1.0)
    assert all(
        state == (False, False, expected_training) for state in reference.forward_states
    )
    if backend == "native" and tau < 1.0:
        assert actor._cached_ref_model is reference
        assert reference.reference_preparations == 1
        assert reference.config.compile_transformer_forward is False
        assert all(
            parameter.requires_grad is False for parameter in reference.parameters()
        )
        assert actor.reference_lifecycle == (
            ["build"]
            if initially_offloaded
            else ["offload", "build", "load", "offload", "load"]
        )
    elif backend == "native":
        assert actor._cached_ref_model is None
        assert actor.reference_lifecycle == []
    else:
        assert actor.reference_context_entries == 2


@pytest.mark.parametrize("failure_stage", ["forward", "concat"])
def test_nft_native_reference_cleanup_keeps_failure_order(
    failure_stage: Literal["forward", "concat"],
    nft_cpu_hardware: None,
) -> None:
    """Native cleanup follows a successful loop and precedes concatenation errors."""
    actor = nft_reference_actor("native", 0.5, False, 2)
    batch_size = 2 if failure_stage == "forward" else 0
    xcur = torch.zeros(batch_size, 2, 3, dtype=torch.float64)
    t = torch.ones(batch_size, dtype=torch.float64)
    inputs = {"observation": {}, "tag": "static"}
    if failure_stage == "forward":
        with pytest.raises(KeyError, match="offset"):
            actor._recompute_v_old(inputs, xcur=xcur, t=t)
        assert actor.is_weight_offloaded is True
        assert actor.reference_lifecycle == ["offload", "build"]
    else:
        with pytest.raises(ValueError, match="non-empty list"):
            actor._recompute_v_old(inputs, xcur=xcur, t=t)
        assert actor.is_weight_offloaded is False
        assert actor.reference_lifecycle == ["offload", "build", "load"]


@pytest.mark.parametrize(
    ("selected_backend", "loongforge_available"),
    [("fsdp", False), ("loongforge", False), ("loongforge", True)],
)
def test_builtin_model_registration_keeps_native_imports_optional(
    selected_backend: str,
    loongforge_available: bool,
) -> None:
    """Fresh processes select builtin backends without an extension module."""
    if loongforge_available:
        pytest.importorskip("loongforge")
    repository = Path(__file__).resolve().parents[2]
    probe = """
import importlib.abc
import json
import sys

from omegaconf import OmegaConf

class MissingLoongForge(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "loongforge" or fullname.startswith("loongforge."):
            raise ModuleNotFoundError("LoongForge is unavailable", name=fullname)
        return None

loongforge_available = sys.argv[2] == "available"
if not loongforge_available:
    sys.meta_path.insert(0, MissingLoongForge())
from rlinf.config import EMBODIED_MODEL, SupportedModel
from rlinf.models import get_model
from rlinf.workers.actor import get_actor_worker
from rlinf.workers.actor.backend import get_embodied_backend

assert SupportedModel("loongforge") in EMBODIED_MODEL
assert get_model(OmegaConf.create({"model_type": "unknown"})) is None
cfg = OmegaConf.create({
    "runner": {"task_type": "embodied"},
    "actor": {"training_backend": sys.argv[1]},
    "algorithm": {"loss_type": "actor"},
})
if sys.argv[1] == "fsdp":
    assert get_embodied_backend("fsdp") is None
    assert get_actor_worker(cfg).__name__ == "FSDPActor"
elif loongforge_available:
    actor = get_actor_worker(cfg)
    assert actor.__name__ == "LoongForgeEmbodiedActor"
    assert actor.__module__ == "rlinf.workers.actor.loongforge_actor_worker"
    backend = get_embodied_backend("loongforge")
    assert backend is not None
    assert get_embodied_backend("loongforge") is backend
else:
    try:
        get_actor_worker(cfg)
    except ModuleNotFoundError as failure:
        assert failure.name.startswith("loongforge")
    else:
        raise AssertionError("Selecting LoongForge must report its missing dependency")
loongforge_loaded = any(name == "loongforge" or name.startswith("loongforge.") for name in sys.modules)
assert loongforge_loaded is loongforge_available
print(json.dumps({"selected_backend": sys.argv[1], "loongforge_loaded": loongforge_loaded}))
"""
    environment = dict(os.environ)
    environment.pop("RLINF_EXT_MODULE", None)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(repository), environment.get("PYTHONPATH", "")]
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            probe,
            selected_backend,
            "available" if loongforge_available else "unavailable",
        ],
        cwd=repository,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert json.loads(completed.stdout.splitlines()[-1]) == {
        "selected_backend": selected_backend,
        "loongforge_loaded": loongforge_available,
    }


def test_builtin_backend_registration_survives_a_fresh_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated builtin lookup restores registration after a process-local reset."""
    pytest.importorskip("loongforge")
    from rlinf.hybrid_engines.loongforge.extension import register

    monkeypatch.setattr(backend_module, "EMBODIED_BACKENDS", {})
    first_backend = get_embodied_backend("loongforge")
    register()
    assert get_embodied_backend("loongforge") is first_backend
    assert first_backend is not None
    assert first_backend.actor_selector.__module__ == (
        "rlinf.hybrid_engines.loongforge.extension"
    )
    monkeypatch.setattr(backend_module, "EMBODIED_BACKENDS", {})
    restored_backend = get_embodied_backend("loongforge")
    assert restored_backend is not None
    assert restored_backend is not first_backend
    assert restored_backend.actor_selector is first_backend.actor_selector
    assert restored_backend.validator is first_backend.validator


@pytest.mark.parametrize(
    ("loss_type", "is_async", "pipeline", "expected_class"),
    [
        ("actor", False, False, "LoongForgeEmbodiedActor"),
        ("actor_critic", False, True, "LoongForgeEmbodiedPipelineActor"),
        ("decoupled_actor_critic", True, False, "LoongForgeAsyncPPOActor"),
        ("embodied_dagger", False, False, "LoongForgeEmbodiedDaggerActor"),
        ("embodied_dagger", True, False, "LoongForgeAsyncDaggerActor"),
        ("embodied_nft", False, False, "LoongForgeEmbodiedNFTActor"),
        ("embodied_sac", False, False, "LoongForgeEmbodiedSACActor"),
        ("embodied_sac", True, False, "LoongForgeAsyncSACActor"),
        ("rlt_ac", False, False, "LoongForgeEmbodiedRLTActor"),
        ("rlt_ac", True, False, "LoongForgeAsyncRLTActor"),
        ("rlt_td3", False, False, "LoongForgeEmbodiedTD3Actor"),
        ("rlt_td3", True, False, "LoongForgeAsyncTD3Actor"),
    ],
)
def test_builtin_selector_uses_static_workers_with_its_own_engine(
    loss_type: str, is_async: bool, pipeline: bool, expected_class: str
) -> None:
    """Algorithm selection never includes the native FSDP model owner."""
    pytest.importorskip("loongforge")
    from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
    from rlinf.hybrid_engines.loongforge.training import LoongForgeActorRuntime

    cfg = OmegaConf.create(
        {
            "runner": {
                "task_type": "embodied",
                "is_async": is_async,
                "use_training_pipeline": pipeline,
            },
            "actor": {"training_backend": "loongforge"},
            "algorithm": {"loss_type": loss_type},
        }
    )
    worker_class = get_actor_worker(cfg)
    assert worker_class.__name__ == expected_class
    assert worker_class.__module__ == "rlinf.workers.actor.loongforge_actor_worker"
    assert issubclass(worker_class, Worker)
    assert issubclass(worker_class, LoongForgeActorRuntime)
    assert not issubclass(worker_class, FSDPModelManager)
    assert type(worker_class) is WorkerMeta


@pytest.mark.parametrize("use_lora", [False, True])
def test_loongforge_actor_checkpoint_restores_host_state_and_next_update(
    tmp_path: Path,
    use_lora: bool,
) -> None:
    """The host restores its metadata and the engine resumes the identical update."""
    pytest.importorskip("loongforge")
    from loongforge.engines.torch.runner import TorchEngine
    from loongforge.training.torch_args import TrainingArgs

    from rlinf.workers.actor.loongforge_actor_worker import LoongForgeEmbodiedActor

    class CheckpointPolicy(PredictionPolicy):
        def __init__(self) -> None:
            super().__init__(1.0)
            self.action_head = nn.Linear(2, 2)

        def default_forward(self, state: torch.Tensor) -> torch.Tensor:
            return self.action_head(state) * self.scale

        def forward(self, state: torch.Tensor) -> torch.Tensor:
            return self.default_forward(state)

    torch.distributed.init_process_group(
        "gloo",
        init_method=(tmp_path / "loongforge-rendezvous").as_uri(),
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=30),
    )
    engine = None
    try:
        engine = TorchEngine(
            TrainingArgs(
                distributed_strategy="ddp",
                dtype="float32",
                lr_base=0.1,
                lr_decay_style="constant",
                use_lora=use_lora,
            ),
            device=torch.device("cpu"),
            rank=0,
            world_size=1,
            timeout=timedelta(seconds=30),
        )
        actor = LoongForgeEmbodiedActor.__new__(LoongForgeEmbodiedActor)
        actor.engine = engine
        actor.cfg = backend_config("loongforge")
        actor.critic_warmup_steps = 0
        actor.version = 7
        actor.policy_model = CheckpointPolicy()
        if use_lora:
            pytest.importorskip("peft")
            from peft import LoraConfig, inject_adapter_in_model

            actor.policy_model = inject_adapter_in_model(
                LoraConfig(r=1, lora_alpha=1, target_modules=["action_head"]),
                actor.policy_model,
            )
        engine.setup(actor.policy_model)
        engine.zero_grad()
        actor.backward(actor.forward_model({"state": torch.ones(2, 2)}).square().mean())
        scheduler_position = actor.lr_scheduler.last_epoch
        _, learning_rates = actor.optimizer_step()
        assert learning_rates == [0.1]
        assert any(
            parameter.grad is not None for parameter in actor.policy_model.parameters()
        )
        assert actor.lr_scheduler.last_epoch == scheduler_position
        actor.step_scheduler()
        actor.save_checkpoint(str(tmp_path / "checkpoint"), step=1)
        engine.zero_grad()
        actor.backward(actor.forward_model({"state": torch.ones(2, 2)}).square().mean())
        actor.optimizer_step()
        actor.step_scheduler()
        expected_weights = {
            name: tensor.clone()
            for name, tensor in actor.get_model_state_dict(False, True).items()
        }
        expected_scheduler_position = actor.lr_scheduler.last_epoch
        actor.version = 99
        actor.critic_warmup_steps = 3
        with torch.no_grad():
            for parameter in actor.policy_model.parameters():
                parameter.add_(10.0)
        actor.load_checkpoint(str(tmp_path / "checkpoint"))
        assert actor.version == 7
        assert actor.critic_warmup_steps == 0
        assert actor.optimizer_steps == 1
        engine.zero_grad()
        actor.backward(actor.forward_model({"state": torch.ones(2, 2)}).square().mean())
        actor.optimizer_step()
        actor.step_scheduler()
        actual_weights = actor.get_model_state_dict(False, True)
        assert actual_weights.keys() == expected_weights.keys()
        for name, expected in expected_weights.items():
            torch.testing.assert_close(actual_weights[name], expected, rtol=0, atol=0)
        assert actor.lr_scheduler.last_epoch == expected_scheduler_position
        assert actor.optimizer_steps == 2
    finally:
        if engine is not None:
            engine.close()
        torch.distributed.destroy_process_group()
