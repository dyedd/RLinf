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

"""Generic bridge uses one registered tree for actor, rollout, and LoRA."""

from __future__ import annotations

import inspect
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from loongforge.models.embodied.rl.interface import (
    ObservationBatch,
    RLCapabilities,
    RLModelConfig,
    SampleResult,
    SupervisedRequest,
    TensorBatch,
)
from loongforge_fixtures import CategoricalPolicy, checkpoint_policy, model_inputs
from omegaconf import OmegaConf
from peft.utils.save_and_load import get_peft_model_state_dict
from safetensors.torch import save_file

from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.models.embodiment.loongforge.action_policy import EnvironmentObservation
from rlinf.models.embodiment.loongforge.policy import LoongForgePolicy, get_model


@pytest.mark.parametrize(
    "selector",
    [
        {"model_type": "loongforge_pi05"},
        {"model_type": "loongforge", "loongforge_model_type": "pi05"},
    ],
)
def test_native_pi05_recipe_loads_weights_before_algorithm_checks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, selector: dict[str, str]
) -> None:
    from loongforge.models.embodied.pi05 import modeling_pi05 as pi05

    from rlinf.models import get_model as build_registered_model
    from rlinf.models.embodiment.loongforge.capabilities import (
        validate_policy_capabilities,
    )

    # Keep the native policy, action projections and checkpoint loader on CPU.
    monkeypatch.setattr(
        pi05, "_get_gemma_config", lambda variant: pi05._GemmaConfig(8, 1, 16, 1, 1, 8)
    )
    monkeypatch.setattr(
        pi05, "PaliGemmaWithExpertModel", lambda *args, **kwargs: torch.nn.Linear(8, 8)
    )
    cfg = OmegaConf.create(
        {
            **selector,
            "model_options": {"action_horizon": 4, "compile_model": False},
            "precision": "fp32",
            "role": "actor",
            "env_type": "libero",
            "device": "cpu",
            "is_lora": False,
            "load_to_device": False,
        }
    )
    precision = torch.get_float32_matmul_precision()
    try:
        actor = build_registered_model(cfg)
        assert isinstance(actor.policy, pi05.PI05Policy)
        assert actor.policy.model.config.chunk_size == 4
        save_file(actor.policy.model.state_dict(), tmp_path / "model.safetensors")
        cfg.model_path = str(tmp_path)
        cfg.role = "rollout"
        rollout = build_registered_model(cfg)
    finally:
        torch.set_float32_matmul_precision(precision)
    assert not rollout.training
    assert not any(parameter.requires_grad for parameter in rollout.parameters())
    torch.testing.assert_close(rollout.state_dict(), actor.state_dict(), rtol=0, atol=0)
    assert actor.rl_capabilities == RLCapabilities()
    with pytest.raises(NotImplementedError, match="sample"):
        rollout.predict_action_batch({})
    with pytest.raises(NotImplementedError, match="replay"):
        actor.default_forward(forward_inputs={})
    with pytest.raises(ValueError, match="sampling and replay"):
        validate_policy_capabilities(
            actor, OmegaConf.create({"algorithm": {"loss_type": "embodied_ppo"}})
        )


@pytest.mark.parametrize("version", ["6", "7"])
@pytest.mark.parametrize("compute_dtype", [torch.float32, torch.bfloat16])
def test_generic_builder_owned_lora_and_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    version: str,
    compute_dtype: torch.dtype,
) -> None:
    _, original_weights = checkpoint_policy(
        monkeypatch, tmp_path / "checkpoint", version=version
    )
    configuration = OmegaConf.create(
        {
            "loongforge_model_type": f"Gr00tN1d{version}",
            "model_path": str(tmp_path / "checkpoint"),
            "role": "actor",
            "device": "cpu",
            "action_dim": 4,
            "num_action_chunks": 3,
            "denoising_steps": 4,
            "embodiment_tag": "libero_panda" if version == "6" else "libero_sim",
            "env_type": "libero",
            "rl_head_config": {"add_value_head": True, "disable_dropout": True},
            "is_lora": True,
            "lora_rank": 2,
            "lora_target_modules": "all-linear",
        }
    )
    actor = get_model(configuration, compute_dtype)
    assert isinstance(actor, LoongForgePolicy)
    assert list(actor.named_children())[0][0] == "policy"
    assert len(list(actor.named_children())) == 1
    assert actor.config.torch_dtype == compute_dtype
    assert actor.preserve_param_dtype
    actor_weights = actor.state_dict()
    for name, tensor in original_weights.items():
        parameter_name = f"policy.model.{name}"
        if parameter_name not in actor_weights:
            module_name, leaf_name = parameter_name.rsplit(".", 1)
            parameter_name = f"{module_name}.base_layer.{leaf_name}"
        torch.testing.assert_close(
            actor_weights[parameter_name], tensor, rtol=0, atol=0
        )
    inputs = model_inputs()
    with torch.no_grad():
        for name, parameter in actor.named_parameters():
            if "lora_B" in name:
                parameter.fill_(0.1)
    with torch.autocast(
        "cpu", dtype=torch.bfloat16, enabled=compute_dtype == torch.bfloat16
    ):
        with torch.no_grad():
            sample = actor(
                ObservationBatch(inputs=inputs, mode="train", compute_values=True)
            )
    with torch.autocast(
        "cpu", dtype=torch.bfloat16, enabled=compute_dtype == torch.bfloat16
    ):
        output = actor(
            forward_inputs=sample.record,
            prev_logprobs=sample.logprobs,
            compute_values=True,
        )
    assert output["values"].dtype == compute_dtype
    torch.testing.assert_close(output["logprobs"], sample.logprobs, rtol=0, atol=0)
    output["logprobs"].mean().backward()
    assert any(
        parameter.grad is not None
        for name, parameter in actor.named_parameters()
        if "lora_A" in name and ".action_head.model." in name
    )
    assert any(
        parameter.requires_grad
        for name, parameter in actor.named_parameters()
        if ".rl_readout.value_head." in name
    )
    adapter_directory = tmp_path / "adapter"
    actor.policy.peft_config["default"].inference_mode = True
    actor.policy.peft_config["default"].save_pretrained(adapter_directory)
    save_file(
        get_peft_model_state_dict(actor.policy),
        str(adapter_directory / "adapter_model.safetensors"),
    )
    rollout_configuration = OmegaConf.merge(
        configuration, {"role": "rollout", "lora_path": str(adapter_directory)}
    )
    rollout = get_model(rollout_configuration, compute_dtype)
    actor_names = dict(actor.named_parameters())
    rollout_names = dict(rollout.named_parameters())
    assert set(actor_names) == set(rollout_names)
    assert actor.config == rollout.config
    assert {name: parameter.dtype for name, parameter in actor_names.items()} == {
        name: parameter.dtype for name, parameter in rollout_names.items()
    }
    assert all(name.startswith("policy.") for name in actor_names)
    assert not any(
        name.startswith("base_model.") or ".base_model.model." in name
        for name in actor_names
    )
    for name in actor_names:
        if "lora_" in name:
            torch.testing.assert_close(
                actor_names[name], rollout_names[name], rtol=0, atol=0
            )
    rollout.load_state_dict(actor.state_dict(), strict=True)
    assert set(rollout.state_dict()) == set(actor.state_dict())
    assert not any(parameter.requires_grad for parameter in rollout.parameters())
    with torch.autocast(
        "cpu", dtype=torch.bfloat16, enabled=compute_dtype == torch.bfloat16
    ):
        rollout_output = rollout(
            forward_inputs=sample.record,
            prev_logprobs=sample.logprobs,
            compute_values=True,
        )
    torch.testing.assert_close(
        output["logprobs"], rollout_output["logprobs"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        output["values"], rollout_output["values"], rtol=0, atol=0
    )
    supervised = actor.prepare_dagger_sft_batch(
        {**inputs, "model_action": sample.actions}
    )
    loss = actor(forward_type=ForwardType.SFT, data=supervised)
    assert loss.ndim == 0
    nft = actor(
        forward_type=ForwardType.NFT,
        forward_inputs=inputs,
        nft_inputs={"x_t": sample.actions, "timesteps": torch.tensor([0.2, 0.5])},
    )
    assert nft["v_theta"].shape == (2, 3, 4)
    resumed_actor = get_model(
        OmegaConf.merge(configuration, {"lora_path": str(adapter_directory)}),
        compute_dtype,
    )
    assert all(
        parameter.requires_grad
        for name, parameter in resumed_actor.named_parameters()
        if "lora_" in name
    )


def test_predict_hook_and_environment_decode_run_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    policy, _ = checkpoint_policy(monkeypatch, tmp_path, version="7")
    bridge = LoongForgePolicy(policy, env_type="libero", role="rollout")
    inputs = model_inputs()
    monkeypatch.setattr(
        policy,
        "prepare_observation",
        lambda observation, mode: ObservationBatch(inputs=inputs, mode=mode),
        raising=False,
    )
    decode_calls: list[torch.Tensor] = []

    def decode_actions(
        actions: torch.Tensor, observation: EnvironmentObservation
    ) -> torch.Tensor:
        decode_calls.append(actions.clone())
        decoded = actions[:, :3, :4].clone()
        decoded[:, :, -1] = torch.tensor([0.25, 0.75])[:, None]
        return decoded

    monkeypatch.setattr(policy, "decode_actions", decode_actions, raising=False)
    root_calls: list[str] = []
    bridge.register_forward_pre_hook(
        lambda module, arguments: root_calls.append("bridge")
    )
    observation = EnvironmentObservation(
        images=[[torch.zeros(8, 8, 3)], [torch.zeros(8, 8, 3)]],
        instructions=["move", "move"],
        state=torch.zeros(2, 5),
    )
    actions, result = bridge.predict_action_batch(
        observation,
        **bridge.predict_action_kwargs(
            mode="train", default_kwargs={"temperature": 0.1}
        ),
    )
    assert root_calls == ["bridge"]
    assert len(decode_calls) == 1
    torch.testing.assert_close(
        actions[:, 0, -1], torch.tensor([1.0, -1.0]), rtol=0, atol=0
    )
    torch.testing.assert_close(
        result["forward_inputs"]["model_action"], decode_calls[0], rtol=0, atol=0
    )
    output = bridge(
        forward_inputs=result["forward_inputs"], prev_logprobs=result["prev_logprobs"]
    )
    torch.testing.assert_close(
        output["logprobs"], result["prev_logprobs"], rtol=0, atol=0
    )


@pytest.mark.parametrize("version", ["6", "7"])
@pytest.mark.parametrize("runtime_override", [False, True])
def test_real_state_processor_and_decode_preserve_model_records(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    version: str,
    runtime_override: bool,
) -> None:
    policy, _ = checkpoint_policy(
        monkeypatch, tmp_path, version=version, real_observation=True
    )
    if runtime_override:
        policy = type(policy).from_rl_config(
            replace(
                policy.rl_model_config,
                model_options={
                    "processor_config": {
                        "use_percentiles": False,
                        "clip_outliers": False,
                        "formalize_language": False,
                        "shortest_image_edge": 10,
                    }
                },
            )
        )
        policy.post_fsdp_wrap(device=torch.device("cpu"), compute_dtype=torch.float32)
    bridge = LoongForgePolicy(policy, env_type="libero", role="rollout")
    observation = EnvironmentObservation(
        images=[[torch.zeros(8, 12, 3)], [torch.zeros(8, 12, 3)]],
        instructions=["Move NOW!", "Move NOW!"],
        state=torch.full((2, 8), 20.0 if runtime_override else 3.0),
    )
    actions, output = bridge.predict_action_batch(observation)
    record = output["forward_inputs"]
    expected_state = 2.5 if runtime_override else 1.0
    torch.testing.assert_close(
        record["state"], torch.full((2, 1, 8), expected_state), rtol=0, atol=0
    )
    assert record["model_action"].shape == (2, 6, 9)
    assert actions.shape == (2, 3, 7)
    decoded = bridge.decode_actions(record["model_action"], observation)
    expected_scale = 8 if runtime_override else 2
    torch.testing.assert_close(
        decoded[:, :, :6],
        record["model_action"][:, :3, :6].clamp(-1, 1) * expected_scale,
        rtol=1e-6,
        atol=1e-6,
    )
    torch.testing.assert_close(actions[:, :, :6], decoded[:, :, :6], rtol=0, atol=0)
    torch.testing.assert_close(
        actions[:, :, -1], torch.sign(1 - 2 * decoded[:, :, -1]), rtol=0, atol=0
    )
    replay = bridge(forward_inputs=record, prev_logprobs=output["prev_logprobs"])
    torch.testing.assert_close(
        replay["logprobs"], output["prev_logprobs"], rtol=0, atol=0
    )
    collator = policy.model.collator if version == "6" else policy.collator
    expected_size = (15, 10) if runtime_override else (18, 12)
    expected_instruction = "Move NOW!" if runtime_override else "move now"
    assert collator.contents[0]["images"][0].size == expected_size
    conversation_content = collator.contents[0]["conversation"][0]["content"]
    text_content = [
        element["text"] for element in conversation_content if element["type"] == "text"
    ]
    assert text_content == [expected_instruction]
    if version == "7":
        assert record["pixel_values"].shape[:2] == (2, 2)


@pytest.mark.parametrize("version", ["6", "7"])
def test_nft_record_matches_forward_and_real_objective(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, version: str
) -> None:
    from rlinf.algorithms.diffusion.nft import build_nft_schedule, compute_nft_loss

    policy, _ = checkpoint_policy(monkeypatch, tmp_path, version=version)
    bridge = LoongForgePolicy(policy, env_type="libero", role="actor")
    sample = bridge(ObservationBatch(inputs=model_inputs(), mode="train"))
    schedule, timesteps = build_nft_schedule(
        sample.record["nft_step_index"], torch.device("cpu"), torch.float32, num_steps=4
    )
    output = bridge(
        forward_type=ForwardType.NFT,
        forward_inputs=sample.record,
        nft_inputs={"x_t": sample.record["nft_xcur"], "timesteps": timesteps},
    )
    torch.testing.assert_close(
        output["v_theta"], sample.record["nft_v"], rtol=0, atol=0
    )
    loss, metrics = compute_nft_loss(
        output["v_theta"],
        sample.record,
        torch.tensor([0.2, 0.8]),
        torch.ones(2, 3, dtype=torch.bool),
        schedule=schedule,
        config=OmegaConf.create(
            {"nft_gather_type": "action_level", "nft_loss_form": "mse"}
        ),
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert policy.model.action_head.action_decoder.layer2.W.grad is not None
    assert metrics


@pytest.mark.parametrize("version", ["6", "7"])
@pytest.mark.parametrize("history_length", [1, 2])
def test_online_lerobot_normalizes_targets_and_keeps_root_sft_hooks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, version: str, history_length: int
) -> None:
    from rlinf.workers.actor.fsdp_dagger_policy_worker import DAggerMethods

    policy, _ = checkpoint_policy(
        monkeypatch,
        tmp_path,
        version=version,
        history_length=history_length,
        real_observation=True,
    )
    bridge = LoongForgePolicy(policy, env_type="libero", role="actor")

    class DAggerPreprocessor(DAggerMethods):
        def __init__(self) -> None:
            self.enable_online_lerobot = True

        def get_policy_model(self) -> LoongForgePolicy:
            return bridge

    actions = torch.ones(2, 4, 7)
    actions[0, :, -1] = -1
    padding = torch.tensor([[False, False, True, True], [False, False, False, False]])
    state = torch.full((2, history_length, 8), 3.0)
    batch = {
        "state": state[:, 0] if history_length == 1 else state,
        "actions": actions,
        "task": ["Move NOW!", "Move NOW!"],
        "actions_is_pad": padding,
    }
    camera = torch.zeros(2, 3, 8, 12)
    if version == "6":
        batch["image"] = torch.stack((camera, camera), dim=1)
    else:
        batch["image-0"] = camera
        batch["image-1"] = camera
    prepared = DAggerPreprocessor()._prepare_sft_batch(batch)
    assert isinstance(prepared, SupervisedRequest)
    assert bridge.supports_lerobot_supervised
    torch.testing.assert_close(
        prepared.inputs["state"], torch.ones_like(state), rtol=0, atol=0
    )
    expected_actions = torch.zeros(2, 6, 9)
    expected_actions[:, :4, :6] = 0.5
    expected_actions[0, :4, 6] = 1
    expected_actions[1, :4, 6] = -1
    expected_actions[:, :4] *= (~padding)[:, :, None]
    expected_mask = torch.zeros_like(expected_actions)
    expected_mask[:, :4, :7] = (~padding)[:, :, None]
    torch.testing.assert_close(
        prepared.inputs["action"], expected_actions, rtol=0, atol=0
    )
    torch.testing.assert_close(
        prepared.inputs["action_mask"], expected_mask, rtol=0, atol=0
    )
    torch.testing.assert_close(batch["actions"], actions, rtol=0, atol=0)
    assert prepared.inputs["action_mask"][1, 3].sum() == 7
    calls: list[str] = []
    bridge.register_forward_pre_hook(lambda module, arguments: calls.append("bridge"))
    policy.register_forward_pre_hook(lambda module, arguments: calls.append("policy"))
    policy.model.register_forward_pre_hook(
        lambda module, arguments: calls.append("model")
    )
    policy.model.action_head.register_forward_pre_hook(
        lambda module, arguments: calls.append("action_head")
    )
    backbone_inputs: list[TensorBatch] = []
    policy.model.backbone.register_forward_pre_hook(
        lambda module, arguments: backbone_inputs.append(dict(arguments[0]))
    )
    loss = bridge(forward_type=ForwardType.SFT, data=prepared)
    assert calls == ["bridge", "policy", "model", "action_head"]
    assert torch.isfinite(loss)
    loss.backward()
    assert policy.model.action_head.action_decoder.layer2.W.grad is not None
    if version == "7":
        assert prepared.inputs["pixel_values"].shape == (2, 2, 3)
        assert backbone_inputs[0]["pixel_values"].shape == (4, 3)
        assert backbone_inputs[0]["image_grid_thw"].shape == (4, 3)
    collator = policy.model.collator if version == "6" else policy.collator
    assert len(collator.contents[0]["images"]) == 2
    padded_request = bridge.prepare_lerobot_sft_batch(
        {
            **batch,
            "actions": actions[:, 0],
            "actions_is_pad": torch.ones(2, dtype=torch.bool),
        }
    )
    assert not padded_request.inputs["action"].any()
    assert not padded_request.inputs["action_mask"].any()
    padded_loss = bridge(forward_type=ForwardType.SFT, data=padded_request)
    torch.testing.assert_close(
        padded_loss, torch.zeros_like(padded_loss), rtol=0, atol=0
    )
    with pytest.raises(ValueError, match="history"):
        bridge.prepare_lerobot_sft_batch(
            {**batch, "state": torch.zeros(2, history_length + 1, 8)}
        )


@pytest.mark.parametrize("version", ["6", "7"])
def test_lerobot_camera_formats_preserve_all_views_in_numeric_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, version: str
) -> None:
    """LeRobot camera representations preserve every view in numeric order."""
    policy, _ = checkpoint_policy(
        monkeypatch, tmp_path, version=version, real_observation=True
    )
    bridge = LoongForgePolicy(policy, env_type="libero", role="actor")
    extra_views = [
        torch.full((2, 3, 8, 12), camera_index / 16) for camera_index in range(11)
    ]
    batch = {
        "state": torch.zeros(2, 8),
        "actions": torch.zeros(2, 4, 7),
        "task": ["Move NOW!", "Move NOW!"],
        "image": torch.zeros(2, 3, 8, 12),
    }
    grouped_views = torch.stack(extra_views, dim=1)
    bridge.prepare_lerobot_sft_batch({**batch, "extra_view_image": grouped_views})
    collator = policy.model.collator if version == "6" else policy.collator
    grouped_images = [sample["images"] for sample in collator.contents]
    indexed_batch = {
        **batch,
        **{
            f"extra_view_image-{camera_index}": extra_views[camera_index]
            for camera_index in reversed(range(len(extra_views)))
        },
    }
    prepared = bridge.prepare_lerobot_sft_batch(indexed_batch)
    assert isinstance(prepared, SupervisedRequest)
    for expected_images, actual_sample in zip(
        grouped_images, collator.contents, strict=True
    ):
        assert len(actual_sample["images"]) == len(extra_views) + 1
        for expected_image, actual_image in zip(
            expected_images, actual_sample["images"], strict=True
        ):
            assert actual_image.size == expected_image.size
            assert actual_image.tobytes() == expected_image.tobytes()
    with pytest.raises(ValueError, match="both grouped and indexed"):
        bridge.prepare_lerobot_sft_batch(
            {
                **batch,
                "extra_view_image": grouped_views,
                "extra_view_image-2": extra_views[2],
            }
        )


@pytest.mark.parametrize("version", ["6", "7"])
def test_rollout_training_step_reaches_model_noise_schedule(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, version: str
) -> None:
    """Rollout step propagation matches sampling at the model's annealed noise level."""
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

    policy, _ = checkpoint_policy(
        monkeypatch, tmp_path, version=version, real_observation=True
    )
    readout = policy.model.action_head.rl_readout
    readout.config = readout.config.model_copy(
        update={"noise_anneal": True, "noise_params": (0.5, 0.1, 10)}
    )
    bridge = LoongForgePolicy(policy, env_type="libero", role="rollout")
    observation = EnvironmentObservation(
        images=[[torch.zeros(8, 12, 3)] for _ in range(2)],
        instructions=["Move NOW!", "Move NOW!"],
        state=torch.zeros(2, 8),
    )
    request = replace(
        bridge.prepare_observation(observation, mode="train"), global_step=7
    )
    torch.manual_seed(43)
    with torch.no_grad():
        expected = policy(request)
    assert isinstance(expected, SampleResult)
    worker = object.__new__(MultiStepRolloutWorker)
    worker.hf_model = bridge
    inspect.unwrap(MultiStepRolloutWorker.set_global_step)(worker, 7)
    assert bridge.global_step == 7
    torch.manual_seed(43)
    _, actual = bridge.predict_action_batch(observation, mode="train")
    torch.testing.assert_close(
        actual["prev_logprobs"], expected.logprobs, rtol=0, atol=0
    )
    torch.testing.assert_close(
        actual["forward_inputs"]["chains"], expected.record["chains"], rtol=0, atol=0
    )


def test_model_registration_needs_no_flow_record_or_adapter(tmp_path: Path) -> None:
    from rlinf.models.embodiment.loongforge.policy import get_model

    bridge = get_model(
        OmegaConf.create(
            {
                "loongforge_model_type": "Categorical",
                "model_path": str(tmp_path),
                "role": "actor",
                "device": "cpu",
                "action_dim": 1,
                "num_action_chunks": 1,
                "denoising_steps": 3,
                "embodiment_tag": "categorical",
                "env_type": "categorical",
            }
        ),
        torch.float32,
    )
    _, output = bridge.predict_action_batch(
        EnvironmentObservation(
            images=[[], []], instructions=["", ""], state=torch.randn(2, 3)
        )
    )
    replay = bridge(
        forward_inputs=output["forward_inputs"], prev_logprobs=output["prev_logprobs"]
    )
    torch.testing.assert_close(
        replay["logprobs"], output["prev_logprobs"], rtol=0, atol=0
    )
    replay["logprobs"].mean().backward()
    assert bridge.policy.projection.weight.grad is not None
    assert bridge.config.num_steps == 3
    assert bridge.config.model_options == {}


def test_supervised_capability_requires_lerobot_owner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from rlinf.models.embodiment.loongforge.policy import LoongForgePolicy

    def supervised_capabilities(self: CategoricalPolicy) -> RLCapabilities:
        return RLCapabilities(sample=True, replay=True, supervised=True)

    monkeypatch.setattr(
        CategoricalPolicy, "rl_capabilities", property(supervised_capabilities)
    )
    policy = CategoricalPolicy(
        RLModelConfig(
            model_type="Categorical",
            checkpoint_path=tmp_path,
            env_action_dim=1,
            output_action_chunks=1,
            embodiment_tag="categorical",
            torch_dtype=torch.float32,
        )
    )
    bridge = LoongForgePolicy(policy, env_type="categorical", role="actor")
    with pytest.raises(NotImplementedError, match="LeRobot"):
        bridge.prepare_lerobot_sft_batch({})


def test_xvla_chunk_ppo_replays_sampled_actions(tmp_path: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import CLIPImageProcessor, PreTrainedTokenizerFast

    from rlinf.algorithms.losses import compute_ppo_actor_critic_loss
    from rlinf.algorithms.utils import preprocess_loss_inputs
    from rlinf.models import get_model as build_registered_model

    tokenizer = Tokenizer(
        models.WordLevel(
            {"<pad>": 0, "<unk>": 1, "move": 2, "left": 3, "right": 4},
            unk_token="<unk>",
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>", pad_token="<pad>"
    ).save_pretrained(tmp_path)
    CLIPImageProcessor(
        size={"shortest_edge": 64}, crop_size={"height": 64, "width": 64}
    ).save_pretrained(tmp_path)
    cfg = OmegaConf.create(
        {
            "model_type": "loongforge_xvla",
            "model_options": {
                "hidden_size": 64,
                "depth": 1,
                "num_heads": 4,
                "enable_torch_compile": False,
                "action_head_attn_use_fa2": False,
                "florence_config": {
                    "projection_dim": 64,
                    "vocab_size": 128,
                    "text_config": {
                        "vocab_size": 128,
                        "d_model": 64,
                        "decoder_attention_heads": 4,
                        "encoder_attention_heads": 4,
                        "encoder_layers": 1,
                        "decoder_layers": 1,
                        "num_hidden_layers": 1,
                        "sdpa_use_fa2": False,
                    },
                    "vision_config": {
                        "dim_embed": [16, 32, 64, 128],
                        "num_heads": [1, 2, 4, 8],
                        "num_groups": [1, 2, 4, 8],
                        "depths": [1, 1, 1, 1],
                        "projection_dim": 64,
                        "window_use_fa2": False,
                    },
                },
            },
            "tokenizer_path": str(tmp_path),
            "device": "cpu",
            "env_type": "libero",
            "role": "actor",
            "precision": "fp32",
            "is_lora": False,
            "load_to_device": False,
            "action_dim": 7,
            "num_action_chunks": 4,
        }
    )
    actor = build_registered_model(cfg)
    cfg.role = "rollout"
    rollout = build_registered_model(cfg)
    rollout.load_state_dict(actor.state_dict())
    assert not any(p.requires_grad for p in rollout.parameters())
    obs = {
        "main_images": torch.randint(256, (2, 64, 64, 3), dtype=torch.uint8),
        "wrist_images": torch.randint(256, (2, 64, 64, 3), dtype=torch.uint8),
        "states": torch.randn(2, 8),
        "task_descriptions": ["move left", "move right"],
    }
    actions, info = rollout.predict_action_batch(obs)
    assert actions.shape == (2, 4, 7)
    assert torch.isfinite(actions).all()

    def replay():
        return actor(
            forward_inputs=info["forward_inputs"],
            prev_logprobs=info["prev_logprobs"],
            compute_values=True,
            compute_entropy=True,
        )

    out = replay()
    torch.testing.assert_close(
        out["logprobs"], info["prev_logprobs"], rtol=0, atol=1e-3
    )
    torch.testing.assert_close(out["values"], info["prev_values"])
    assert torch.isfinite(out["entropy"]).all()
    inputs = preprocess_loss_inputs(
        logprobs=out["logprobs"],
        old_logprobs=info["prev_logprobs"],
        values=out["values"],
        prev_values=info["prev_values"],
        advantages=torch.tensor([1.0, -1.0]),
        returns=torch.tensor([0.8, -0.1]),
        loss_mask=torch.ones(2, dtype=torch.bool),
        logprob_type="chunk_level",
        reward_type="chunk_level",
        single_action_dim=7,
    )
    loss, _ = compute_ppo_actor_critic_loss(
        **inputs,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        value_clip=0.2,
        huber_delta=10.0,
    )
    optimizer = torch.optim.AdamW(actor.parameters(), lr=1e-5)
    loss.backward()
    for name, param in actor.named_parameters():
        if ".action_decoder." in name or ".value_head." in name:
            assert param.grad is not None and torch.isfinite(param.grad).all()
        else:
            assert not param.requires_grad and param.grad is None
    optimizer.step()
    updated = replay()
    assert not torch.equal(updated["logprobs"], out["logprobs"])
    assert not torch.equal(updated["values"], out["values"])
    _, evaluation = rollout.predict_action_batch(obs, mode="eval")
    assert evaluation["prev_logprobs"] is None


def test_loongforge_policy_forwards_rollout_compile_block_types(tmp_path: Path) -> None:
    from loongforge.models.embodied.registry import register_model

    from rlinf.models.embodiment.base_policy import compile_policy_blocks

    class _InnerBlock(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + int(torch.compiler.is_compiling())

    class _OuterBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inner: _InnerBlock = _InnerBlock()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.inner(x + 10 * int(torch.compiler.is_compiling()))

    @register_model("RolloutCompileSplitCategorical")
    class _RolloutCompileSplitPolicy(CategoricalPolicy):
        compile_block_types: tuple[type[torch.nn.Module], ...] = (_InnerBlock,)
        rollout_compile_block_types: tuple[type[torch.nn.Module], ...] = (_OuterBlock,)

        def __init__(self, config: RLModelConfig) -> None:
            super().__init__(config)
            self.outer: _OuterBlock = _OuterBlock()

    cfg = OmegaConf.create(
        {
            "loongforge_model_type": "RolloutCompileSplitCategorical",
            "model_path": str(tmp_path),
            "role": "rollout",
            "device": "cpu",
            "action_dim": 1,
            "num_action_chunks": 1,
            "embodiment_tag": "categorical",
            "env_type": "categorical",
        }
    )
    rollout_bridge = get_model(cfg, torch.float32)
    assert rollout_bridge.compile_block_types == (_InnerBlock,)
    assert rollout_bridge.rollout_compile_block_types == (_OuterBlock,)

    rollout_bridge.enable_torch_compile(mode="default")
    assert "forward" in rollout_bridge.policy.outer.__dict__
    assert "forward" not in rollout_bridge.policy.outer.inner.__dict__
    torch.testing.assert_close(
        rollout_bridge.policy.outer(torch.zeros(2)), torch.full((2,), 11.0)
    )

    actor_cfg = OmegaConf.merge(cfg, {"role": "actor"})
    actor_bridge = get_model(actor_cfg, torch.float32)
    assert compile_policy_blocks(actor_bridge, mode="default", role="actor")
    assert "forward" not in actor_bridge.policy.outer.__dict__
    assert "forward" in actor_bridge.policy.outer.inner.__dict__
    torch.testing.assert_close(
        actor_bridge.policy.outer(torch.zeros(2)), torch.full((2,), 1.0)
    )


def test_build_policy_routes_dreamzero_recipe_to_native_rl_mixin(
    tmp_path: Path,
) -> None:
    from loongforge.models.embodied.rl.interface import RLPolicyMixin

    from rlinf.models.embodiment.loongforge.policy import build_policy

    captured_configs: list[RLModelConfig] = []

    def capture_builder(rl_config: RLModelConfig) -> RLPolicyMixin:
        captured_configs.append(rl_config)
        return CategoricalPolicy(rl_config)

    cfg = OmegaConf.create(
        {
            "model_type": "loongforge_dreamzero_libero_wan22_5b",
            "model_path": str(tmp_path),
            "tokenizer_path": "/custom/umt5",
            "dataset_statistics_path": str(tmp_path / "metadata.json"),
            "role": "actor",
            "device": "cpu",
            "action_dim": 7,
            "num_action_chunks": 4,
            "denoising_steps": 4,
            "embodiment_tag": "libero_sim",
            "env_type": "libero",
            "rl_head_config": {
                "noise_method": "flow_sde",
                "noise_level": 0.5,
                "sigma_shift": 5.0,
                "ignore_last": False,
                "joint_logprob": False,
            },
        }
    )
    bridge = build_policy(cfg, torch.float32, capture_builder)
    assert isinstance(bridge, LoongForgePolicy)
    assert len(captured_configs) == 1
    rl_config = captured_configs[0]
    assert rl_config.model_type == "dreamzero"
    assert rl_config.tokenizer_path == "/custom/umt5"
    assert rl_config.dataset_statistics_path == str(tmp_path / "metadata.json")
    assert rl_config.recipe_path is not None
    assert rl_config.recipe_path.endswith("dreamzero_libero_wan22_5b.yaml")


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("missing", "dataset_statistics_path"),
        ("wrong_embodiment", "observation.state and embodiment 1"),
        ("missing_quantile", "action and embodiment 1"),
        ("different_widths", "matching nonempty"),
        ("stationary", "action_dim=16"),
        ("body_moving", "action_dim=20"),
        ("robot_moving", "action_dim=20"),
        ("broadcast_scalar", "32 finite entries"),
        ("nonfinite", "20 finite entries"),
        ("inverted_quantiles", "normalization range"),
    ],
)
def test_giga_brain_action_policy_rejects_invalid_statistics_before_loading_weights(
    tmp_path: Path, case: str, error: str
) -> None:
    from loongforge.models.embodied.registry import resolve_model_recipe

    from rlinf.models.embodiment.loongforge.action_policy import build_action_policy

    path = tmp_path / "stats.json"
    state = {"q01": [-1.0] * 32, "q99": [1.0] * 32}
    action = {"q01": [-1.0] * 32, "q99": [1.0] * 32}
    if case == "missing_quantile":
        del action["q99"]
    if case == "different_widths":
        action["q01"] = [-1.0] * 20
    if case == "broadcast_scalar":
        action = {"q01": [-1.0], "q99": [1.0]}
    if case == "nonfinite":
        state["q01"][0] = float("nan")
    if case == "inverted_quantiles":
        action["q99"][0] = -2.0
    embodiment = "0" if case == "wrong_embodiment" else "1"
    fields = {"observation.state": {embodiment: state}, "action": {embodiment: action}}
    path.write_text(json.dumps({"norm_stats": fields}), encoding="utf-8")

    with pytest.raises(ValueError, match=error):
        build_action_policy(
            resolve_model_recipe("giga_brain07"),
            checkpoint=tmp_path,
            tokenizer=None,
            statistics=None if case == "missing" else str(path),
            model_options={"is_" + case: True}
            if case in ("body_moving", "robot_moving")
            else {},
            readout_options={},
            action_dim=22,
            chunks=4,
            device=torch.device("cpu"),
            dtype=torch.float32,
            env_type="agibot",
            denoising_steps=None,
        )


@pytest.mark.parametrize("version", ["6", "7"])
def test_host_validates_previous_logprobs_shape_and_dtype(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, version: str
) -> None:
    policy, _ = checkpoint_policy(monkeypatch, tmp_path, version=version)
    bridge = LoongForgePolicy(policy, env_type="libero", role="actor")
    sample = bridge(ObservationBatch(inputs=model_inputs(), mode="train"))
    assert sample.logprobs is not None
    replayed = bridge.default_forward(
        forward_inputs=sample.record,
        prev_logprobs=sample.logprobs.to(dtype=torch.bfloat16),
    )
    assert replayed["prev_logprobs"] is not None
    assert replayed["prev_logprobs"].dtype == torch.float32
    torch.testing.assert_close(
        replayed["prev_logprobs"],
        sample.logprobs.to(dtype=torch.bfloat16).float(),
        rtol=0,
        atol=0,
    )
    with pytest.raises(ValueError, match="previous_logprobs"):
        bridge.default_forward(
            forward_inputs=sample.record,
            prev_logprobs=torch.zeros(2, 1, 4),
        )


def test_build_policy_extracts_action_noise_and_dreamzero_env_resources(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from loongforge.models.embodied.rl.interface import RLPolicyMixin

    from rlinf.models.embodiment.loongforge.policy import build_policy

    captured_configs: list[RLModelConfig] = []

    def capture_builder(rl_config: RLModelConfig) -> RLPolicyMixin:
        captured_configs.append(rl_config)
        return CategoricalPolicy(rl_config)

    monkeypatch.setenv("WAN22_CKPT_DIR", "/env/wan22")
    monkeypatch.setenv("WAN21_CKPT_DIR", "/env/wan21")
    monkeypatch.delenv("TOKENIZER_PATH", raising=False)
    cfg = OmegaConf.create(
        {
            "loongforge_model_type": "dreamzero",
            "model_path": str(tmp_path),
            "role": "actor",
            "device": "cpu",
            "action_dim": 7,
            "num_action_chunks": 4,
            "denoising_steps": 4,
            "embodiment_tag": "libero_sim",
            "env_type": "libero",
            "rl_head_config": {
                "noise_method": "flow_sde",
                "noise_level": 0.5,
                "action_noise_scale": 0.05,
            },
        }
    )
    bridge = build_policy(cfg, torch.float32, capture_builder)
    assert bridge.action_noise_scale == pytest.approx(0.05)
    rl_config = captured_configs[0]
    assert "action_noise_scale" not in rl_config.readout_options
    assert rl_config.recipe_path is not None
    assert rl_config.recipe_path.endswith("dreamzero_libero_wan22_5b.yaml")
    assert rl_config.tokenizer_path == "/env/wan22/google/umt5-xxl"
    assert (
        rl_config.model_options["text_encoder_pretrained_path"]
        == "/env/wan22/models_t5_umt5-xxl-enc-bf16.pth"
    )
    assert rl_config.model_options["vae_pretrained_path"] == "/env/wan22/Wan2.2_VAE.pth"
    assert (
        rl_config.model_options["image_encoder_pretrained_path"]
        == "/env/wan21/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"
    )

    bad_cfg = OmegaConf.merge(cfg, {"rl_head_config": {"action_noise_scale": -0.1}})
    with pytest.raises(ValueError, match="action_noise_scale"):
        build_policy(bad_cfg, torch.float32, capture_builder)
