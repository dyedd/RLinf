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

"""Small real action networks with the external VL loader replaced."""

from __future__ import annotations

import importlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import TypedDict

import pytest
import torch
from loongforge.models.embodied.gr00t_n1_6.model_configuration_gr00t_n1_6 import (
    GrootN1d6ModelConfig,
)
from loongforge.models.embodied.gr00t_n1_6.modeling_gr00t_n1_6 import GrootN1d6Policy
from loongforge.models.embodied.gr00t_n1_7.model_configuration_gr00t_n1_7 import (
    GrootN1d7Config,
)
from loongforge.models.embodied.gr00t_n1_7.modeling_gr00t_n1_7 import GrootN1d7Policy
from loongforge.models.embodied.gr00t_rl_config import Gr00tProcessingConfig
from loongforge.models.embodied.registry import register_model
from loongforge.models.embodied.rl_interface import (
    EnvironmentObservation,
    NFTRequest,
    ObservationBatch,
    PolicyMode,
    ReplayRequest,
    ReplayResult,
    RLCapabilities,
    RLModelConfig,
    RLPolicyMixin,
    SampleResult,
    SupervisedRequest,
    TensorBatch,
)
from PIL import Image
from safetensors.torch import save_file
from torch import nn
from transformers.feature_extraction_utils import BatchFeature


class VisualContent(TypedDict):
    text: None
    images: list[Image.Image]
    conversation: list[dict[str, str | list[dict[str, str | Image.Image]]]]


class CollatorSample(TypedDict):
    vlm_content: VisualContent


class TinyVLCollator:
    def __init__(
        self,
        *,
        model_name: str,
        model_type: str,
        transformers_loading_kwargs: dict[str, bool],
        vlm_tokenizer_path: str | None = None,
    ) -> None:
        self.contents: list[VisualContent] = []

    def __call__(self, batch: list[CollatorSample]) -> dict[str, TensorBatch]:
        self.contents = [sample["vlm_content"] for sample in batch]
        return {
            "inputs": {
                "input_ids": torch.tensor([[1, 2, 3]]).expand(len(batch), -1),
                "attention_mask": torch.ones(len(batch), 3, dtype=torch.long),
                "pixel_values": torch.ones(len(batch) * 2, 3),
                "image_grid_thw": torch.ones(len(batch) * 2, 3, dtype=torch.long),
            }
        }


class TinyBackbone(nn.Module):
    def __init__(
        self,
        *,
        model_name: str,
        tune_llm: bool,
        tune_visual: bool,
        select_layer: int,
        reproject_vision: bool,
        use_flash_attention: bool,
        load_bf16: bool,
        tune_top_llm_layers: int,
        trainable_params_fp32: bool,
        transformers_loading_kwargs: dict[str, bool],
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(16, 8)
        self.projection = nn.Linear(8, 8)

    def prepare_input(self, inputs: TensorBatch) -> BatchFeature:
        return BatchFeature(
            data={
                name: inputs[name]
                for name in (
                    "input_ids",
                    "attention_mask",
                    "pixel_values",
                    "image_grid_thw",
                )
                if name in inputs
            }
        )

    def forward(self, inputs: BatchFeature) -> BatchFeature:
        features = self.projection(self.embedding(inputs.input_ids))
        return BatchFeature(
            data={
                "backbone_features": features,
                "backbone_attention_mask": inputs.attention_mask,
                "image_mask": torch.zeros_like(inputs.attention_mask, dtype=torch.bool),
            }
        )


def small_model_config(
    version: str, *, history_length: int = 1, frozen_vl: bool = False
) -> GrootN1d6ModelConfig | GrootN1d7Config:
    if version == "6":
        configuration_class = GrootN1d6ModelConfig
    else:
        configuration_class = GrootN1d7Config
    options = {
        "hidden_size": 8,
        "input_embedding_dim": 8,
        "backbone_embedding_dim": 8,
        "max_state_dim": 5,
        "max_action_dim": 9,
        "action_horizon": 6,
        "state_history_length": history_length,
        "max_num_embodiments": 2,
        "max_seq_len": 12,
        "num_inference_timesteps": 4,
        "use_alternate_vl_dit": False,
        "use_flash_attention": False,
        "load_bf16": False,
        "use_bf16": False,
        "tune_vlln": not frozen_vl,
        "diffusion_model_cfg": {
            "num_layers": 2,
            "num_attention_heads": 2,
            "attention_head_dim": 4,
            "output_dim": 8,
            "dropout": 0.2,
            "final_dropout": True,
            "norm_type": "ada_norm",
        },
    }
    if version == "7":
        options["vl_self_attention_cfg"] = {
            "num_layers": 1,
            "num_attention_heads": 2,
            "attention_head_dim": 4,
            "dropout": 0.2,
            "final_dropout": True,
        }
    return configuration_class(**options)


def model_inputs(*, history_length: int = 1, batch_size: int = 2) -> TensorBatch:
    return {
        "input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]])[:batch_size],
        "attention_mask": torch.ones(batch_size, 3, dtype=torch.long),
        "state": torch.randn(batch_size, history_length, 5),
        "embodiment_id": torch.arange(batch_size, dtype=torch.long),
    }


def checkpoint_policy(
    monkeypatch: pytest.MonkeyPatch,
    directory: Path,
    *,
    version: str,
    joint_logprob: bool = False,
    history_length: int = 1,
    add_value_head: bool = True,
    disable_dropout: bool = True,
    frozen_vl: bool = False,
    dtype: torch.dtype = torch.float32,
    real_observation: bool = False,
) -> tuple[GrootN1d6Policy | GrootN1d7Policy, TensorBatch]:
    module = importlib.import_module(
        f"loongforge.models.embodied.gr00t_n1_{version}.modeling_gr00t_n1_{version}"
    )
    if version == "6":
        monkeypatch.setattr(module, "get_backbone_cls", lambda config: TinyBackbone)
    else:
        monkeypatch.setattr(module, "Qwen3Backbone", TinyBackbone)
    policy_class = getattr(module, f"GrootN1d{version}Policy")
    configuration = small_model_config(
        version, history_length=history_length, frozen_vl=frozen_vl
    )
    embodiment_tag = "libero_panda" if version == "6" else "libero_sim"
    if real_observation:
        configuration = replace(
            configuration,
            max_state_dim=8,
            max_num_embodiments=3,
            processor_config=Gr00tProcessingConfig(
                use_percentiles=False, formalize_language=False
            ),
        )
        monkeypatch.setattr(module, f"Gr00tN1d{version}DataCollator", TinyVLCollator)
    original = policy_class(configuration)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(asdict(configuration)))
    original_weights = {
        name.removeprefix("model."): tensor.clone()
        for name, tensor in original.state_dict().items()
    }
    save_file(original_weights, str(directory / "model.safetensors"))
    if real_observation:
        statistics = {embodiment_tag: {}}
        for modality in ("state", "action"):
            statistics[embodiment_tag][modality] = {}
            for name, metadata in module.EMBODIMENT_STAT_CONFIGS[embodiment_tag][
                "modality_meta"
            ][modality].items():
                width = metadata["end"] - metadata["start"]
                statistics[embodiment_tag][modality][name] = {
                    "min": [-8.0] * width,
                    "max": [8.0] * width,
                    "q01": [-2.0] * width,
                    "q99": [2.0] * width,
                    "mean": [0.0] * width,
                    "std": [1.0] * width,
                }
            if modality == "action":
                statistics[embodiment_tag][modality]["gripper"] = {
                    "min": [0.0],
                    "max": [1.0],
                    "q01": [0.1],
                    "q99": [0.9],
                    "mean": [0.5],
                    "std": [0.1],
                }
        processor_directory = directory if version == "6" else directory / "processor"
        processor_directory.mkdir(exist_ok=True)
        (processor_directory / "statistics.json").write_text(json.dumps(statistics))
        (processor_directory / "processor_config.json").write_text(
            json.dumps(
                {
                    "processor_kwargs": {
                        "use_percentiles": True,
                        "clip_outliers": True,
                        "use_relative_action": False,
                        "formalize_language": True,
                        "shortest_image_edge": 12,
                        "crop_fraction": 1.0,
                        "letter_box_transform": False,
                    }
                }
            )
        )
    else:
        monkeypatch.setattr(
            policy_class, "configure_rl_observation", lambda self, config: None
        )
    policy = policy_class.from_rl_config(
        RLModelConfig(
            model_type=configuration.model_type,
            checkpoint_path=directory,
            model_options={"tune_top_llm_layers": 0},
            readout_options={
                "joint_logprob": joint_logprob,
                "add_value_head": add_value_head,
                "disable_dropout": disable_dropout,
            },
            env_action_dim=7 if real_observation else 4,
            output_action_chunks=3,
            embodiment_tag=embodiment_tag,
            torch_dtype=dtype,
        )
    )
    policy.post_fsdp_wrap(device=torch.device("cpu"), compute_dtype=dtype)
    return policy, original_weights


@register_model("Categorical")
class CategoricalPolicy(RLPolicyMixin):
    def __init__(self, config: RLModelConfig) -> None:
        super().__init__()
        self.rl_model_config = config
        self.projection = nn.Linear(3, 2)

    @classmethod
    def from_rl_config(cls, config: RLModelConfig) -> CategoricalPolicy:
        return cls(config)

    @property
    def rl_capabilities(self) -> RLCapabilities:
        return RLCapabilities(sample=True, replay=True)

    def prepare_observation(
        self, observation: EnvironmentObservation, *, mode: PolicyMode
    ) -> ObservationBatch:
        return ObservationBatch(inputs={"state": observation.state}, mode=mode)

    def decode_actions(
        self, actions: torch.Tensor, observation: EnvironmentObservation
    ) -> torch.Tensor:
        return actions.float()

    def forward(
        self, request: ObservationBatch | ReplayRequest | SupervisedRequest | NFTRequest
    ) -> SampleResult | ReplayResult:
        distribution = torch.distributions.Categorical(
            logits=self.projection(request.inputs["state"])
        )
        if isinstance(request, ObservationBatch):
            tokens = distribution.sample()
            return SampleResult(
                actions=tokens[:, None, None],
                record={**request.inputs, "sampled_tokens": tokens},
                logprobs=distribution.log_prob(tokens)[:, None, None],
                values=None,
            )
        if not isinstance(request, ReplayRequest):
            raise NotImplementedError
        return ReplayResult(
            logprobs=distribution.log_prob(request.inputs["sampled_tokens"])[
                :, None, None
            ],
            previous_logprobs=request.previous_logprobs,
            values=None,
        )
