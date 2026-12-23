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

"""Host-owned observation types and generic action-projection PPO policy."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, fields
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeAlias

import numpy as np
import torch
from loongforge.models.catalog import EmbodiedModelFamilies as Family
from loongforge.models.catalog import ModelSpec, get_config_path
from loongforge.models.embodied.rl.interface import (
    ObservationBatch,
    PolicyMode,
    ReplayRequest,
    ReplayResult,
    RLCapabilities,
    RLPolicyMixin,
    SampleResult,
    TensorBatch,
)
from loongforge.models.embodied.rl.readout import gaussian_logprobs
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict, Field, JsonValue
from torch import nn

if TYPE_CHECKING:
    from loongforge.data.embodied.dreamzero.transforms.data_configuration_dreamzero import (
        DreamZeroDataConfig,
    )
    from loongforge.evaluation.embodied.factories.dreamzero_factory import (
        DreamZeroEvalConfig,
    )
    from loongforge.evaluation.embodied.servers.eval_server_config import EvalServerArgs
    from loongforge.models.embodied.giga_brain07.model_configuration_giga_brain07 import (
        GigaBrain07ModelConfig,
    )
    from loongforge.models.embodied.wall_oss_0_5.model_configuration_wall_oss_0_5 import (
        WallOss05ModelConfig,
    )

PolicyRole: TypeAlias = Literal["actor", "rollout", "reference", "expert"]

__all__ = [
    "PolicyRole",
    "EnvironmentObservation",
    "LeRobotSupervisedBatch",
    "ActionHeadConfig",
    "ActionPolicy",
    "build_action_policy",
]


@dataclass(kw_only=True, frozen=True)
class EnvironmentObservation:
    images: list[list[torch.Tensor]]
    """Ordered camera views per environment, with each view in HWC or CHW layout."""
    instructions: list[str]
    """One language instruction per environment."""
    state: torch.Tensor
    """Environment proprioception with a leading environment batch axis."""


@dataclass(kw_only=True, frozen=True)
class LeRobotSupervisedBatch:
    observation: EnvironmentObservation
    """Raw environment camera views, instructions, and proprioception."""
    actions: torch.Tensor
    """Target environment actions with a leading environment batch axis."""
    actions_is_pad: torch.Tensor | None = None
    """Optional padding mask for target action timesteps."""


class ActionHeadConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    noise_level: float = Field(default=0.1, gt=0)
    add_value_head: bool = True


class ActionPolicy(RLPolicyMixin):
    """Wrap a frozen LoongForge predictor with a trainable action projection head."""

    preserve_param_dtype: bool = True
    chunk_only: bool = True

    def __init__(
        self,
        model: nn.Module,
        predict: Callable[[EnvironmentObservation], torch.Tensor],
        *,
        projection: str,
        feature_size: int,
        sampled_action_dim: int | None,
        action_dim: int,
        chunks: int,
        config: ActionHeadConfig,
        batched: bool,
        dtype: torch.dtype | None,
    ) -> None:
        super().__init__()
        self.model: nn.Module = model.requires_grad_(False).eval()
        self.predict: Callable[[EnvironmentObservation], torch.Tensor] = predict
        self.batched: bool = batched
        self.dtype: torch.dtype | None = dtype
        self.projection: str = projection
        head = self.model.get_submodule(projection)
        # CPU actors and GPU rollouts must keep identical biases after weight sync.
        if dtype == torch.bfloat16:
            head.float()
        head.requires_grad_(True)
        self.sampled_action_dim: int | None = sampled_action_dim
        self.action_dim: int = action_dim
        self.chunks: int = chunks
        self.noise_level: float = config.noise_level
        self.value_head: nn.Sequential | None = (
            nn.Sequential(nn.Linear(feature_size, 256), nn.SiLU(), nn.Linear(256, 1))
            if config.add_value_head
            else None
        )

    @property
    def preserve_forward_input_dtype(self) -> bool:
        return True

    @property
    def rl_capabilities(self) -> RLCapabilities:
        return RLCapabilities(
            sample=True,
            replay=True,
            values=self.value_head is not None,
            entropy=True,
        )

    def train(self, mode: bool = True) -> ActionPolicy:
        super().train(mode)
        self.model.eval()
        return self

    def decode_actions(
        self, actions: torch.Tensor, observation: EnvironmentObservation
    ) -> torch.Tensor:
        del observation
        return actions

    def _autocast(self, projection: nn.Module) -> torch.autocast:
        device = next(projection.parameters()).device.type
        return torch.autocast(
            device,
            dtype=self.dtype,
            enabled=device == "cuda" and self.dtype == torch.bfloat16,
        )

    def _project(
        self,
        project: Callable[..., torch.Tensor],
        features: torch.Tensor,
        domains: torch.Tensor | None,
    ) -> torch.Tensor:
        # Keep GEMM shapes independent of rollout batch size and PPO sample order.
        outputs: list[torch.Tensor] = []
        for index in range(features.shape[0]):
            key = slice(index, index + 1) if self.batched else index
            args = () if domains is None else (domains[key],)
            outputs.append(project(features[key], *args))
        return torch.cat(outputs) if self.batched else torch.stack(outputs)

    @torch.no_grad()
    def prepare_observation(
        self, observation: EnvironmentObservation, *, mode: PolicyMode
    ) -> ObservationBatch:
        batch = len(observation.instructions)
        if (
            not batch
            or len(observation.images) != batch
            or observation.state.shape[0] != batch
        ):
            raise ValueError(
                "Expected one image group, instruction and state per environment"
            )
        traces: list[TensorBatch] = []

        # Each draw enters the native sampler before the next denoising step.
        def sample_projection(
            module: nn.Module,
            inputs: tuple[torch.Tensor, ...],
            kwargs: TensorBatch,
            mean: torch.Tensor,
        ) -> torch.Tensor:
            features, *condition = inputs
            condition.extend(kwargs.values())
            if len(condition) > 1:
                raise ValueError(
                    "Expected at most one domain selector for the action projection"
                )
            if mode == "eval":
                if not traces:
                    traces.append({"features": features.detach()})
                return mean
            if self.batched and batch > 1:
                # Call forward directly to avoid re-entering this sampling hook.
                mean = self._project(
                    module.forward, features, condition[0] if condition else None
                )
            # Padded dimensions masked by the sampler do not contribute to the PPO density.
            center = mean[..., : self.sampled_action_dim].float()
            draw = center + torch.randn_like(center) * self.noise_level
            trace = {"features": features.detach(), "draws": draw, "means": center}
            if condition:
                trace["domains"] = condition[0]
            traces.append(trace)
            if draw.shape[-1] != mean.shape[-1]:
                return torch.nn.functional.pad(
                    draw.to(mean.dtype), (0, mean.shape[-1] - draw.shape[-1])
                )
            return draw.to(mean.dtype, copy=True)

        projection = self.model.get_submodule(self.projection)

        def run(obs: EnvironmentObservation) -> TensorBatch:
            traces.clear()
            actions = self.predict(obs)
            if not traces:
                raise RuntimeError(f"Sampler did not call {self.projection}")
            record: TensorBatch = {}
            for key in traces[0]:
                steps = torch.stack(
                    [step[key] for step in traces], dim=1 if self.batched else 0
                )
                record[key] = steps if self.batched else steps.unsqueeze(0)
            record["actions"] = actions.to(record["features"].device)
            return record

        with (
            self._autocast(projection),
            projection.register_forward_hook(sample_projection, with_kwargs=True),
        ):
            if self.batched:
                record = run(observation)
            else:
                rows = [
                    run(
                        EnvironmentObservation(
                            images=[views],
                            instructions=[text],
                            state=state.unsqueeze(0),
                        )
                    )
                    for views, text, state in zip(
                        observation.images,
                        observation.instructions,
                        observation.state,
                        strict=True,
                    )
                ]
                record = {key: torch.cat([row[key] for row in rows]) for key in rows[0]}
        actions = record["actions"]
        if (
            actions.ndim != 3
            or actions.shape[0] != batch
            or actions.shape[1] < self.chunks
            or actions.shape[2] < self.action_dim
        ):
            raise ValueError(
                f"Expected at least [{batch}, {self.chunks}, {self.action_dim}] actions, "
                f"got {actions.shape}"
            )
        record["actions"] = actions[:, : self.chunks, : self.action_dim]
        return ObservationBatch(
            inputs=record, mode=mode, compute_values=self.value_head is not None
        )

    def forward(
        self, request: ObservationBatch | ReplayRequest
    ) -> SampleResult | ReplayResult:
        inputs = request.inputs
        features = inputs["features"]
        values = None
        if request.compute_values:
            if self.value_head is None:
                raise ValueError("Value prediction requires add_value_head")
            first = features[:, 0].reshape(features.shape[0], -1, features.shape[-1])
            with torch.autocast(features.device.type, enabled=False):
                pooled = (
                    first.float().mean(1).to(next(self.value_head.parameters()).dtype)
                )
                values = torch.cat(
                    [self.value_head(row) for row in pooled.split(1)]
                ).float()

        sampling = isinstance(request, ObservationBatch)
        logprobs = None
        compute_logprobs = (
            request.mode == "train" if sampling else request.compute_logprobs
        )
        if compute_logprobs:
            draws = inputs["draws"]
            if sampling:
                means = inputs["means"]
            else:
                projection = self.model.get_submodule(self.projection)
                domains = inputs.get("domains")
                selectors = domains.flatten(0, 1) if domains is not None else None
                with self._autocast(projection):
                    projected = self._project(
                        projection, features.flatten(0, 1), selectors
                    )
                    means = (
                        projected[..., : self.sampled_action_dim]
                        .float()
                        .reshape_as(draws)
                    )
            # RLinf sums the joint density of the entire latent trajectory per chunk.
            logprobs = gaussian_logprobs(
                draws, means, draws.new_tensor(self.noise_level)
            )
            # A different batch size can change the reduction order for long trajectories.
            logprobs = (
                logprobs.flatten(1).sum(1, dtype=torch.float64).float().view(-1, 1, 1)
            )
        if sampling:
            record = (
                {
                    key: inputs[key]
                    for key in ("features", "domains", "draws")
                    if key in inputs
                }
                if compute_logprobs
                else {}
            )
            return SampleResult(
                actions=inputs["actions"],
                record=record,
                logprobs=logprobs,
                values=values,
            )

        entropy = None
        if request.compute_entropy:
            count = inputs["draws"][0].numel()
            entropy = features.new_full(
                (features.shape[0], 1, 1),
                count
                * (math.log(self.noise_level) + 0.5 * math.log(2 * math.pi * math.e)),
                dtype=torch.float32,
            )
        return ReplayResult(logprobs=logprobs, values=values, entropy=entropy)


_PROJECTIONS: dict[str, str] = {
    Family.PI05: "model.action_out_proj",
    Family.VLDA: "model.action_out_proj",
    Family.XVLA: "model.transformer.action_decoder",
    Family.FASTWAM: "core.action_expert.head",
    Family.LINGBOT_VA: "transformer.action_proj_out",
    Family.LINGBOT_VLA_V2: "model.action_out_proj",
    Family.COSMOS3: "net.llm2action",
    Family.DREAMZERO: "action_head.model.action_decoder",
    Family.GIGA_BRAIN07: "action_out_proj",
    Family.WALL_OSS_0_5: "model.action_preprocessor.action_proj_back",
    Family.VPP2: "action_expert.head",
}


class _DreamZeroJointActions:
    """Adapt DreamZero yam/oxe_droid joint-control observations through data transforms."""

    def __init__(
        self,
        config: DreamZeroEvalConfig,
        data: DreamZeroDataConfig,
        tokenizer: str,
        statistics: str,
    ) -> None:
        from loongforge.data.embodied.dreamzero.builder import (
            build_dreamzero_transforms,
        )
        from loongforge.data.embodied.dreamzero.dataset.modality_configs import (
            EMBODIMENT_BUILDERS,
        )
        from loongforge.data.embodied.dreamzero.schema import DatasetMetadata
        from loongforge.models.embodied.dreamzero.precomputed_cache import (
            DreamZeroPrecomputedCacheConfig,
        )

        if not statistics or not tokenizer:
            raise ValueError(
                "DreamZero joint control requires dataset_statistics_path and tokenizer_path"
            )
        tag = data.embodiment_tag
        metadata = DatasetMetadata.model_validate(
            json.loads(Path(statistics).read_text())[tag]
        )
        modalities = EMBODIMENT_BUILDERS[tag](
            num_video_frames=1,
            action_horizon=config.action_horizon,
            state_horizon=1,
            max_chunk_size=1,
        )
        self.video: list[str] = modalities["video"].modality_keys
        self.language: str = modalities["language"].modality_keys[0]
        self.state: list[str] = modalities["state"].modality_keys
        self.action: list[str] = modalities["action"].modality_keys
        self.widths: list[int] = [
            metadata.modalities.state[key.removeprefix("state.")].shape[0]
            for key in self.state
        ]
        self.relative: set[str] = (
            set(data.relative_action_keys or ()) if data.relative_action else set()
        )
        self.transforms = build_dreamzero_transforms(
            modality_configs=modalities,
            image_height=data.image_height,
            image_width=data.image_width,
            crop_scale=data.crop_scale,
            enable_color_jitter=False,
            max_state_dim=config.max_state_dim,
            max_action_dim=config.max_action_dim,
            state_horizon=1,
            action_horizon=config.action_horizon,
            max_text_length=config.text_len,
            tokenizer_path=tokenizer,
            precomputed_cache_config=DreamZeroPrecomputedCacheConfig(),
        )
        self.transforms.set_metadata(metadata)
        self.transforms.eval()

    def encode(self, observation: EnvironmentObservation) -> dict[str, object]:
        sample: dict[str, object] = {
            key: image.cpu().numpy()[None]
            for key, image in zip(self.video, observation.images[0], strict=True)
        }
        state = observation.state.cpu().float().split(self.widths, dim=-1)
        sample.update(
            {
                key: value.numpy()[None]
                for key, value in zip(self.state, state, strict=True)
            }
        )
        sample[self.language] = [observation.instructions]
        return self.transforms.apply(sample)

    def decode(
        self, actions: torch.Tensor, observation: EnvironmentObservation
    ) -> torch.Tensor:
        decoded = self.transforms.unapply({"action": actions.detach().float().cpu()})
        state = observation.state.cpu().float().split(self.widths, dim=-1)
        parts: list[torch.Tensor] = []
        for key, anchor in zip(self.action, state, strict=True):
            part = torch.as_tensor(np.asarray(decoded[key]), dtype=torch.float32)
            if key.removeprefix("action.") in self.relative:
                part = part + anchor[:, None]
            parts.append(part)
        return torch.cat(parts, dim=-1)


def _build_dreamzero_joint_predictor(
    config: DreamZeroEvalConfig, args: EvalServerArgs, data: DictConfig
) -> tuple[nn.Module, Callable[[EnvironmentObservation], torch.Tensor], bool]:
    from loongforge.data.embodied.dreamzero.transforms.data_configuration_dreamzero import (
        DreamZeroDataConfig,
    )
    from loongforge.models.embodied.registry import build_model

    data_config = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(DreamZeroDataConfig), data)
    )
    transform = _DreamZeroJointActions(
        config, data_config, args.tokenizer_path, args.dataset_statistics_path
    )
    if args.ckpt_path:
        config.dit_init_checkpoint_path = args.ckpt_path
        config.action_state_init_checkpoint_path = args.ckpt_path
    model = build_model(config).to(args.device).eval()
    if args.use_bf16:
        model.to(dtype=torch.bfloat16)

    def predict(observation: EnvironmentObservation) -> torch.Tensor:
        model.reset()
        inputs = transform.encode(observation)
        actions = model.predict_action_chunk(inputs)
        return transform.decode(actions, observation)

    return model, predict, False


def _build_giga_brain_predictor(
    config: GigaBrain07ModelConfig,
    recipe: DictConfig,
    args: EvalServerArgs,
    action_dim: int,
    denoising_steps: int | None,
) -> tuple[nn.Module, Callable[[EnvironmentObservation], torch.Tensor], int | None]:
    from loongforge.data.embodied.giga_brain07.transforms.data_configuration_giga_brain07 import (
        GigaBrain07DataConfig,
    )
    from loongforge.evaluation.embodied.factories.giga_brain07_factory import (
        GigaBrain07ModelFactory,
    )
    from loongforge.evaluation.embodied.servers.loongforge_policy import (
        load_dataset_stats,
    )
    from loongforge.models.embodied.giga_brain07.giga_brain07_processor import (
        AbsoluteActions,
        validate_and_select_giga_brain_stats,
    )

    data: GigaBrain07DataConfig = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(GigaBrain07DataConfig), recipe)
    )
    embodiment_id = int(data.embodiment_id)
    statistics = load_dataset_stats(args.dataset_statistics_path)
    selected, sampled_dim = validate_and_select_giga_brain_stats(
        statistics,
        delta_mask=data.delta_mask,
        max_action_dim=config.max_action_dim,
        embodiment_id=embodiment_id,
        use_quantiles=data.use_quantiles,
        is_robot_moving=config.is_robot_moving,
        is_body_moving=config.is_body_moving,
        mask_unsupervised_action_dims_for_noise=data.mask_unsupervised_action_dims_for_noise,
        action_dim=action_dim,
    )
    absolute_actions = (
        AbsoluteActions({embodiment_id: data.delta_mask})
        if data.use_delta_joint_actions
        else None
    )
    model = GigaBrain07ModelFactory.build(config, args, data_cfg=data).model
    if sampled_dim is not None:
        model.set_action_denoise_mask(torch.arange(model.max_action_dim) < sampled_dim)
    if denoising_steps is not None:
        model.num_steps = denoising_steps

    def predict(observation: EnvironmentObservation) -> torch.Tensor:
        state = observation.state.detach().float().cpu()
        if state.ndim == 3:
            state = state[:, -1]
        output = model.predict_action(
            images=observation.images,
            instructions=observation.instructions,
            state=state,
            dataset_stats=selected,
            emb_id=embodiment_id,
        )
        actions = torch.as_tensor(output[..., :action_dim], dtype=torch.float32)
        if absolute_actions is not None:
            absolute_actions(
                {
                    "observation.state": state.nan_to_num(),
                    "action": actions,
                    "embodiment_id": embodiment_id,
                }
            )
        return actions

    return model, predict, sampled_dim


def _vpp2_predictor(
    model: nn.Module, data: DictConfig, denoising_steps: int | None
) -> Callable[[EnvironmentObservation], torch.Tensor]:
    from loongforge.data.embodied.vpp2.transforms.vpp2_transform import (
        VPP2KeyMappingTransform,
        VPP2LinearNormalizeTransform,
    )

    normalize = VPP2LinearNormalizeTransform(data.norm_stats_path, [], training=False)
    transform = VPP2KeyMappingTransform(
        image_size=data.image_size,
        context_len=data.context_len,
        text_embedding_cache_dir=data.text_embedding_cache_dir,
        text_embedding_cache_tag=data.text_embedding_cache_tag,
        training=False,
    )
    scale, offset = normalize.params["action"]
    steps = {} if denoising_steps is None else {"num_inference_steps": denoising_steps}

    def predict(obs: EnvironmentObservation) -> torch.Tensor:
        main, wrist = obs.images[0]
        sample = normalize.apply({"observation.state": obs.state.cpu()})
        for key, view in (("image", main), ("wrist_image", wrist)):
            sample[f"observation.images.{key}"] = (
                view.permute(2, 0, 1).unsqueeze(0).float() / 255
            )
        sample["task"] = obs.instructions[0]
        inputs = transform.prepare_observation(sample)
        result = model.infer_action(
            prompt=None,
            input_image=inputs["video"][:, 0],
            action_horizon=model.config.action_horizon,
            proprio=inputs["proprio"],
            context=inputs["context"],
            context_mask=inputs["context_mask"],
            **steps,
        )
        return ((result["action"].float().cpu() - offset) / scale).unsqueeze(0)

    return predict


def _wall_predictor(
    model: nn.Module,
    config: WallOss05ModelConfig,
    data: DictConfig,
    tokenizer: str,
    action_dim: int,
    denoising_steps: int | None,
) -> Callable[[EnvironmentObservation], torch.Tensor]:
    from loongforge.data.embodied.wall_oss_0_5.transforms.data_configuration_wall_oss_0_5 import (
        WallOss05DataConfig,
    )
    from loongforge.data.embodied.wall_oss_0_5.transforms.wall_oss_0_5_collator import (
        WallOss05Preprocessor,
    )
    from loongforge.data.embodied.wall_oss_0_5.transforms.wall_oss_0_5_transform import (
        WallOss05LeRobotTransform,
    )

    resolved_data = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(WallOss05DataConfig), data)
    )
    transform = WallOss05LeRobotTransform(config, resolved_data)
    processor = WallOss05Preprocessor(config, resolved_data, tokenizer)
    stats = processor.stats["action"]
    steps = (
        {} if denoising_steps is None else {"num_inference_timesteps": denoising_steps}
    )

    def predict(obs: EnvironmentObservation) -> torch.Tensor:
        sample = dict(
            zip(resolved_data.key_mappings["camera"], obs.images[0], strict=True)
        )
        sample["task"] = obs.instructions[0]
        sample[resolved_data.key_mappings["state"]] = obs.state[0].cpu()
        # The collator uses the unpadded action shape to produce the DOF mask.
        sample[resolved_data.key_mappings["action"]] = torch.zeros(
            config.action_horizon, action_dim
        )
        batch = processor([transform.apply(sample)]).to(next(model.parameters()).device)
        del batch["action_chunk"]
        actions, _ = model.model.predict_action(
            predict_mode="flow",
            action_dim=config.action_dim,
            action_horizon=config.action_horizon,
            action_norm_stats={"q01": stats.min, "q99": stats.max},
            **steps,
            **batch,
        )
        return actions

    return predict


def _build_recipe_predictor(
    spec: ModelSpec,
    recipe: DictConfig,
    options: dict[str, JsonValue],
    *,
    checkpoint: Path | None,
    tokenizer: str | None,
    statistics: str | None,
    device: torch.device,
    dtype: torch.dtype | None,
    action_dim: int,
    denoising_steps: int | None,
) -> tuple[nn.Module, Callable[[EnvironmentObservation], torch.Tensor]]:
    from loongforge.training.torch_args import load_model_config

    from .builder import build_from_recipe

    if spec.model_family == Family.WALL_OSS_0_5:
        if not tokenizer:
            raise ValueError("Wall-OSS requires tokenizer_path")
        if checkpoint is not None and (checkpoint / "config.yml").is_file():
            # The released model encodes state as tokens and has no proprioception projection.
            settings = OmegaConf.load(checkpoint / "config.yml")
            if "use_state_string_representation" in settings:
                options = {
                    "use_state_string_representation": settings.use_state_string_representation,
                    **options,
                }
            if "state_bins" in settings:
                recipe.data.state_bins = settings.state_bins
    action_checkpoint = None
    if (
        spec.model_family == Family.VPP2
        and checkpoint is not None
        and checkpoint.is_dir()
    ):
        checkpoint = checkpoint.resolve()
        manifest = json.loads(
            (checkpoint / "manifest.json").read_text(encoding="utf-8")
        )
        if manifest.get("format") != "vpp2-libero-policy-checkpoints-v1":
            raise ValueError("Expected a VPP2 LIBERO policy checkpoint directory")
        if options.get("init_on_meta") or options.get("action_dit_pretrained_path"):
            raise ValueError(
                "VPP2 policy checkpoints require eager loading without an action initializer"
            )
        action_checkpoint = (
            checkpoint / f"action_step{manifest['paired_action_step']:06d}.pt"
        )
        if not action_checkpoint.is_file():
            raise FileNotFoundError(action_checkpoint)
        statistics = statistics or str(checkpoint / "dataset_stats.json")
        checkpoint = checkpoint / f"video_step{manifest['video_step']:06d}.pt"
        options = {**options, "action_dit_pretrained_path": ""}

    model = build_from_recipe(
        spec,
        options,
        checkpoint_path=checkpoint,
        tokenizer_path=tokenizer,
        device=device,
        torch_dtype=dtype,
    )
    if statistics:
        recipe.data.norm_stats_path = statistics
    if spec.model_family == Family.VPP2:
        if action_checkpoint is not None:
            model.load_checkpoint(
                action_checkpoint, load_video_from_action_checkpoint=False
            )
        return model, _vpp2_predictor(model, recipe.data, denoising_steps)
    assert tokenizer is not None
    config = OmegaConf.to_object(
        OmegaConf.merge(load_model_config(spec, recipe), options)
    )
    return model, _wall_predictor(
        model, config, recipe.data, tokenizer, action_dim, denoising_steps
    )


def _inference_config(
    family: str,
    schema: type,
    recipe: DictConfig,
    options: dict[str, JsonValue],
    env_type: str,
) -> object:
    if "model_type" in options:
        raise ValueError("Select the model using model_type outside model_options")
    known = {field.name for field in fields(schema)}
    if unknown := options.keys() - known:
        raise ValueError(f"Unknown {family} inference options: {sorted(unknown)}")
    if family == Family.LINGBOT_VA:
        if env_type == "libero":
            options = {"image_hflip": True, **options}
        elif "robotwin" in env_type:
            options = {
                "camera_layout": "robotwin_tshape",
                "obs_cam_keys": ["head", "left", "right"],
                **options,
            }
        return schema.from_mapping(recipe.model, recipe.data, **options)
    # Inference factories supply the text encoder and sampler settings omitted by SFT.
    base = {key: recipe.model[key] for key in known & recipe.model.keys()}
    if family == Family.FASTWAM:
        for key in (
            "load_text_encoder",
            "skip_dit_load_from_pretrain",
            "action_dit_pretrained_path",
        ):
            base.pop(key, None)
        if "robotwin" in env_type:
            base.update(
                action_dim=14,
                proprio_dim=14,
                camera_layout="robotwin_t",
                norm_mode="z-score",
                sigma_shift=5.0,
            )
    if family == Family.XVLA and env_type == "libero":
        base["robot_type"] = "libero"
    if family == Family.DREAMZERO and recipe.data.embodiment_tag == "agibot":
        base["eval_protocol"] = "robodojo_agibot"
    if family == Family.VLDA:
        base["stage"] = 2
    if family == Family.LINGBOT_VLA_V2:
        # Training uses a square block mask. Cached decoding has a longer key sequence.
        base.pop("attention_implementation", None)
        base["use_compile"] = False
    return OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(schema), base, options)
    )


def _build_predictor(
    args: EvalServerArgs,
    recipe: DictConfig,
    options: dict[str, JsonValue],
    env_type: str,
    denoising_steps: int | None,
) -> tuple[nn.Module, Callable[[EnvironmentObservation], torch.Tensor], bool]:
    from loongforge.evaluation.embodied.factories.registry import MODEL_FACTORY_REGISTRY
    from loongforge.evaluation.embodied.servers.loongforge_policy import (
        load_dataset_stats,
    )

    family = args.model_type
    import_module(f"loongforge.evaluation.embodied.factories.{family}_factory")
    factory = MODEL_FACTORY_REGISTRY[family]
    if family == Family.LINGBOT_VLA_V2 and args.dataset_statistics_path:
        options = {"norm_stats_path": args.dataset_statistics_path, **options}
    if denoising_steps is not None and family != Family.PI05:
        step_field = {
            Family.VLDA: "action_inference_steps",
            Family.FASTWAM: "num_inference_steps",
            Family.LINGBOT_VA: "action_num_inference_steps",
            Family.COSMOS3: "num_steps",
            Family.DREAMZERO: "eval_num_inference_timesteps",
        }.get(family)
        if step_field is None:
            raise ValueError(f"{family} uses the native sampler's fixed step count")
        if step_field in options and options[step_field] != denoising_steps:
            raise ValueError(
                f"Conflicting denoising_steps and model_options.{step_field}"
            )
        options = {**options, step_field: denoising_steps}
    config = _inference_config(
        family, factory.model_config_cls, recipe, options, env_type
    )
    if family == Family.DREAMZERO and recipe.data.embodiment_tag in (
        "yam",
        "oxe_droid",
    ):
        return _build_dreamzero_joint_predictor(config, args, recipe.data)
    predictor = factory.build(config, args).model
    if family == Family.PI05 and denoising_steps is not None:
        predictor.model.config.num_inference_steps = denoising_steps
    model = predictor
    if family == Family.LINGBOT_VLA_V2:
        model = predictor.vla
    elif family == Family.DREAMZERO:
        model = predictor.model
    stats = (
        load_dataset_stats(args.dataset_statistics_path)
        if family == Family.PI05
        else None
    )

    def predict(observation: EnvironmentObservation) -> torch.Tensor:
        images = [[view.cpu().numpy() for view in row] for row in observation.images]
        state = observation.state.detach().float().cpu().numpy()
        xvla_libero = (
            family == Family.XVLA
            and env_type == "libero"
            and config.action_mode == "ee6d"
        )
        if xvla_libero:
            from loongforge.evaluation.embodied.payload_builders.xvla import encode_ee6d
            from scipy.spatial.transform import Rotation

            rotations = Rotation.from_rotvec(state[:, 3:6]).as_matrix()
            state = np.stack(
                [
                    encode_ee6d({"eef_pos": row[:3], "ee_ori_mat": rotation})
                    for row, rotation in zip(state, rotations, strict=True)
                ]
            )
        if family == Family.COSMOS3:
            from loongforge.evaluation.embodied.payload_builders.cosmos3 import (
                compose_cosmos3_image,
            )

            views = dict(zip(("wrist", "left", "right"), images[0], strict=True))
            images = [[compose_cosmos3_image(views)]]
            state = state[0]
        if family == Family.DREAMZERO:
            predictor.reset()
            state = state[0]
        if family in (Family.DREAMZERO, Family.LINGBOT_VA):
            output = predictor.predict_action_chunk(
                images=images,
                instructions=observation.instructions,
                state=state,
                dataset_stats=stats,
            )
        else:
            output = predictor.predict_action(
                images=images,
                instructions=observation.instructions,
                state=state,
                dataset_stats=stats,
            )
        if xvla_libero:
            from loongforge.evaluation.embodied.action_decoders.ee6d import (
                ee6d_to_axis_angle,
            )

            output = np.stack([ee6d_to_axis_angle(chunk, {}) for chunk in output])
        if family == Family.FASTWAM and env_type == "libero":
            output[..., -1] = np.where(output[..., -1] > 0.5, -1.0, 1.0)
        actions = torch.as_tensor(output, dtype=torch.float32)
        return actions.unsqueeze(0) if actions.ndim == 2 else actions

    batched = family in (Family.PI05, Family.VLDA, Family.XVLA, Family.FASTWAM)
    return model, predict, batched


def build_action_policy(
    spec: ModelSpec,
    *,
    checkpoint: Path | None,
    tokenizer: str | None,
    statistics: str | None,
    model_options: dict[str, JsonValue],
    readout_options: dict[str, JsonValue],
    action_dim: int,
    chunks: int,
    device: torch.device,
    dtype: torch.dtype | None,
    env_type: str,
    denoising_steps: int | None,
) -> ActionPolicy:
    """Build a projection-based PPO ActionPolicy for a registered LoongForge recipe."""
    from loongforge.evaluation.embodied.servers.eval_server_config import EvalServerArgs

    family = spec.model_family
    config = ActionHeadConfig.model_validate(readout_options)
    recipe = OmegaConf.load(get_config_path(spec))
    # Wall-OSS replaces padded velocities using its dof_mask at each step.
    sampled_action_dim = action_dim if family == Family.WALL_OSS_0_5 else None
    if family in (Family.VPP2, Family.WALL_OSS_0_5):
        model, predict = _build_recipe_predictor(
            spec,
            recipe,
            model_options,
            checkpoint=checkpoint,
            tokenizer=tokenizer,
            statistics=statistics,
            device=device,
            dtype=dtype,
            action_dim=action_dim,
            denoising_steps=denoising_steps,
        )
        batched = False
    else:
        args = EvalServerArgs(
            model_type=family,
            ckpt_path=str(checkpoint) if checkpoint is not None else "",
            tokenizer_path=tokenizer or "",
            dataset_statistics_path=statistics or "",
            random_init=checkpoint is None,
            device=str(device),
            use_bf16=dtype == torch.bfloat16,
            chunk_execute_steps=chunks,
        )
        if family == Family.GIGA_BRAIN07:
            from loongforge.models.embodied.giga_brain07.model_configuration_giga_brain07 import (
                GigaBrain07ModelConfig,
            )

            model_cfg = _inference_config(
                family, GigaBrain07ModelConfig, recipe, model_options, env_type
            )
            model, predict, sampled_action_dim = _build_giga_brain_predictor(
                model_cfg, recipe.data, args, action_dim, denoising_steps
            )
            batched = True
        else:
            model, predict, batched = _build_predictor(
                args, recipe, model_options, env_type, denoising_steps
            )
    projection = _PROJECTIONS[family]
    head = model.get_submodule(projection)
    if family == Family.DREAMZERO:
        width = head.layer1.W.shape[1]
    elif family == Family.GIGA_BRAIN07:
        width = head.weight.shape[1]
    elif family in (Family.COSMOS3, Family.XVLA):
        width = head.input_size
    else:
        width = head.in_features
    return ActionPolicy(
        model,
        predict,
        projection=projection,
        feature_size=width,
        sampled_action_dim=sampled_action_dim,
        action_dim=action_dim,
        chunks=chunks,
        config=config,
        batched=batched,
        dtype=dtype,
    )
