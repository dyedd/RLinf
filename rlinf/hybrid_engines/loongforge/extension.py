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

"""Select and validate the builtin LoongForge embodied backend."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

from omegaconf import DictConfig, OmegaConf, open_dict

from rlinf.hybrid_engines.loongforge.config import build_training_args
from rlinf.models import get_model_builder

if TYPE_CHECKING:
    from rlinf.scheduler.worker.worker import Worker


def register() -> None:
    """Register the actor backend once in each process."""
    from rlinf.workers.actor.backend import (
        EMBODIED_BACKENDS,
        register_embodied_backend,
    )

    existing_backend = EMBODIED_BACKENDS.get("loongforge")
    if existing_backend is not None:
        if (
            existing_backend.actor_selector is not get_actor_worker
            or existing_backend.validator is not validate_cfg
        ):
            raise ValueError(
                "The loongforge backend is already registered by another extension."
            )
        return
    register_embodied_backend("loongforge", get_actor_worker, validate_cfg)


def get_actor_worker(cfg: DictConfig) -> type[Worker]:
    """Select a static worker from the algorithm and pipeline configuration."""
    from rlinf.workers.actor.loongforge_actor_worker import (
        LoongForgeAsyncDaggerActor,
        LoongForgeAsyncPPOActor,
        LoongForgeAsyncRLTActor,
        LoongForgeAsyncSACActor,
        LoongForgeAsyncTD3Actor,
        LoongForgeEmbodiedActor,
        LoongForgeEmbodiedDaggerActor,
        LoongForgeEmbodiedNFTActor,
        LoongForgeEmbodiedPipelineActor,
        LoongForgeEmbodiedRLTActor,
        LoongForgeEmbodiedSACActor,
        LoongForgeEmbodiedTD3Actor,
    )

    loss_type = cfg.algorithm.loss_type
    if loss_type not in {
        "actor",
        "actor_critic",
        "decoupled_actor_critic",
        "opd",
        "embodied_dagger",
        "embodied_nft",
        "embodied_sac",
        "rlt_ac",
        "rlt_td3",
    }:
        raise ValueError(
            f"No shared embodied algorithm mixin is available for {loss_type!r}."
        )
    is_async = (
        cfg.runner.get("is_async", False) or loss_type == "decoupled_actor_critic"
    )
    if cfg.runner.get("use_training_pipeline", False):
        if loss_type in {
            "embodied_dagger",
            "embodied_nft",
            "embodied_sac",
            "rlt_ac",
            "rlt_td3",
        }:
            raise ValueError(
                f"runner.use_training_pipeline does not support {loss_type!r}."
            )
        if is_async:
            raise ValueError("The micro-batch pipeline requires synchronous execution.")
        return LoongForgeEmbodiedPipelineActor
    if loss_type == "embodied_dagger":
        return LoongForgeAsyncDaggerActor if is_async else LoongForgeEmbodiedDaggerActor
    if loss_type == "embodied_nft":
        return LoongForgeEmbodiedNFTActor
    if loss_type == "embodied_sac":
        return LoongForgeAsyncSACActor if is_async else LoongForgeEmbodiedSACActor
    if loss_type == "rlt_ac":
        return LoongForgeAsyncRLTActor if is_async else LoongForgeEmbodiedRLTActor
    if loss_type == "rlt_td3":
        return LoongForgeAsyncTD3Actor if is_async else LoongForgeEmbodiedTD3Actor
    if is_async:
        return LoongForgeAsyncPPOActor
    return LoongForgeEmbodiedActor


def validate_cfg(cfg: DictConfig) -> DictConfig:
    """Validate role settings and defer expanded adapter targets to construction."""
    from rlinf.models.embodiment.loongforge import build_model
    from rlinf.models.embodiment.loongforge.policy import (
        PolicyConfig,
        resolve_lora_config,
    )
    from rlinf.scheduler.cluster.cluster import Cluster
    from rlinf.scheduler.worker.worker import Worker
    from rlinf.utils.placement import HybridComponentPlacement

    if cfg.actor.training_backend != "loongforge":
        raise ValueError(
            "The LoongForge validator requires actor.training_backend=loongforge."
        )
    only_eval = (
        cfg.runner.get("only_eval", False)
        or cfg.runner.get("task_type") == "embodied_eval"
    )
    actor_model_type = cfg.actor.model.model_type
    lf_actor = get_model_builder(actor_model_type) is build_model
    if not only_eval:
        rollout_model = OmegaConf.merge(cfg.actor.model, cfg.rollout.model)
        if rollout_model.model_type != actor_model_type:
            raise ValueError(
                "Learner actor and rollout must use the same model_type for weight synchronization."
            )
        if lf_actor:
            for model_field in (
                "loongforge_model_type",
                "model_options",
                "recipe_path",
                "tokenizer_path",
                "dataset_statistics_path",
                "denoising_steps",
                "rl_head_config",
                "action_dim",
                "num_action_chunks",
                "is_lora",
            ):
                if rollout_model.get(model_field) != cfg.actor.model.get(model_field):
                    raise ValueError(
                        f"Learner actor and rollout must use the same {model_field}."
                    )
        if (
            cfg.algorithm.get("adv_type") == "opd" or cfg.algorithm.loss_type == "opd"
        ) and actor_model_type not in {
            "openvla",
            "openvla_oft",
        }:
            raise ValueError("OPD requires the OpenVLA action-token teacher operation.")
        if cfg.actor.get("enable_sft_co_train", False) and actor_model_type != "openpi":
            raise ValueError("SFT co-training requires the OpenPI dataset loader.")
    for removed_selector in ("use_loongforge", "assembly"):
        if removed_selector in cfg.actor or removed_selector in cfg.actor.model:
            raise ValueError(
                f"Use actor.training_backend=loongforge without {removed_selector!r}."
            )
    actor_world_size = HybridComponentPlacement(cfg, Cluster()).get_world_size("actor")
    training_args = build_training_args(cfg, actor_world_size)
    get_actor_worker(cfg)
    validated = deepcopy(cfg)
    train_environment = cfg.env.train.env_type
    eval_environment = OmegaConf.select(
        cfg, "env.eval.env_type", default=train_environment
    )
    active_eval = (
        cfg.runner.get("only_eval", False)
        or cfg.runner.get("val_check_interval", -1) > 0
    )
    if (
        active_eval
        and not cfg.runner.get("only_eval", False)
        and (train_environment == "libero" or eval_environment == "libero")
        and train_environment != eval_environment
    ):
        raise ValueError(
            "A shared LF rollout policy requires matching train and eval gripper conventions."
        )
    role_blocks = [
        ("actor.model", "actor", cfg.actor.model),
        ("rollout.model", "rollout", cfg.rollout.model),
    ]
    if cfg.algorithm.loss_type in {
        "embodied_nft",
        "embodied_sac",
        "rlt_ac",
        "rlt_td3",
    } or cfg.actor.get("reference_model"):
        role_blocks.append(
            (
                "actor.reference_model",
                "reference",
                cfg.actor.get("reference_model") or cfg.actor.model,
            )
        )
    expert_overrides = cfg.rollout.get("expert_model")
    if expert_overrides or cfg.algorithm.get("loss_type") == "opd":
        role_blocks.append(
            ("rollout.expert_model", "expert", expert_overrides or cfg.actor.model)
        )
    feature_model = cfg.rollout.get("rlt_feature_model")
    if feature_model:
        role_blocks.append(("rollout.rlt_feature_model", "expert", feature_model))
    role_options: dict[str, PolicyConfig] = {}
    for model_path, role, source_model in role_blocks:
        if (
            source_model is not cfg.actor.model
            and source_model.get("model_type", actor_model_type) == actor_model_type
        ):
            source_model = OmegaConf.merge(cfg.actor.model, source_model)
        model_view = OmegaConf.create(
            OmegaConf.to_container(source_model, resolve=True)
        )
        explicit_model = OmegaConf.select(cfg, model_path)
        parent_path, _, model_field = model_path.rpartition(".")
        parent_config = OmegaConf.select(cfg, parent_path)
        source_interpolates = (
            model_field in parent_config
            and OmegaConf.is_interpolation(parent_config, model_field)
        )
        explicit_role = (
            explicit_model.get("role")
            if explicit_model is not None and not source_interpolates
            else None
        )
        if (
            explicit_role is not None
            and explicit_role != role
            and not source_interpolates
        ):
            raise ValueError(
                f"{model_path}.role must be {role!r}, got {explicit_role!r}."
            )
        environment_type = (
            eval_environment
            if role == "rollout" and cfg.runner.get("only_eval", False)
            else train_environment
        )
        explicit_environment = (
            explicit_model.get("env_type")
            if explicit_model is not None and not source_interpolates
            else None
        )
        if (
            explicit_environment is not None
            and explicit_environment != environment_type
        ):
            raise ValueError(f"{model_path}.env_type must match {environment_type!r}.")
        lf_model = get_model_builder(model_view.model_type) is build_model
        with open_dict(model_view):
            model_view.role = role
            model_view.env_type = environment_type
            if "device" not in model_view:
                model_view.device = (
                    "cpu"
                    if role in {"actor", "reference"}
                    else Worker.torch_device_type or "cpu"
                )
            if "is_lora" not in model_view:
                model_view.is_lora = (
                    cfg.actor.model.get("is_lora", training_args.use_lora)
                    if model_view.model_type == cfg.actor.model.model_type
                    else False
                )
            # The training engine also prepares the frozen reference model.
            if "precision" not in model_view or (
                lf_model and role in {"actor", "reference"}
            ):
                model_view.precision = {
                    "float32": "fp32",
                    "float16": "fp16",
                    "bfloat16": "bf16",
                }[training_args.dtype]
        if lf_model:
            model_view.pop("expected_lora_target_modules", None)
            role_options[role] = PolicyConfig.model_validate(
                OmegaConf.to_container(model_view, resolve=True)
            )
            if role == "actor" and cfg.algorithm.loss_type in {
                "embodied_sac",
                "rlt_ac",
                "rlt_td3",
            }:
                raise ValueError(
                    "The LF model protocol does not declare a Q-function operation for SAC or RLT."
                )
        OmegaConf.update(validated, model_path, model_view, merge=False, force_add=True)
    if not only_eval and lf_actor and validated.actor.model.is_lora:
        peers = ("actor", "rollout")
        adapter_configurations = [
            resolve_lora_config(role_options[role]).to_dict() for role in peers
        ]
        for role_index, role in enumerate(peers):
            options = role_options[role]
            adapter_configuration = adapter_configurations[role_index]
            peer_configuration = adapter_configurations[1 - role_index]
            if (
                options.lora_path is not None
                and isinstance(adapter_configuration["target_modules"], set)
                and peer_configuration["target_modules"] == "all-linear"
            ):
                OmegaConf.update(
                    validated,
                    f"{role}.model.expected_lora_target_modules",
                    "all-linear",
                    force_add=True,
                )
                adapter_configuration["target_modules"] = "all-linear"
        for adapter_configuration in adapter_configurations:
            for metadata_field in (
                "base_model_name_or_path",
                "revision",
                "auto_mapping",
                "inference_mode",
                "runtime_config",
                "init_lora_weights",
            ):
                adapter_configuration.pop(metadata_field, None)
        if adapter_configurations[0] != adapter_configurations[1]:
            raise ValueError(
                "Learner actor and rollout must use the same effective LoRA configuration."
            )
    return validated
