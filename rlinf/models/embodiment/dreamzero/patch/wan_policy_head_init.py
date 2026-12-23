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

"""Patch WANPolicyHead.__init__ to skip component disk loads when full weights exist."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from hydra.utils import instantiate
from torch.distributions import Beta
from torchvision.transforms import v2

if TYPE_CHECKING:
    from groot.vla.model.dreamzero.action_head.wan_flow_matching_action_tf import (
        WANPolicyHead,
        WANPolicyHeadConfig,
    )


def wrap_wan_policy_head_init(
    original_init: Callable[[WANPolicyHead, WANPolicyHeadConfig], None],
) -> Callable[[WANPolicyHead, WANPolicyHeadConfig], None]:
    """Skip redundant T5/CLIP/VAE checkpoint reads when ``skip_component_loading`` is set.

    Upstream ``WANPolicyHead.__init__`` gates only the DiT weights behind
    ``config.skip_component_loading`` while unconditionally reading the T5, CLIP,
    and VAE files from pretrained paths. When RLinf loads a unified DreamZero
    ``model-*.safetensors`` checkpoint, those paths may belong to another cluster
    and the reads duplicate ~14 GB of disk I/O.
    """

    def patched_init(self: WANPolicyHead, config: WANPolicyHeadConfig) -> None:
        if not config.skip_component_loading:
            original_init(self, config)
            return

        from groot.vla.model.dreamzero.modules.flow_match_scheduler import (
            FlowMatchScheduler,
        )
        from groot.vla.model.n1_5.action_head.base_action_head import ActionHead

        ActionHead.__init__(self)
        self.tiled = config.tiled
        self.tile_size_height = config.tile_size_height
        self.tile_size_width = config.tile_size_width
        self.tile_stride_height = config.tile_stride_height
        self.tile_stride_width = config.tile_stride_width
        self.num_frame_per_block = config.num_frame_per_block
        self.hidden_size = config.hidden_size
        self.num_frames = config.num_frames
        self.text_encoder = instantiate(config.text_encoder_cfg)
        self.image_encoder = instantiate(config.image_encoder_cfg)
        self.vae = instantiate(config.vae_cfg)
        self.scheduler = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
        self.model_names = ["text_encoder"]

        self.num_inference_steps = 16
        self.seed = 1140
        self.cfg_scale = 5.0
        self.denoising_strength = 1.0
        self.sigma_shift = 5.0
        self.kv_cache1 = None
        self.kv_cache_neg = None
        self.crossattn_cache = None
        self.crossattn_cache_neg = None

        self.global_step = 0
        self.max_steps = 0
        self.lora_rank = config.lora_rank
        self.lora_alpha = config.lora_alpha
        self.lora_target_modules = config.lora_target_modules
        self.init_lora_weights = config.init_lora_weights
        self.train_architecture = config.train_architecture
        self.clip_feas = None
        self.ys = None
        self.current_start_frame = 0
        self.language = None

        self.ip_rank = 0
        self.ip_size = 1
        self.ip_group = None

        self._device: str | torch.device = "cuda"
        self.dynamic_cache_schedule = (
            os.getenv("DYNAMIC_CACHE_SCHEDULE", "False").lower() == "true"
        )

        num_dit_steps = int(os.getenv("NUM_DIT_STEPS", "8"))
        if num_dit_steps == 5:
            self.dit_step_mask = [
                True,
                True,
                True,
                False,
                False,
                False,
                False,
                True,
                False,
                False,
                False,
                False,
                True,
                False,
                False,
                False,
            ]
        elif num_dit_steps == 6:
            self.dit_step_mask = [
                True,
                True,
                False,
                False,
                False,
                True,
                False,
                False,
                False,
                False,
                True,
                False,
                False,
                False,
                True,
                True,
            ]
        elif num_dit_steps == 7:
            self.dit_step_mask = [
                True,
                True,
                True,
                False,
                False,
                False,
                True,
                False,
                False,
                False,
                True,
                False,
                False,
                False,
                True,
                True,
            ]
        elif num_dit_steps == 8:
            self.dit_step_mask = [
                True,
                True,
                True,
                False,
                False,
                False,
                True,
                False,
                False,
                False,
                True,
                False,
                False,
                True,
                True,
                True,
            ]
        else:
            self.dit_step_mask = [True] * 16

        self.normalize_video = v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        self.use_gradient_checkpointing = config.use_gradient_checkpointing
        if self.training:
            self.scheduler.set_timesteps(1000, training=True)

        self.input_embedding_dim = config.input_embedding_dim
        self.cpu_offload = False

        self.model = instantiate(config.diffusion_model_cfg)
        self.action_dim = config.action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps

        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)
        self.video_beta_dist = Beta(
            config.video_noise_beta_alpha, config.video_noise_beta_beta
        )
        self.high_noise_beta_dist = Beta(config.high_noise_beta_alpha, 1.0)
        self.config = config
        self._noise_logged = False
        self.defer_lora_injection = config.defer_lora_injection
        self.set_trainable_parameters(
            config.tune_projector, config.tune_diffusion_model
        )

    return patched_init
