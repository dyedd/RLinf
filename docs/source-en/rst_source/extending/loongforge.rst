Train LoongForge models in RLinf
================================

Use the LoongForge backend to train a registered LF policy through the native embodied entry point. LoongForge owns neural network computation, tensor-level RL readouts, and its DDP/FSDP2 engine. RLinf owns environment interaction, observation and action adaptation, rollout, advantages, and algorithm updates.

.. list-table::
   :header-rows: 1
   :widths: 24 36 40

   * - Component
     - Setting
     - Purpose
   * - Model
     - ``actor.model.model_type``
     - Select the model for the actor and rollout.
   * - Training engine
     - ``actor.training_backend``
     - Select the engine that distributes training and updates parameters.

Prepare the environment and weights
-----------------------------------

Prepare a working RLinf embodied environment and install LoongForge with its model dependencies in the same Python environment. Follow :doc:`../start/installation` for RLinf and the LoongForge installation instructions for its dependencies. The example uses LIBERO Spatial, a complete GR00T checkpoint, and its compatible vision-language backbone.

Set the asset and output paths before composing the example.

.. code-block:: bash

	export EMBODIED_PATH="$(pwd)/examples/embodiment"
	export GR00T_CHECKPOINT="<checkpoint directory>"
	export GR00T_BACKBONE="<backbone directory>"
	export RLINF_LOG_PATH="<output directory>"

Replace the placeholders with local directories. The checkpoint must include its model configuration, weights, and processor statistics. GR00T N1.6 uses ``libero_panda`` statistics; N1.7 uses ``libero_sim`` statistics.

Select the engine and model
---------------------------

RLinf includes the LoongForge model adapter and training backend under ``rlinf/models/embodiment/loongforge/`` and ``rlinf/hybrid_engines/loongforge/``. When LoongForge is installed in the same Python environment, RLinf automatically registers all ``loongforge_<recipe>`` models from LoongForge's ``MODEL_CONFIG_REGISTRY``.

Set ``actor.model.model_type`` to ``loongforge_<recipe>``, where ``<recipe>`` is the LoongForge training recipe name. For GR00T N1.6, use ``loongforge_gr00t_n1_6``.

.. code-block:: yaml

	actor:
	  training_backend: loongforge
	  model:
	    model_type: loongforge_gr00t_n1_6
	    model_path: ${oc.env:GR00T_CHECKPOINT}
	    precision: bf16
	    model_options:
	      model_name: ${oc.env:GR00T_BACKBONE}
	      vlm_tokenizer_path: ${oc.env:GR00T_BACKBONE}
	    action_dim: 7
	    num_action_chunks: 16
	    embodiment_tag: libero_panda
	    rl_head_config:
	      add_value_head: true
	  loongforge_config:
	    distributed_strategy: fsdp
	    fp8: false

For FastWAM, ``fastwam`` selects the built-in RLinf implementation and ``loongforge_fastwam`` selects LoongForge.

Set ``distributed_strategy`` to ``ddp`` or ``fsdp`` in ``actor.loongforge_config``.

``actor.loongforge_config`` accepts existing LF ``TrainingArgs`` fields. Host batch, optimizer, seed, and precision settings map to those fields once. Unknown fields and conflicting explicit values raise an error. HSDP, activation checkpointing, storage dtype, and FP8 retain their LF defaults.

Native RL policies and action-projection PPO
--------------------------------------------

RLinf chooses between native RL execution and generic action-projection PPO according to the registered model class:

.. list-table::
   :header-rows: 1
   :widths: 28 32 40

   * - Mode
     - Model families
     - RLinf configuration notes
   * - Native Flow-SDE RL
     - GR00T N1.6, GR00T N1.7, DreamZero
     - Requires ``model_path``, ``action_dim``, ``num_action_chunks``, and ``embodiment_tag``. DreamZero uses ``loongforge_ppo_dreamzero_5b.yaml`` and resolves checkpoint and tokenizer paths in RLinf.
   * - Action-projection PPO
     - Pi0.5, XVLA, VLDA, FastWAM, LingBot VA, LingBot VLA V2, Cosmos3, Wall-OSS, VPP2, GigaBrain
     - Implemented by ``ActionPolicy`` in ``rlinf/models/embodiment/loongforge/action_policy.py``. Requires ``algorithm.logprob_type=chunk_level``, ``algorithm.reward_type=chunk_level``, and ``actor.model.is_lora=false``.

In action-projection mode, RLinf freezes the predictor backbone, injects Gaussian exploration noise at the action projection output during each denoising step, and trains only the projection layer and optional value head. Set ``rl_head_config.noise_level`` (default 0.1) and ``rl_head_config.add_value_head`` (default true) as needed. Model-specific assets remain required, such as a tokenizer directory for Wall-OSS, a normalization statistics file for GigaBrain, and the paired manifest directory for VPP2.

Use the native entry point
--------------------------

Inspect the composed configuration without starting training.

.. code-block:: bash

	python examples/embodiment/train_embodied_agent.py --config-name loongforge_ppo_gr00t_n1d6 --cfg job

The output contains ``actor.training_backend: loongforge``, ``actor.model.model_type: loongforge_gr00t_n1_6``, the LIBERO Spatial environment, and ``weight_syncer.type: bucket``. For N1.7, select ``examples/embodiment/config/loongforge_ppo_gr00t_n1d7.yaml`` with its matching checkpoint and backbone. For DreamZero 5B, select ``examples/embodiment/config/loongforge_ppo_dreamzero_5b.yaml``.

With GPU resources and LIBERO assets provisioned, launch PPO through the native launcher.

.. code-block:: bash

	bash examples/embodiment/run_embodiment.sh loongforge_ppo_gr00t_n1d6 LIBERO

The launcher starts the embodied runner with the selected backend. Configure worker placement using :doc:`../guides/launch-scale/index`. CPU composition does not establish that a full GPU training run succeeds.

Extend a LoongForge model
-------------------------

Implement and register the model in LoongForge. For each actor, rollout, reference, or expert model, ``get_model()`` calls the RLinf builder in ``rlinf/models/embodiment/loongforge/builder.py``, which selects a native RL constructor, an action-projection wrapper, or a plain recipe constructor and applies device placement and LoRA injection.

LoongForge models implement the tensor-only protocol in ``loongforge.models.embodied.rl.interface``. Sample actions from ``ObservationBatch``, recompute densities from ``ReplayRequest``, compute supervised losses from ``SupervisedRequest``, and predict raw full-width velocity from ``VelocityRequest``.

RLinf owns environment observation mapping, gripper sign conversion, host-side previous log-probability validation, environment action noise, and NFT velocity conversion in ``rlinf/models/embodiment/loongforge/policy.py``. Declare model-side operations through ``RLCapabilities``; RLinf checks model capabilities together with host preprocessing support in ``rlinf/models/embodiment/loongforge/capabilities.py``. Actor and rollout must agree on model structure, readouts, action dimensions, and effective LoRA configuration.

``rlinf/hybrid_engines/loongforge/`` converts host settings and calls ``TorchEngine`` from ``loongforge.engines.torch.runner``. ``rlinf/workers/actor/loongforge_actor_worker.py`` combines shared RLinf algorithm mixins with that runtime. LF owns wrapping, AMP, optimizers, gradient synchronization, residency, and checkpoint training state. RLinf restores actor version and algorithm state from checkpoint extra state.

``optimizer_step`` returns the gradient norm and current learning rates. The caller clears gradients and advances the scheduler at the algorithm's required frequency. ``completed_steps`` counts attempts; ``successful_steps`` counts successful updates.

FluxVLA and dexbotic reuse the native RLinf FSDP engine through their model integrations. Selecting the LoongForge backend uses LF's own DDP/FSDP2 engine.

The generic LF protocol has no Q-function operation, so it rejects SAC/RLT for generic LF models. OPD requires the existing OpenVLA teacher operation. SFT co-training requires the OpenPI dataset loader. Online LeRobot supervision requires host LeRobot preprocessing support. The LF DMuon adapter rejects critic warmup and SAC/RLT component optimizers because they require subset-gradient support.

Verify the setup
----------------

Run a quick local CPU check to confirm that RLinf discovers LoongForge recipes and selects the LoongForge actor worker:

.. code-block:: bash

	python -c "from omegaconf import OmegaConf; from rlinf.models.embodiment.loongforge import get_recipes; from rlinf.workers.actor import get_actor_worker; cfg = OmegaConf.create({'runner': {'task_type': 'embodied'}, 'actor': {'training_backend': 'loongforge'}, 'algorithm': {'loss_type': 'actor_critic'}}); print(len(get_recipes()), get_actor_worker(cfg).__name__)"

The command prints the number of discovered LoongForge recipes together with ``LoongForgeEmbodiedActor``.
