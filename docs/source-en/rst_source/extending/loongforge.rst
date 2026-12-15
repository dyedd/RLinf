Train LoongForge models in RLinf
================================

Use the LoongForge backend to train a registered LF policy through the native embodied entry point. LoongForge owns model computation and its DDP/FSDP2 engine. RLinf owns environment interaction, rollout, advantages, and algorithm updates.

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

RLinf includes the LoongForge model and training backend. You can run these examples without setting ``RLINF_EXT_MODULE``.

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

Use the native entry point
--------------------------

Inspect the composed configuration without starting training.

.. code-block:: bash

	python examples/embodiment/train_embodied_agent.py --config-name loongforge_ppo_gr00t_n1d6 --cfg job

The output contains ``actor.training_backend: loongforge``, ``actor.model.model_type: loongforge_gr00t_n1_6``, the LIBERO Spatial environment, and ``weight_syncer.type: bucket``. For N1.7, select ``examples/embodiment/config/loongforge_ppo_gr00t_n1d7.yaml`` with its matching checkpoint and backbone.

With GPU resources and LIBERO assets provisioned, launch PPO through the native launcher.

.. code-block:: bash

	bash examples/embodiment/run_embodiment.sh loongforge_ppo_gr00t_n1d6 LIBERO

The launcher starts the embodied runner with the selected backend. Configure worker placement using :doc:`../guides/launch-scale/index`. CPU composition and unit tests do not establish that a full GPU training run succeeds.

Extend a LoongForge model
-------------------------

Implement and register the model in LoongForge. For each actor, rollout, reference, or expert model, ``get_model()`` passes the registered builder the model configuration and the PyTorch dtype for the requested precision. The LoongForge policy adapter translates RLinf requests into model inputs.

LoongForge merges ``model_options`` into the model configuration in the recipe’s YAML file, then uses the model’s existing constructor and weight loader.

Sample actions from ``ObservationBatch`` and return the sampling record. Use ``ReplayRequest`` to recompute the probability density of the recorded action. Return a differentiable loss for ``SupervisedRequest``. PPO with GAE also needs value estimates.

Keep image processing, normalization, action decoding, and readouts in the LF model. Declare actual capabilities through ``RLCapabilities``. Actor and rollout must agree on model structure, readouts, action dimensions, and effective LoRA configuration. Saved adapter target sets are checked against the constructed model before injection and weight loading.

``rlinf/hybrid_engines/loongforge/`` holds the backend that converts host configuration and calls ``TorchEngine``. ``rlinf/workers/actor/loongforge_actor_worker.py`` combines existing algorithm methods with that runtime. LF owns wrapping, AMP, optimizers, gradient synchronization, residency, and checkpoint training state. RLinf restores actor version and algorithm state from checkpoint extra state.

``optimizer_step`` returns the gradient norm and current learning rates. The caller clears gradients and advances the scheduler at the algorithm's required frequency. ``completed_steps`` counts attempts; ``successful_steps`` counts successful updates.

FluxVLA and dexbotic reuse the native RLinf FSDP engine through their model integrations. Selecting the LoongForge backend uses LF's own DDP/FSDP2 engine.

The generic LF protocol has no Q-function operation, so it rejects SAC/RLT for generic LF models. OPD requires the existing OpenVLA teacher operation. SFT co-training requires the OpenPI dataset loader. Online LeRobot supervision requires ``lerobot_supervised`` capability. The LF DMuon adapter rejects critic warmup and SAC/RLT component optimizers because they require subset-gradient support.

Register the model as an external extension
-------------------------------------------

To load the LoongForge model extension in another RLinf installation, set this variable before starting the driver.

.. code-block:: bash

   export RLINF_EXT_MODULE=loongforge.integrations.rlinf

The driver and each worker call the extension's ``register()`` function. It registers the model builder through ``register_model()``. The training backend requires a separate integration.

Set the role, device, and environment in each model configuration. For example, add these fields to a LIBERO actor configuration for CPU execution without LoRA.

.. code-block:: yaml

   role: actor
   device: cpu
   env_type: libero
   load_to_device: false
   is_lora: false

Upstream RLinf applies LoRA after model construction when enabled. With the built-in builder in this repository, LoongForge handles device placement and LoRA.

Verify that RLinf loads the extension and recognizes the ``loongforge_pi05`` model type in a fresh CPU process. This check requires no weights.

.. code-block:: bash

   python - <<'PY'
   import sys
   from rlinf.config import EMBODIED_MODEL, SupportedModel
   from rlinf.scheduler.cluster import load_user_extension_module

   load_user_extension_module()
   assert "loongforge.integrations.rlinf" in sys.modules
   assert SupportedModel("loongforge_pi05") in EMBODIED_MODEL
   PY
