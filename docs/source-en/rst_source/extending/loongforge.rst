Train LoongForge models with an independent engine
==================================================

Use the LoongForge backend to train a registered LF policy through the native embodied entry point. LoongForge owns model computation and its DDP/FSDP2 engine. RLinf owns environment interaction, rollout, advantages, and algorithm updates.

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

When you select ``loongforge`` through the native registries, each process loads the built-in backend and model builder. This selection needs no ``RLINF_EXT_MODULE`` setting.

The examples select LIBERO environment defaults and bucket weight synchronization. They keep model selection separate from the engine's distributed strategy.

.. code-block:: yaml

	actor:
	  training_backend: loongforge
	  model:
	    model_type: loongforge
	    loongforge_model_type: Gr00tN1d6
	    model_path: ${oc.env:GR00T_CHECKPOINT}
	    precision: bf16
	    action_dim: 7
	    num_action_chunks: 16
	    rl_head_config:
	      add_value_head: true
	  loongforge_config:
	    distributed_strategy: fsdp
	    fp8: false

``actor.training_backend`` selects the training engine. ``actor.model.model_type`` selects RLinf's generic model builder. ``loongforge_model_type`` selects the case-sensitive LF registry name, ``Gr00tN1d6`` or ``Gr00tN1d7``. Set ``distributed_strategy`` to ``ddp`` or ``fsdp`` inside ``actor.loongforge_config``.

``actor.loongforge_config`` accepts existing LF ``TrainingArgs`` fields. Host batch, optimizer, seed, and precision settings map to those fields once. Unknown fields and conflicting explicit values raise an error. HSDP, activation checkpointing, storage dtype, and FP8 retain their LF defaults.

Use the native entry point
--------------------------

Inspect the composed configuration without starting training.

.. code-block:: bash

	python examples/embodiment/train_embodied_agent.py --config-name loongforge_ppo_gr00t_n1d6 --cfg job

The output contains ``actor.training_backend: loongforge``, ``actor.model.model_type: loongforge``, the LIBERO Spatial environment, and ``weight_syncer.type: bucket``. For N1.7, select ``examples/embodiment/config/loongforge_ppo_gr00t_n1d7.yaml`` with its matching checkpoint and backbone.

With GPU resources and LIBERO assets provisioned, launch PPO through the native launcher.

.. code-block:: bash

	bash examples/embodiment/run_embodiment.sh loongforge_ppo_gr00t_n1d6 LIBERO

The launcher starts the embodied runner with the selected backend. Configure worker placement using :doc:`../guides/launch-scale/index`. CPU composition and unit tests do not establish that a full GPU training run succeeds.

Extend a LoongForge model
-------------------------

Implement model computation in LF and register it there. RLinf's ``rlinf/models/embodiment/loongforge/policy.py`` translates host policy fields into LF requests. The same builder serves actor, rollout, and frozen reference roles.

Implement the operations the algorithm uses. ``ObservationBatch`` requests sampling and returns actions with a complete record. ``ReplayRequest`` recomputes the density of that recorded action. ``SupervisedRequest`` returns a differentiable loss. PPO with GAE also needs value outputs. An SFT loss or deterministic action predictor alone cannot provide PPO sampling and replay.

Keep image processing, normalization, action decoding, and readouts in the LF model. Declare actual capabilities through ``RLCapabilities``. Actor and rollout must agree on model structure, readouts, action dimensions, and effective LoRA configuration. Saved adapter target sets are checked against the constructed model before injection and weight loading.

``rlinf/hybrid_engines/loongforge/`` holds the backend that converts host configuration and calls ``TorchEngine``. ``rlinf/workers/actor/loongforge_actor_worker.py`` combines existing algorithm methods with that runtime. LF owns wrapping, AMP, optimizers, gradient synchronization, residency, and checkpoint training state. RLinf restores actor version and algorithm state from checkpoint extra state.

``optimizer_step`` returns the gradient norm and current learning rates. The caller clears gradients and advances the scheduler at the algorithm's required frequency. ``completed_steps`` counts attempts; ``successful_steps`` counts successful updates.

FluxVLA and dexbotic reuse the native RLinf FSDP engine through their model integrations. Selecting the LoongForge backend uses LF's own DDP/FSDP2 engine.

Test the integration
--------------------

Add host integration cases to ``tests/unit_tests/test_loongforge_integration.py`` and policy translation cases to ``test_loongforge_policy.py``. Shared external HF-loader fixtures live in ``loongforge_fixtures.py``. Tests run real LF models and protocols, with replacements for the external backbone loader and at the hardware and process boundaries.

Run the host suites with both packages installed.

.. code-block:: bash

	CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD:$PWD/tests/unit_tests" python -m pytest -q tests/unit_tests/test_loongforge_integration.py tests/unit_tests/test_loongforge_policy.py

LF model and engine tests remain in LoongForge and do not import RLinf. These CPU suites exercise policy sampling and replay, backpropagation of supervised losses, LoRA, configuration, and updates through the engine. Full backbone loading, GPU training, simulator interaction, Ray execution, FP8 kernels, and real DMuon kernels require separate runtime validation.

The generic LF protocol has no Q-function operation, so it rejects SAC/RLT for generic LF models. OPD requires the existing OpenVLA teacher operation. SFT co-training requires the OpenPI dataset loader. Online LeRobot supervision requires ``lerobot_supervised`` capability. The LF DMuon adapter rejects critic warmup and SAC/RLT component optimizers because they require subset-gradient support.
