用独立引擎训练 LoongForge 模型
==============================

选择 LoongForge backend，即可从 RLinf 原生具身入口训练 LF 注册的 policy。policy 是负责动作计算的模型。LoongForge 负责模型计算及 DDP/FSDP2 引擎，RLinf 负责环境交互、rollout、优势计算和算法更新。rollout 指模型与环境交互并收集训练轨迹的过程。

.. list-table::
   :header-rows: 1
   :widths: 24 36 40

   * - 组件
     - 配置项
     - 作用
   * - 模型
     - ``actor.model.model_type``
     - 选择 actor 和 rollout 共用的模型。
   * - 训练引擎
     - ``actor.training_backend``
     - 选择负责分布式训练和参数更新的引擎。

准备环境与权重
--------------

准备可运行的 RLinf 具身环境，并在同一 Python 环境安装 LoongForge 及其模型依赖。RLinf 安装步骤见 :doc:`../start/installation`，LF 依赖按 LoongForge 的安装说明准备。示例使用 LIBERO Spatial、完整 GR00T checkpoint，以及与 checkpoint 匹配的视觉语言 backbone。

配置模型资源和输出目录，再组合示例配置。

.. code-block:: bash

	export EMBODIED_PATH="$(pwd)/examples/embodiment"
	export GR00T_CHECKPOINT="<checkpoint directory>"
	export GR00T_BACKBONE="<backbone directory>"
	export RLINF_LOG_PATH="<output directory>"

将占位符替换为本地目录。checkpoint 需要包含模型配置、权重和 processor 统计量。GR00T N1.6 使用 ``libero_panda`` 统计量，N1.7 使用 ``libero_sim`` 统计量。

选择引擎与模型
--------------

本仓库已内置 LoongForge 模型和训练后端，运行以下示例时无需设置 ``RLINF_EXT_MODULE``。

将 ``actor.model.model_type`` 设为 ``loongforge_<训练配置名>``。例如，GR00T N1.6 使用 ``loongforge_gr00t_n1_6``。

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

对于 FastWAM，``fastwam`` 选择 RLinf 内置实现，``loongforge_fastwam`` 选择 LoongForge 实现。

在 ``actor.loongforge_config`` 中将 ``distributed_strategy`` 设为 ``ddp`` 或 ``fsdp``。

``actor.loongforge_config`` 接受 LF 现有 ``TrainingArgs`` 字段。RLinf 的批量大小、优化器、随机种子和精度设置在配置入口映射一次。未知字段或相互冲突的显式设置会报错。HSDP、activation checkpointing、参数存储 dtype 和 FP8 使用 LF 字段及其默认值。

使用原生入口
------------

先查看实际组合结果，命令只输出配置。

.. code-block:: bash

	python examples/embodiment/train_embodied_agent.py --config-name loongforge_ppo_gr00t_n1d6 --cfg job

输出应包含 ``actor.training_backend: loongforge``、``actor.model.model_type: loongforge_gr00t_n1_6``、LIBERO Spatial 环境和 ``weight_syncer.type: bucket``。使用 N1.7 时，改选 ``examples/embodiment/config/loongforge_ppo_gr00t_n1d7.yaml``，并准备匹配的 checkpoint 与 backbone。

GPU 资源和 LIBERO 数据准备完成后，用原生启动器运行 PPO。

.. code-block:: bash

	bash examples/embodiment/run_embodiment.sh loongforge_ppo_gr00t_n1d6 LIBERO

启动器运行具身 runner，并使用所选 backend。worker 部署配置见 :doc:`../guides/launch-scale/index`。CPU 配置组合和单元测试不能证明完整 GPU 训练已通过。

扩展 LoongForge 模型
--------------------

在 LoongForge 中实现并注册模型。RLinf 为 actor、rollout、reference 或 expert 创建模型时，``get_model()`` 会向注册的构建函数传入模型配置和精度对应的 PyTorch dtype。LoongForge 的 policy 适配器负责把 RLinf 的请求转换为模型输入。

LoongForge 将 ``model_options`` 合并到 YAML 的模型配置中，再用模型原有的构造函数和权重加载器创建模型并加载权重。

模型根据 ``ObservationBatch`` 采样动作并返回采样记录，根据 ``ReplayRequest`` 重算已采样动作的概率密度。处理 ``SupervisedRequest`` 时，模型返回可反向传播的监督损失。使用 GAE 的 PPO 还需要模型输出 value。

图像处理、归一化、动作解码和 readout 归 LF 模型。通过 ``RLCapabilities`` 声明实际能力。actor 与 rollout 的模型结构、readout、动作维度和有效 LoRA 配置必须一致。模型构造完成后，在注入 adapter 和读取权重前，核对已保存 adapter 的目标集合。

``rlinf/hybrid_engines/loongforge/`` 下的 backend 转换 host 配置并调用 ``TorchEngine``。``rlinf/workers/actor/loongforge_actor_worker.py`` 组合现有算法方法与该 runtime。LF 引擎负责模型包装、AMP、优化器、梯度同步、驻留管理和 checkpoint 训练状态。RLinf 从 checkpoint 附加状态恢复 actor version 与算法状态。

``optimizer_step`` 返回梯度范数和当前学习率。调用者按算法要求的频率清除梯度并推进 scheduler。``completed_steps`` 记录更新尝试，``successful_steps`` 记录成功更新。

FluxVLA 与 dexbotic 的模型接入复用 RLinf 原生 FSDP 引擎。选择 LoongForge backend 后，LF 使用自身的 DDP/FSDP2 引擎执行训练。

通用 LF 协议没有 Q-function 操作，因此不支持通用 LF 模型使用 SAC/RLT。OPD 要求现有 OpenVLA teacher 操作，SFT co-training 要求 OpenPI 数据 loader。在线 LeRobot 监督要求模型声明 ``lerobot_supervised`` 能力。LF DMuon adapter 缺少参数子集梯度支持，因此拒绝 critic warmup 和 SAC/RLT component optimizer 组合。

单独注册 LoongForge 模型
-------------------------

在其他 RLinf 安装中加载 LoongForge 模型扩展时，在启动 driver 前设置以下环境变量。

.. code-block:: bash

   export RLINF_EXT_MODULE=loongforge.integrations.rlinf

driver 和各个 worker 都会调用扩展的 ``register()``。扩展通过 ``register_model()`` 注册模型构建函数。训练后端需要单独接入。

仅使用模型扩展时，在各模型配置中指定角色、设备和环境。例如，在 CPU 上构建不使用 LoRA 的 LIBERO actor 时，补充以下字段。

.. code-block:: yaml

   role: actor
   device: cpu
   env_type: libero
   load_to_device: false
   is_lora: false

启用 LoRA 时，原版 RLinf 在构建完成后注入 LoRA。使用本仓库的内置构建函数时，LoongForge 负责设备放置和 LoRA 注入。

在新进程中检查 RLinf 是否加载了扩展并识别 ``loongforge_pi05`` 模型类型。此检查只需 CPU，无需模型权重。

.. code-block:: bash

   python - <<'PY'
   import sys
   from rlinf.config import EMBODIED_MODEL, SupportedModel
   from rlinf.scheduler.cluster import load_user_extension_module

   load_user_extension_module()
   assert "loongforge.integrations.rlinf" in sys.modules
   assert SupportedModel("loongforge_pi05") in EMBODIED_MODEL
   PY
