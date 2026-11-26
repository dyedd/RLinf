用独立引擎训练 LoongForge 模型
==============================

选择 LoongForge backend，即可从 RLinf 原生具身入口训练 LF 注册的 policy。policy 是负责动作计算的模型。LoongForge 负责模型计算及 DDP/FSDP2 引擎，RLinf 负责环境交互、rollout、优势计算和算法更新。rollout 指模型与环境交互并收集训练轨迹的过程。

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

每个进程按配置从原生 registry 加载内置 ``loongforge`` backend 和通用 LF builder。选择内置 backend 和 builder 时，无需设置 ``RLINF_EXT_MODULE``。

两个示例使用 LIBERO 环境默认配置和 bucket 权重同步配置。模型选择与引擎的分布式策略分别配置。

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

``actor.training_backend`` 选择训练引擎，``actor.model.model_type`` 选择 RLinf 通用模型 builder。``loongforge_model_type`` 指定 LF registry 中的模型名称。名称区分大小写，例如 ``Gr00tN1d6`` 和 ``Gr00tN1d7``。在 ``actor.loongforge_config`` 中将 ``distributed_strategy`` 设为 ``ddp`` 或 ``fsdp``。

``actor.loongforge_config`` 接受 LF 现有 ``TrainingArgs`` 字段。RLinf 的批量大小、优化器、随机种子和精度设置在配置入口映射一次。未知字段或相互冲突的显式设置会报错。HSDP、activation checkpointing、参数存储 dtype 和 FP8 使用 LF 字段及其默认值。

使用原生入口
------------

先查看实际组合结果，命令只输出配置。

.. code-block:: bash

	python examples/embodiment/train_embodied_agent.py --config-name loongforge_ppo_gr00t_n1d6 --cfg job

输出应包含 ``actor.training_backend: loongforge``、``actor.model.model_type: loongforge``、LIBERO Spatial 环境和 ``weight_syncer.type: bucket``。使用 N1.7 时，改选 ``examples/embodiment/config/loongforge_ppo_gr00t_n1d7.yaml``，并准备匹配的 checkpoint 与 backbone。

GPU 资源和 LIBERO 数据准备完成后，用原生启动器运行 PPO。

.. code-block:: bash

	bash examples/embodiment/run_embodiment.sh loongforge_ppo_gr00t_n1d6 LIBERO

启动器运行具身 runner，并使用所选 backend。worker 部署配置见 :doc:`../guides/launch-scale/index`。CPU 配置组合和单元测试不能证明完整 GPU 训练已通过。

扩展 LoongForge 模型
--------------------

在 LF 中实现并注册模型计算。RLinf 的 ``rlinf/models/embodiment/loongforge/policy.py`` 只将 host policy 字段翻译成 LF 请求。actor、rollout 和冻结 reference 使用同一个 builder。actor 执行训练更新，reference 提供算法需要的冻结模型计算。

模型需要实现算法实际使用的操作。``ObservationBatch`` 请求采样，结果包含动作与完整记录。``ReplayRequest`` 重算记录中同一动作的概率密度。``SupervisedRequest`` 返回保留梯度的监督 loss。使用 GAE 的 PPO 还需要 value 输出。SFT loss 或确定性动作预测本身不能提供 PPO 所需的采样和重算。

图像处理、归一化、动作解码和 readout 归 LF 模型。通过 ``RLCapabilities`` 声明实际能力。actor 与 rollout 的模型结构、readout、动作维度和有效 LoRA 配置必须一致。模型构造完成后，在注入 adapter 和读取权重前，核对已保存 adapter 的目标集合。

``rlinf/hybrid_engines/loongforge/`` 下的 backend 转换 host 配置并调用 ``TorchEngine``。``rlinf/workers/actor/loongforge_actor_worker.py`` 组合现有算法方法与该 runtime。LF 引擎负责模型包装、AMP、优化器、梯度同步、驻留管理和 checkpoint 训练状态。RLinf 从 checkpoint 附加状态恢复 actor version 与算法状态。

``optimizer_step`` 返回梯度范数和当前学习率。调用者按算法要求的频率清除梯度并推进 scheduler。``completed_steps`` 记录更新尝试，``successful_steps`` 记录成功更新。

FluxVLA 与 dexbotic 的模型接入复用 RLinf 原生 FSDP 引擎。选择 LoongForge backend 后，LF 使用自身的 DDP/FSDP2 引擎执行训练。

验证接入
--------

宿主接入用例归 ``tests/unit_tests/test_loongforge_integration.py``，policy 字段翻译用例归 ``test_loongforge_policy.py``。外部 HF loader fixture 共用 ``loongforge_fixtures.py``。测试执行真实 LF 模型与协议，只替换外部 backbone loader 和硬件、进程边界。

两个包安装完成后，运行宿主测试。

.. code-block:: bash

	CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD:$PWD/tests/unit_tests" python -m pytest -q tests/unit_tests/test_loongforge_integration.py tests/unit_tests/test_loongforge_policy.py

LF 模型和引擎测试保留在 LoongForge，不导入 RLinf。CPU 测试覆盖 policy 采样与重算、监督损失的反向传播、LoRA、配置和引擎更新。完整 backbone 加载、GPU 训练、模拟器交互、Ray 执行、FP8 kernel 和真实 DMuon kernel 需要单独验证运行结果。

通用 LF 协议没有 Q-function 操作，因此不支持通用 LF 模型使用 SAC/RLT。OPD 要求现有 OpenVLA teacher 操作，SFT co-training 要求 OpenPI 数据 loader。在线 LeRobot 监督要求模型声明 ``lerobot_supervised`` 能力。LF DMuon adapter 缺少参数子集梯度支持，因此拒绝 critic warmup 和 SAC/RLT component optimizer 组合。
