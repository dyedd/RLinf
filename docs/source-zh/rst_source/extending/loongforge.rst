用独立引擎训练 LoongForge 模型
==============================

选择 LoongForge backend，即可从 RLinf 原生具身入口训练 LF 注册的 policy。policy 是负责动作计算的模型。LoongForge 负责模型组网、张量级 RL readout 及 DDP/FSDP2 引擎，RLinf 负责环境交互、观测与动作适配、rollout、优势计算和算法更新。rollout 指模型与环境交互并收集训练轨迹的过程。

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

本仓库已在 ``rlinf/models/embodiment/loongforge/`` 与 ``rlinf/hybrid_engines/loongforge/`` 中内置 LoongForge 模型适配层和训练后端。在同一 Python 环境中安装 LoongForge 后，RLinf 会自动读取 LoongForge 的 ``MODEL_CONFIG_REGISTRY`` 并注册全部 ``loongforge_<训练配置名>`` 模型。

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

原生 RL 策略与动作投影 PPO
--------------------------

RLinf 会按已注册模型类自动区分原生 RL 路径与通用动作投影 PPO 路径：

.. list-table::
   :header-rows: 1
   :widths: 28 32 40

   * - 模式
     - 模型系列
     - RLinf 配置说明
   * - 原生 Flow-SDE RL
     - GR00T N1.6、GR00T N1.7、DreamZero
     - 需提供 ``model_path``、``action_dim``、``num_action_chunks`` 和 ``embodiment_tag``。DreamZero 使用 ``loongforge_ppo_dreamzero_5b.yaml``，由 RLinf 解析宿主权重与分词器路径。
   * - 动作投影 PPO
     - Pi0.5、XVLA、VLDA、FastWAM、LingBot VA、LingBot VLA V2、Cosmos3、Wall-OSS、VPP2、GigaBrain
     - 由 ``rlinf/models/embodiment/loongforge/action_policy.py`` 中的 ``ActionPolicy`` 实现，需设置 ``algorithm.logprob_type=chunk_level``、``algorithm.reward_type=chunk_level`` 和 ``actor.model.is_lora=false``。

在动作投影模式下，RLinf 冻结预测器主干，在每步去噪的动作输出投影上注入独立高斯探索噪声，仅训练动作输出层与可选价值头。可通过 ``rl_head_config.noise_level``\ （默认 0.1）和 ``rl_head_config.add_value_head``\ （默认开启）调整探索与价值头配置。各模型仍需对应预处理资源，例如 Wall-OSS 的分词器目录、GigaBrain 的归一化统计文件，以及 VPP2 的配对清单目录。

使用原生入口
------------

先查看实际组合结果，命令只输出配置。

.. code-block:: bash

	python examples/embodiment/train_embodied_agent.py --config-name loongforge_ppo_gr00t_n1d6 --cfg job

输出应包含 ``actor.training_backend: loongforge``、``actor.model.model_type: loongforge_gr00t_n1_6``、LIBERO Spatial 环境和 ``weight_syncer.type: bucket``。使用 N1.7 时，改选 ``examples/embodiment/config/loongforge_ppo_gr00t_n1d7.yaml`` 并准备匹配的 checkpoint 与 backbone；使用 DreamZero 5B 时，改选 ``examples/embodiment/config/loongforge_ppo_dreamzero_5b.yaml``。

GPU 资源和 LIBERO 数据准备完成后，用原生启动器运行 PPO。

.. code-block:: bash

	bash examples/embodiment/run_embodiment.sh loongforge_ppo_gr00t_n1d6 LIBERO

启动器运行具身 runner，并使用所选 backend。worker 部署配置见 :doc:`../guides/launch-scale/index`。仅在 CPU 上组合配置无法验证完整 GPU 训练流程。

扩展 LoongForge 模型
--------------------

在 LoongForge 中实现并注册模型。RLinf 为 actor、rollout、reference 或 expert 创建模型时，``get_model()`` 通过 ``rlinf/models/embodiment/loongforge/builder.py`` 选择原生 RL 构造、动作投影包装或普通配方构造，并完成设备放置与 LoRA 注入。

LoongForge 模型实现 ``loongforge.models.embodied.rl.interface`` 定义的纯张量协议。模型根据 ``ObservationBatch`` 采样动作并返回采样记录，根据 ``ReplayRequest`` 重算概率密度，根据 ``SupervisedRequest`` 返回可微监督损失，根据 ``VelocityRequest`` 输出全宽原始速度预测。

环境观测映射、夹爪符号转换、旧对数概率校验、环境动作噪声和 NFT 速度转换均由 ``rlinf/models/embodiment/loongforge/policy.py`` 维护。模型通过 ``RLCapabilities`` 声明自身能力，RLinf 在 ``rlinf/models/embodiment/loongforge/capabilities.py`` 中结合宿主预处理能力执行校验。actor 与 rollout 的模型结构、readout、动作维度和有效 LoRA 配置必须一致。

``rlinf/hybrid_engines/loongforge/`` 下的 backend 转换 host 配置并调用 ``loongforge.engines.torch.runner`` 中的 ``TorchEngine``。``rlinf/workers/actor/loongforge_actor_worker.py`` 组合现有算法方法与该 runtime。LF 引擎负责模型包装、AMP、优化器、梯度同步、驻留管理和 checkpoint 训练状态。RLinf 从 checkpoint 附加状态恢复 actor version 与算法状态。

``optimizer_step`` 返回梯度范数和当前学习率。调用者按算法要求的频率清除梯度并推进 scheduler。``completed_steps`` 记录更新尝试，``successful_steps`` 记录成功更新。

FluxVLA 与 dexbotic 的模型接入复用 RLinf 原生 FSDP 引擎。选择 LoongForge backend 后，LF 使用自身的 DDP/FSDP2 引擎执行训练。

通用 LF 协议没有 Q-function 操作，因此不支持通用 LF 模型使用 SAC/RLT。OPD 要求现有 OpenVLA teacher 操作，SFT co-training 要求 OpenPI 数据 loader。在线 LeRobot 监督要求宿主具备对应的 LeRobot 预处理支持。LF DMuon adapter 缺少参数子集梯度支持，因此拒绝 critic warmup 和 SAC/RLT component optimizer 组合。

验证接入配置
------------

运行以下本地 CPU 检查，确认 RLinf 已自动发现 LoongForge 模型配方并选中 LoongForge actor worker：

.. code-block:: bash

	python -c "from omegaconf import OmegaConf; from rlinf.models.embodiment.loongforge import get_recipes; from rlinf.workers.actor import get_actor_worker; cfg = OmegaConf.create({'runner': {'task_type': 'embodied'}, 'actor': {'training_backend': 'loongforge'}, 'algorithm': {'loss_type': 'actor_critic'}}); print(len(get_recipes()), get_actor_worker(cfg).__name__)"

命令会输出发现的 LoongForge 配方数量与 ``LoongForgeEmbodiedActor``。
