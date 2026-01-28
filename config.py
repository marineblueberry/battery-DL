class Config:
    # 数据预处理参数
    VOLTAGE_WINDOW = 500  # mV
    VOLTAGE_INTERVAL = 10  # mV
    MIN_VOLTAGE = 3.0  # V
    MAX_VOLTAGE = 4.2  # V

    # 模型参数
    NUM_MODELS = 1  # 集成模型数量
    BATCH_SIZE = 64  # 减小批次大小
    LEARNING_RATE = 0.0001  # 降低学习率
    NUM_EPOCHS = 200
    MIN_EPOCHS = 500

    # 训练参数
    DOMAIN_LOSS_WEIGHT = 0.1
    VALIDATION_SPLIT = 0.2
    EARLY_STOPPING_THRESHOLD = 0.05
    PATIENCE = 20  # 增加早停耐心值

    # 优化器参数
    WEIGHT_DECAY = 1e-4  # L2正则化
    BETA1 = 0.9
    BETA2 = 0.999

    # 模型选择参数
    MODEL_SELECTION_THRESHOLD = 0.05

    # 设备配置
    @staticmethod
    def get_device():
        """获取可用的计算设备，按照 CUDA > CPU 的优先级"""
        import torch

        if torch.cuda.is_available():
            return 'cuda'
        else:
            return 'cpu'  # 暂时不使用 MPS，因为它可能导致某些操作的兼容性问题

    DEVICE = get_device.__func__()  # 静态方法调用

    # 数据增强参数
    NOISE_LEVEL = 0.01

    # 模型保存参数
    SAVE_INTERVAL = 100  # 每隔多少轮保存一次模型

    # 可视化参数
    PLOT_INTERVAL = 100  # 每隔多少轮绘制一次训练曲线

    # 检查点配置
    CHECKPOINT_DIR = "checkpoints"
    CHECKPOINT_INTERVAL = 100  # 每隔多少轮保存一次检查点
    RESUME_TRAINING = True  # 是否从检查点恢复训练

    # 物理损失参数
    PHYSICS_LOSS_WEIGHT = 0.1  # 物理约束损失权重
    Q_MAX = 2.0  # 电池最大容量 (Ah) - 需要根据数据集调整

    # 半监督参数
    SEMI_SUPERVISED_WEIGHT = 0.5  # 半监督损失权重
    CONFIDENCE_THRESHOLD = 0.95  # 伪标签置信度阈值

    # 注意力机制参数
    ATTENTION_HEADS = 4
    ATTENTION_LAYERS = 2

    # === 模型结构参数 ===
    USE_DUAL_CHANNEL = False  # 开启双通道 (Voltage, IC/dQdV)
    INPUT_CHANNELS = 2 if USE_DUAL_CHANNEL else 1
    USE_ATTENTION = True  # 开启 CBAM 注意力
    SEQUENCE_LENGTH = 20  # 序列长度，用于滑动窗口切片

    # === Mean Teacher 半监督参数 ===
    EMA_DECAY = 0.999  # 教师模型权重的衰减率 (Alpha)
    CONSISTENCY_WEIGHT = 1.0  # 一致性损失的最大权重
    CONSISTENCY_RAMPUP = 50  # 权重从0爬升到最大值所需的 Epoch 数 (避免前期崩塌)

    # === 物理损失参数 ===
    PHYSICS_WEIGHT = 0.5  # 物理损失权重
    Q_MAX = 2.0  # 电池额定容量 (归一化时用到)
    
    # === 新增：重构和导数约束参数 ===
    RECON_LOSS_WEIGHT = 0.1  # 重构损失权重
    DERIVATIVE_LOSS_WEIGHT = 0.05  # 导数约束权重

    TRAINING_MODE = 'general'

    LAMBDA_SUP = 5.0  # (自测时是100，跨域建议降到10~50)

    # 2. 域适应损失 (MMD)：开启！
    # 这是拉近两个域距离的关键。权重 0.5 比较适中。
    LAMBDA_MMD = 1

    # 3. 一致性损失 (Consistency)：开启！
    # 强迫模型对加了噪声的目标域数据输出一致的结果。
    LAMBDA_CONS = 0.1

    # 4. 物理/导数约束：辅助
    # 在没有 Label 的情况下，物理约束能防止预测曲线"飞上天"
    # === [实验控制核心] 导数约束策略 ===
    # 选项:
    # 'none'    -> Group A: 完全不加导数约束 (Baseline)
    # 'static'  -> Group B: 全局施加导数约束 (传统做法)
    # 'dynamic' -> Group C: 仅在低SOH施加约束 (本文创新点)
    DERIV_STRATEGY = 'dynamic'

    # 导数损失的权重
    LAMBDA_DERIV = 0.05

    # 动态策略的阈值 (SOH < 0.92 时认为进入非线性区，开启约束)
    DERIV_THRESHOLD = 0.92

    LAMBDA_PHY = 0.1  # 物理单调性（防震荡，给一点点）
    LAMBDA_RECON = 0.1  # 重构损失（辅助特征提取）

    # 调试模式：打印详细 Loss 组成
    DEBUG_LOSS_DETAILS = True
