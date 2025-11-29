import torch

class Config:
    # ================= 数据预处理参数 =================
    VOLTAGE_WINDOW = 500  # mV
    VOLTAGE_INTERVAL = 10  # mV
    MIN_VOLTAGE = 3.0  # V
    MAX_VOLTAGE = 4.2  # V

    # ================= JL CNN 模型结构参数 (补全部分) =================
    JL_CNN_HIDDEN_DIM = 128  # 隐藏层维度
    JL_PROJECTION_DIM = 64   # JL投影层维度

    # ================= 训练超参数 =================
    NUM_MODELS = 3          # 集成模型数量
    BATCH_SIZE = 16         # 批次大小
    LEARNING_RATE = 0.0001  # 初始学习率
    NUM_EPOCHS = 500        # 训练轮数
    MIN_EPOCHS = 50         # 最小训练轮数
    
    # ================= 半监督与域迁移参数 (补全部分) =================
    SEMI_SUPERVISED_RATIO = 0.3   # 目标域数据中作为"有标签"使用的比例
    SEMI_SUPERVISED_WEIGHT = 0.5  # 半监督一致性损失的权重
    DOMAIN_LOSS_WEIGHT = 0.1      # MMD域迁移损失的权重
    NOISE_LEVEL = 0.01            # 一致性正则化的噪声水平

    # ================= 优化与早停参数 =================
    VALIDATION_SPLIT = 0.2
    EARLY_STOPPING_THRESHOLD = 0.05
    PATIENCE = 20           # 早停耐心值
    WEIGHT_DECAY = 1e-4     # L2正则化
    BETA1 = 0.9
    BETA2 = 0.999

    # ================= 系统与设备参数 =================
    MODEL_SELECTION_THRESHOLD = 0.05
    SAVE_INTERVAL = 100     # 模型保存间隔
    PLOT_INTERVAL = 100     # 绘图间隔
    
    # 路径配置
    CHECKPOINT_DIR = "checkpoints"
    CHECKPOINT_INTERVAL = 100
    RESUME_TRAINING = False # 调试时建议设为 False，避免加载旧的不匹配的模型

    @staticmethod
    def get_device():
        """获取可用的计算设备"""
        if torch.cuda.is_available():
            return torch.device('cuda')
        return torch.device('cpu')

    # 初始化 DEVICE 属性
    DEVICE = get_device.__func__()

    USE_DOMAIN_ADAPTATION = True  # 是否使用 MMD 域适应
    USE_SEMI_SUPERVISED = True    # 是否使用半监督 (一致性正则化)
    
    # 这里的 RATIO 将在实验循环中动态修改
    SEMI_SUPERVISED_RATIO = 0.1   # 默认 10% 标签