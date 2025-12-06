import torch
import os


class Config:
    # ==============================
    # 1. 路径设置 (切换到 NASA)
    # ==============================
    # 源域使用 B0005
    SOURCE_FILE = './dataset/NASA/B0005.mat'
    # 目标域使用 B0006 (或其他)
    TARGET_FILE = './dataset/NASA/B0006.mat'

    # ... 其他参数保持不变 ...
    # 目录配置 (Trainer需要的路径)
    CHECKPOINT_DIR = './checkpoints'  # 检查点保存路径
    LOG_DIR = './logs'  # 日志路径
    RESULT_DIR = './visualizations'  # 结果图片路径

    # ==============================
    # 2. 训练流程控制 (解决本次报错的核心)
    # ==============================
    # [Early Stopping 参数] - 解决 AttributeError: PATIENCE / MIN_EPOCHS
    PATIENCE = 20  # 容忍度：如果验证集 Loss 连续 20 个 Epoch 不下降，则停止训练
    MIN_EPOCHS = 50  # 最小训练轮数：前 50 个 Epoch 即使效果不好也不停止

    # [Checkpoint 参数] - 解决 AttributeError: CHECKPOINT_INTERVAL
    CHECKPOINT_INTERVAL = 10  # 每隔 10 个 Epoch 保存一次检查点文件

    # [Resume 参数] - 解决 AttributeError: RESUME_TRAINING
    RESUME_TRAINING = False  # 是否从断点恢复训练

    # 其他训练控制
    SAVE_INTERVAL = 10  # (备用) 保存频率
    LOG_INTERVAL = 10  # (备用) 日志打印频率

    # ==============================
    # 3. 设备设置
    # ==============================
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def get_device():
        return torch.device(Config.DEVICE)

    # ==============================
    # 4. 电池数据预处理参数
    # ==============================
    MIN_VOLTAGE = 3.5
    MAX_VOLTAGE = 4.2
    VOLTAGE_WINDOW = 100
    VOLTAGE_INTERVAL = 10

    # ==============================
    # 5. 模型结构参数
    # ==============================
    INPUT_SIZE = 128
    JL_CNN_HIDDEN_DIM = 64
    JL_PROJECTION_DIM = 32

    # ==============================
    # 6. 集成学习 (Ensemble) 参数
    # ==============================
    NUM_MODELS = 5
    MODEL_SELECTION_THRESHOLD = 0.1

    # ==============================
    # 7. 训练与优化器参数
    # ==============================
    # 基础参数 - 解决 AttributeError: NUM_EPOCHS 等
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001
    NUM_EPOCHS = 150  # 总训练轮数
    WEIGHT_DECAY = 1e-4

    # Adam 优化器参数
    BETA1 = 0.9
    BETA2 = 0.999

    # ==============================
    # 8. 半监督与迁移学习参数
    # ==============================
    NOISE_LEVEL = 0.02
    SEMI_SUPERVISED_WEIGHT = 0.5
    SEMI_SUPERVISED_RATIO = 0.5
    DOMAIN_LOSS_WEIGHT = 0.1

    # ==============================
    # 9. 自动初始化目录 (防止文件夹不存在报错)
    # ==============================
    @staticmethod
    def init_dirs():
        os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(Config.LOG_DIR, exist_ok=True)
        os.makedirs(Config.RESULT_DIR, exist_ok=True)


# 在被引用时自动创建目录
Config.init_dirs()