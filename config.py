class Config:
    # 数据预处理参数
    VOLTAGE_WINDOW = 500  # mV
    VOLTAGE_INTERVAL = 10  # mV
    MIN_VOLTAGE = 3.0  # V
    MAX_VOLTAGE = 4.2  # V

    # 模型参数
    NUM_MODELS = 3  # 集成模型数量
    BATCH_SIZE = 16  # 减小批次大小
    LEARNING_RATE = 0.0001  # 降低学习率
    NUM_EPOCHS = 500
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

        # 详细的GPU检测和信息输出
        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            print(f"发现 {device_count} 个可用的GPU设备")
            for i in range(device_count):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            return 'cuda'
        else:
            print("未发现可用的CUDA设备，将使用CPU")
            # 检查CUDA是否安装但不可用
            try:
                import subprocess
                result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
                if result.returncode == 0:
                    print("警告: NVIDIA驱动已安装但PyTorch无法使用GPU，可能是PyTorch版本不匹配CUDA版本")
            except:
                pass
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
