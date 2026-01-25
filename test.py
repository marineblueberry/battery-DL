# --- START OF FILE ablation_study.py ---
import torch
from config import Config
from data_loader import BatteryDataLoader
from trainer import MeanTeacherTrainer


def run_ablation(name, overrides, epochs=30):
    print(f"\n{'=' * 10} 开始消融实验: {name} {'=' * 10}")

    # 1. 实例化配置
    cfg = Config()

    # 2. 应用覆盖参数
    for k, v in overrides.items():
        setattr(cfg, k, v)

    # 为了快速排查，减少 Epoch 和 Patience
    cfg.NUM_EPOCHS = epochs

    # 3. 准备数据
    loader = BatteryDataLoader(cfg)
    # 请确保路径正确
    data_dict = loader.prepare_data(
        source_file='./dataset/Dataset#3.xlsx',
        target_file='./dataset/Dataset#5.xlsx'
    )
    src_dl, tgt_dl = loader.create_data_loaders(data_dict)
    input_size = next(iter(src_dl))[0].shape[-1]

    # 4. 训练
    trainer = MeanTeacherTrainer(cfg, input_size)

    print(f"配置: Sup={cfg.LAMBDA_SUP}, MMD={cfg.LAMBDA_MMD}, Recon={cfg.LAMBDA_RECON}")

    for epoch in range(epochs):
        loss, sup_loss = trainer.train_epoch(src_dl, tgt_dl, epoch)
        # 只打印最后几个 epoch
        if epoch >= epochs - 5:
            print(f"Epoch {epoch}: Total={loss:.4f}, Sup={sup_loss:.4f}")

    # 简单测试一下预测值是否有方差（不是直线）
    trainer.student.eval()
    sample_data = next(iter(tgt_dl))[0].to(trainer.device).float()
    with torch.no_grad():
        preds = trainer.student(sample_data).cpu().numpy().flatten()

    print(f"预测样本: {preds[:5]}")
    print(f"预测标准差 (Std): {preds.std():.6f}")
    if preds.std() < 0.001:
        print("❌ 结果：坍塌为直线")
    else:
        print("✅ 结果：有波动 (正常)")


if __name__ == "__main__":
    # 实验 1: 仅监督学习 (Baseline)
    # 如果这里也是直线，说明模型结构或数据处理有问题
    run_ablation("Baseline (Sup Only)", {
        'LAMBDA_SUP': 1.0,
        'LAMBDA_CONS': 0.0,
        'LAMBDA_MMD': 0.0,
        'LAMBDA_PHY': 0.0,
        'LAMBDA_RECON': 0.0,
        'LAMBDA_DERIV': 0.0
    })

    # 实验 2: 监督 + 重构 (检查Decoder是否干扰)
    run_ablation("Sup + Recon", {
        'LAMBDA_SUP': 1.0,
        'LAMBDA_RECON': 0.1,
        'LAMBDA_MMD': 0.0
    })

    # 实验 3: 监督 + MMD (检查域适应是否过强)
    # 注意：MMD 在前20个epoch通常是0，所以为了测试，
    # 你可能需要去 trainer.py 把 warm-up 暂时去掉，或者跑更多 epoch
    run_ablation("Sup + MMD", {
        'LAMBDA_SUP': 1.0,
        'LAMBDA_MMD': 0.1,
        'LAMBDA_RECON': 0.0
    })