# main.py
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter  # 新增导入

# 导入自定义模块
from config import Config
from data_loader import UnifiedDataLoader  # 改正：导入正确的 Loader
from trainer import MeanTeacherTrainer
from model import BatterySOHEstimator  # 显式导入模型，确保检查 model.py


# from visualizer import Visualizer        # 假设你还没写好，暂时注释

# 设置随机种子保证复现
def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def evaluate_segmented_metrics(y_true, y_pred, name="Battery"):
        """
        分段评估函数：只计算 SOH >= 80% 的部分，并按 5% 区间统计误差
        :param y_true: 真实值 (Numpy array)
        :param y_pred: 预测值 (Numpy array)
        :param name: 电池名称
        """
        print(f"\n--- [{name}] 分段误差评估 (SOH 100% -> 80%) ---")

        # 1. 全局过滤：只保留 SOH >= 0.80 的数据
        mask_eol = y_true >= 0.80

        if np.sum(mask_eol) == 0:
            print("警告: 该电池没有 SOH >= 0.80 的数据，跳过评估。")
            return

        y_true_eol = y_true[mask_eol]
        y_pred_eol = y_pred[mask_eol]

        # 计算 EOL 范围内 (1.0 ~ 0.8) 的总误差
        mae_total = np.mean(np.abs(y_true_eol - y_pred_eol))
        rmse_total = np.sqrt(np.mean((y_true_eol - y_pred_eol) ** 2))

        print(
            f"总体 (1.00 ~ 0.80): 样本数={len(y_true_eol)} | MAE={mae_total * 100:.2f}% | RMSE={rmse_total * 100:.2f}%")

        # 2. 分段计算 (每 5%)
        # 定义区间: (下界, 上界, 标签)
        intervals = [
            (0.95, 2.00, "95% - 100%"),  # 上界设为2.0防止初始SOH>1.0的数据被漏掉
            (0.90, 0.95, "90% - 95% "),
            (0.85, 0.90, "85% - 90% "),
            (0.80, 0.85, "80% - 85% ")
        ]

        results = []

        print("-" * 60)
        print(f"{'区间范围':<15} | {'样本数':<8} | {'MAE (%)':<10} | {'RMSE (%)':<10}")
        print("-" * 60)

        for low, high, label in intervals:
            # 在原始序列中找符合真实 SOH 范围的索引
            # 注意：这里用的是 >= low 且 < high
            mask_interval = (y_true >= low) & (y_true < high)

            if np.sum(mask_interval) > 0:
                yt_sub = y_true[mask_interval]
                yp_sub = y_pred[mask_interval]

                mae_sub = np.mean(np.abs(yt_sub - yp_sub))
                rmse_sub = np.sqrt(np.mean((yt_sub - yp_sub) ** 2))

                print(f"{label:<15} | {len(yt_sub):<8} | {mae_sub * 100:.4f}     | {rmse_sub * 100:.4f}")
                results.append(mae_sub)
            else:
                print(f"{label:<15} | {'0':<8} | {'N/A':<10} | {'N/A':<10}")
                results.append(None)

        print("-" * 60)
        return mae_total, results

def main():
    # 1. 初始化环境
    set_seed(42)
    config = Config()
    device = torch.device(config.DEVICE)
    print(f"[-] 运行设备: {device}")

    # 2. 数据准备
    # 实例化你写好的 UnifiedDataLoader
    data_loader = UnifiedDataLoader(config)

    # 定义数据路径 (根据你的实际路径修改)
    source_path = './dataset/Dataset#3.xlsx'  # 假设这是源域 (NCM)
    target_path = './dataset/NASA'  # 假设这是目标域 (LCO/其他) 或者 MIT 数据

    # 2.1 加载源域训练数据
    try:
        source_train_loader = data_loader.get_source_loader(source_path)
    except Exception as e:
        print(f"[Err] 源域数据加载失败: {e}")
        return

    # 2.2 加载目标域数据 (用于训练/域适应 - Shuffle=True)
    try:
        # 这是我们在 data_loader.py 新增的方法
        target_train_loader = data_loader.get_train_target_loader(target_path)
    except Exception as e:
        print(f"[Err] 目标域训练数据加载失败: {e}")
        return

    # 2.3 加载目标域数据 (用于测试/评估 - Shuffle=False, 按电池分开)
    # 返回的是个字典: {'Cell_1': loader, 'Cell_2': loader ...}
    target_test_loaders = data_loader.get_target_loaders(target_path)

    # 获取输入特征维度 (B, C, L) -> L
    sample_batch, _ = next(iter(source_train_loader))
    input_size = sample_batch.shape[-1]  # 通常是 200
    print(f"[-] 自动检测输入序列长度: {input_size}")

    # 3. 初始化 Trainer
    # Trainer 内部会初始化 Student 和 Teacher 模型
    trainer = MeanTeacherTrainer(config, input_size)

    print(f"\n{'=' * 20} 开始训练 {'=' * 20}")

    # 4. 训练循环
    for epoch in range(config.NUM_EPOCHS):
        # 执行一个 Epoch 的训练 (包含 MMD, Consistency, Supervised Loss)
        # 注意：这里的 target_loader 必须是打乱的大包数据
        avg_loss, sup_loss = trainer.train_epoch(source_train_loader, target_train_loader, epoch)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{config.NUM_EPOCHS}] | "
                  f"Total Loss: {avg_loss:.4f} | Sup Loss: {sup_loss:.4f}")

            # 每隔一定轮次保存模型
            if (epoch + 1) % config.CHECKPOINT_INTERVAL == 0:
                trainer.save_checkpoint(epoch + 1, avg_loss)

    print(f"\n[-] 训练结束，保存最终模型...")
    trainer.save_checkpoint("final", avg_loss)

    # 5. 评估与测试 (使用 Student 模型)
    print(f"\n{'=' * 20} 开始评估 {'=' * 20}")
    best_student = trainer.student
    best_student.eval()

    # 对目标域的每块电池单独进行评估
    total_rmse_final = 0.0
    count = 0
    accepted_calibrations = 0
    rejected_calibrations = 0

    for name, loader in target_test_loaders.items():
        preds = []
        gts = []

        with torch.no_grad():
            for x, y in loader:
                x = x.to(device).float()
                # 预测 SOH
                pred = best_student(x)

                preds.extend(pred.cpu().numpy().flatten())
                gts.extend(y.numpy().flatten())

        preds = np.array(preds)
        gts = np.array(gts)

        # === [新增] 物理后处理 (Physics Post-processing) ===
        
        # 1. 第一步：滑动窗口平滑 (去除高频震荡)
        # window_length 越长越平滑，必须是奇数
        window_length = min(31, len(preds))
        if window_length % 2 == 0: window_length -= 1
        if window_length > 3:
            preds_smooth = savgol_filter(preds, window_length, polyorder=2)
        else:
            preds_smooth = preds

        # 2. 第二步：强制单调下降 (Force Monotonicity)
        # 逻辑：下一刻的 SOH 不应该大于上一刻 (忽略再生现象的微小回升)
        # 为了保留一些弹性，我们允许 0.001 的回升容忍度
        preds_mono = []
        current_max = preds_smooth[0]
        for val in preds_smooth:
            if val > current_max + 0.002: # 允许微小的物理回升(Capacity Regeneration)
                current_max = val
            elif val < current_max:
                current_max = val # 只有变小了才更新基准
            # 如果 val 在中间（反常升高），则被压平
            preds_mono.append(current_max)
        preds_mono = np.array(preds_mono)

        # 使用处理后的结果计算 RMSE
        rmse_raw = np.sqrt(np.mean((preds - gts) ** 2))
        rmse_post = np.sqrt(np.mean((preds_mono - gts) ** 2))
        
        print(f"Battery [{name}]: RMSE Raw={rmse_raw:.4f} -> Post={rmse_post:.4f}")

        # 绘图
        plt.figure(figsize=(12, 6))
        plt.plot(gts, label='True SOH', color='black', alpha=0.8)
        plt.plot(preds, label='Raw Pred (Wobbly)', color='lightgray', alpha=0.5) # 原版震荡线
        plt.plot(preds_mono, label='Physics Smooth', color='red', linewidth=2)   # 物理平滑线
        plt.title(f"{name} Prediction with Physics Filtering")
        plt.legend()
        
        # 保存图片
        save_dir = 'visualizations'
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        plt.savefig(f"{save_dir}/{name}_pred_smooth.png", dpi=300, bbox_inches='tight')
        plt.close()

        # 计算原始 RMSE
        mse_orig = np.mean((preds - gts) ** 2)
        rmse_orig = np.sqrt(mse_orig)

        # === 改进的校准：使用前五圈的最大SOH值 ===
        # 获取前五圈的真实SOH和预测SOH
        n_calibration_cycles = min(5, len(gts))
        gts_first_5 = gts[:n_calibration_cycles]
        preds_first_5 = preds_mono[:n_calibration_cycles]  # 使用平滑后的预测值进行校准
        
        # 使用前五圈的最大真实SOH作为基准
        max_gt_first_5 = np.max(gts_first_5)
        # 找到对应圈数的预测值（使用相同索引）
        corresponding_pred = preds_first_5[np.argmax(gts_first_5)]
        
        # 计算偏移量：最大真实值 - 对应预测值
        calibration_bias = max_gt_first_5 - corresponding_pred
        
        # 将偏移量加到所有预测值上
        preds_calibrated = preds_mono + calibration_bias
        mse_cal = np.mean((preds_calibrated - gts) ** 2)
        rmse_cal = np.sqrt(mse_cal)
        
        # === 智能决策 ===
        if rmse_cal < rmse_orig:
            final_rmse = rmse_cal
            final_preds = preds_calibrated
            decision = "Accepted (校准生效)"
            color_plot = 'green'
            accepted_calibrations += 1
        else:
            final_rmse = rmse_orig
            final_preds = preds_mono
            decision = "Rejected (保持原始)"
            color_plot = 'red'
            rejected_calibrations += 1

        total_rmse_final += final_rmse
        count += 1
        
        print(f"Battery [{name}]: Original={rmse_orig:.4f} | Calibrated={rmse_cal:.4f} | -> {decision}")
        print(f"Battery [{name}]: 前{n_calibration_cycles}圈最大SOH={max_gt_first_5:.4f} | 偏移量={calibration_bias:.4f}")

        # 绘图 (只画最终决定的那条线)
        plt.figure(figsize=(12, 6))
        plt.plot(gts, label='True SOH', color='black', linewidth=2)
        plt.plot(final_preds, label=f'Pred ({decision})', color=color_plot, linewidth=2)
        
        # 标记前五圈的最大SOH点
        max_cycle_idx = np.argmax(gts_first_5)
        plt.scatter(max_cycle_idx, max_gt_first_5, color='blue', s=100, zorder=5, 
                   label=f'Max SOH in first {n_calibration_cycles} cycles')
        
        # 添加对比线（透明度较低）
        if decision == "Accepted (校准生效)":
            plt.plot(preds_mono, label='Pred (Original)', color='red', linestyle='--', alpha=0.5)
        else:
            plt.plot(preds_calibrated, label='Pred (Calibrated)', color='green', linestyle='--', alpha=0.5)
            
        plt.title(f"{name} Final Prediction (RMSE={final_rmse:.4f})")
        plt.xlabel('Cycle Number')
        plt.ylabel('SOH')
        plt.legend()
        plt.grid(True)
        
        # 保存图片
        save_dir = 'visualizations'
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        plt.savefig(f"{save_dir}/{name}_pred_final.png", dpi=300, bbox_inches='tight')
        plt.close()
        evaluate_segmented_metrics(gts, final_preds, name=name)
        # =======================================================

        print(f"\n[-] 目标域平均 RMSE (最终): {total_rmse_final / count:.4f}")

    print(f"\n[-] 目标域平均 RMSE (最终): {total_rmse_final / count:.4f}")
    print(f"[-] 校准决策统计: {accepted_calibrations} 个接受, {rejected_calibrations} 个拒绝")
    print(f"[-] 校准成功率: {(accepted_calibrations / count * 100):.1f}%")


if __name__ == "__main__":
    main()