import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.signal import savgol_filter

# 导入你的项目模块
from config import Config
from data_loader import UnifiedDataLoader
from model import BatterySOHEstimator


def calculate_ic(q_curve, voltage_steps=200, v_min=3.0, v_max=4.2):
    """
    辅助函数：将容量曲线 Q(v) 转换为 IC 曲线 dQ/dV
    """
    # 简单的差分计算 IC
    # 注意：这里的 q_curve 是 (200,) 的数组
    dq = np.gradient(q_curve)
    dv = (v_max - v_min) / voltage_steps
    ic = dq / dv

    # 为了绘图美观，可以稍微平滑一下
    try:
        ic = savgol_filter(ic, 15, 2)
    except:
        pass
    return ic


def evaluate_and_plot(model_path, target_data_path, dataset_name="Target"):
    # 1. 初始化配置和环境
    config = Config()
    device = torch.device(config.DEVICE)
    print(f"[-] Loading model from: {model_path}")

    # 2. 加载数据
    # 注意：这里我们使用 get_target_loaders 获取按电池分类的数据
    data_loader = UnifiedDataLoader(config)
    try:
        # 假设输入是 200 维
        input_size = 200
        target_loaders = data_loader.get_target_loaders(target_data_path)
    except Exception as e:
        print(f"[Err] 数据加载失败: {e}")
        return

    # 3. 加载模型
    model = BatterySOHEstimator(input_size, device).to(device)
    try:
        checkpoint = torch.load(model_path, map_location=device)
        # 兼容只保存了 state_dict 或保存了整个 checkpoint 的情况
        if 'student_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['student_state_dict'])
        else:
            model.load_state_dict(checkpoint)
    except Exception as e:
        print(f"[Err] 模型加载失败: {e}")
        return

    model.eval()

    # 创建保存图片的目录
    save_dir = "evaluation_results"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    print(f"\n{'=' * 20} 开始评估 {dataset_name} {'=' * 20}")

    total_mse = 0
    total_mae = 0
    total_samples = 0

    # 遍历每一块电池
    for cell_name, loader in target_loaders.items():
        cell_preds = []
        cell_gts = []

        # 用于保存部分样本以绘制 IC 曲线对比
        sample_indices_to_plot = [0, len(loader) // 2, len(loader) - 1]  # 选开头、中间、结尾三个点
        saved_samples = []

        with torch.no_grad():
            for i, (x, y) in enumerate(loader):
                x = x.to(device).float()  # (B, 1, 200)
                y_true = y.float().numpy()

                # 前向传播：同时获取 SOH 预测和 重构曲线
                # 注意：model.forward 需要设置 return_recon=True
                # 如果你的 model.py 的 forward 默认没有这个参数，请确保它像下面这样调用：
                soh_pred, x_recon, _ = model(x, return_recon=True, extract_features=True)

                soh_pred = soh_pred.cpu().numpy()
                x_recon = x_recon.cpu().numpy()  # (B, 1, 200)
                x_true = x.cpu().numpy()  # (B, 1, 200)

                cell_preds.extend(soh_pred.flatten())
                cell_gts.extend(y_true.flatten())

                # 收集用于画 IC 对比图的样本
                current_batch_size = x.shape[0]
                for batch_idx in range(current_batch_size):
                    global_idx = i * config.BATCH_SIZE + batch_idx
                    if global_idx in sample_indices_to_plot:
                        saved_samples.append({
                            'idx': global_idx,
                            'soh_true': y_true[batch_idx].item(),
                            'soh_pred': soh_pred[batch_idx].item(),
                            'q_true': x_true[batch_idx, 0, :],
                            'q_recon': x_recon[batch_idx, 0, :]
                        })

        # --- 计算该电池的误差 ---
        cell_preds = np.array(cell_preds)
        cell_gts = np.array(cell_gts)

        # 简单物理平滑（可选）
        window = min(31, len(cell_preds))
        if window % 2 == 0: window -= 1
        if window > 3:
            cell_preds_smooth = savgol_filter(cell_preds, window, 2)
        else:
            cell_preds_smooth = cell_preds

        mae = np.mean(np.abs(cell_preds_smooth - cell_gts))
        rmse = np.sqrt(np.mean((cell_preds_smooth - cell_gts) ** 2))

        total_mae += mae * len(cell_preds)
        total_mse += (rmse ** 2) * len(cell_preds)
        total_samples += len(cell_preds)

        print(f"电池 [{cell_name}]: MAE={mae * 100:.2f}%, RMSE={rmse * 100:.2f}%")

        # --- 绘图 1: SOH 预测对比 ---
        plt.figure(figsize=(10, 5))
        plt.plot(cell_gts, label='True SOH', color='black', linewidth=2)
        plt.plot(cell_preds_smooth, label='Pred SOH', color='red', linestyle='--')
        plt.title(f"{cell_name} SOH Prediction (RMSE={rmse * 100:.2f}%)")
        plt.xlabel("Cycle")
        plt.ylabel("SOH")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(f"{save_dir}/{cell_name}_SOH.png")
        plt.close()

        # --- 绘图 2: IC 曲线重构对比 (重点) ---
        if saved_samples:
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            fig.suptitle(f"{cell_name} IC Curve Reconstruction Analysis", fontsize=16)

            # 电压轴 (假设范围是 3.0-4.2V，这里根据你的 config 调整)
            # 注意：这里需要和你 check_data.py 里的插值范围一致
            # 如果是 LFP (MIT) 可能是 2.0-3.6，如果是 NCM 可能是 3.0-4.2
            # 简单起见我们用索引代替电压，或者写死一个通用范围
            voltages = np.linspace(config.MIN_VOLTAGE, config.MAX_VOLTAGE, 200)

            for i, sample in enumerate(saved_samples[:3]):  # 最多画3个
                ax = axes[i]

                # 计算 IC 曲线 (dQ/dV)
                ic_true = calculate_ic(sample['q_true'])
                ic_recon = calculate_ic(sample['q_recon'])

                ax.plot(voltages, ic_true, label='True IC', color='blue', linewidth=2)
                ax.plot(voltages, ic_recon, label='Recon IC', color='orange', linestyle='--', linewidth=2)

                ax.set_title(f"Cycle {sample['idx']} (SOH: {sample['soh_true']:.2f})")
                ax.set_xlabel("Voltage (approx)")
                ax.set_ylabel("dQ/dV (Ah/V)")
                ax.grid(True, alpha=0.3)
                if i == 0: ax.legend()

            plt.tight_layout()
            plt.savefig(f"{save_dir}/{cell_name}_IC_Recon.png")
            plt.close()

    # --- 全局统计 ---
    avg_mae = total_mae / total_samples
    avg_rmse = np.sqrt(total_mse / total_samples)

    print(f"\n{'=' * 20} 最终统计 {'=' * 20}")
    print(f"总样本数: {total_samples}")
    print(f"平均 MAE: {avg_mae * 100:.4f}%")
    print(f"平均 RMSE: {avg_rmse * 100:.4f}%")
    print(f"结果图片已保存至: {save_dir}/")


if __name__ == "__main__":
    # 使用示例：
    # 1. 你的模型 checkpoint 路径
    model_ckpt = "checkpoints/checkpoint_epoch_final.pt"

    # 2. 你想测试的数据集路径 (例如 MIT 数据)
    target_data = "./dataset/NASA/B0007.mat"

    # 3. 运行评估
    # 如果没有找到文件，请修改上面的路径
    if os.path.exists(model_ckpt) and os.path.exists(target_data):
        evaluate_and_plot(model_ckpt, target_data, dataset_name="MIT_LFP")
    else:
        print("请修改脚本中的 model_ckpt 和 target_data 路径为实际路径！")