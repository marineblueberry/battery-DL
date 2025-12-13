import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# 引入项目模块
from config import Config
from data_loader import BatteryDataLoader
from jl_cnn_semi_supervised import ResNetJLCNN, SemiSupervisedTrainer

# ==========================================
# 1. 定义你的4个数据集 (映射为 #1-#4)
# ==========================================
DATASETS = [
    {'id': '#1', 'name': 'CX2_16', 'path': './dataset/CALCE/CX2_16'},
    {'id': '#2', 'name': 'NASA5', 'path': './dataset/NASA/B0005.mat'},
    {'id': '#3', 'name': 'dataset3', 'path': './dataset/Dataset#3.xlsx'},
    {'id': '#4', 'name': 'dataset5', 'path': './dataset/Dataset#5.xlsx'},
]


class MatrixExperiment:
    def __init__(self):
        self.config = Config()
        # 为了演示，如果电脑慢可以把 Epoch 改小 (比如 50)，正式跑建议 100+
        self.config.NUM_EPOCHS = 150
        self.device = Config.get_device()
        self.loader = BatteryDataLoader(self.config)

    def run_pair(self, source_cfg, target_cfg):
        """运行单对实验: Source -> Target"""
        print(
            f"\n[实验] 源域: {source_cfg['name']} ({source_cfg['id']}) -> 目标域: {target_cfg['name']} ({target_cfg['id']})")

        # 1. 准备数据
        try:
            data_dict = self.loader.prepare_data(source_cfg['path'], target_cfg['path'])
            # 创建 DataLoader
            s_loader, t_loader = self.loader.create_data_loaders(data_dict)
        except Exception as e:
            print(f"数据加载失败: {e}")
            return None

        # 动态获取通道数 (适配你之前的双通道修改)
        sample_batch = next(iter(s_loader))
        in_channels = sample_batch[0].shape[1]
        input_len = sample_batch[0].shape[-1]

        # 2. 初始化模型
        model = ResNetJLCNN(
            input_size=input_len,
            in_channels=in_channels,
            hidden_dim=self.config.JL_CNN_HIDDEN_DIM,
            jl_dim=self.config.JL_PROJECTION_DIM
        ).to(self.device)

        # 3. 训练
        trainer = SemiSupervisedTrainer(self.config)
        # 训练模型 (这一步会花时间)
        trainer.train(model, s_loader, t_loader)

        # 4. 评估 (在目标域的所有数据上)
        model.eval()

        # 提取目标域真实标签和预测值
        target_data_tensor = torch.tensor(data_dict['target']['data'], dtype=torch.float32).to(self.device)
        target_labels = data_dict['target']['label']  # numpy array

        with torch.no_grad():
            preds = model(target_data_tensor).cpu().numpy().flatten()

        # 5. 构建结果 DataFrame
        df = pd.DataFrame({
            'Measured SOH': target_labels,
            'Predicted SOH': preds,
            'Absolute Error': np.abs(preds - target_labels),
            'Source': source_cfg['id'],
            'Target': target_cfg['id']
        })

        return df

    def run_all(self):
        results = []
        # 双重循环遍历 4x4
        for src in DATASETS:
            for tgt in DATASETS:
                # 跳过对角线 (源域=目标域通常不叫迁移学习，或者是监督学习基准)
                # 如果你想看自测效果，可以注释掉下面两行
                if src['id'] == tgt['id']:
                    continue

                df_res = self.run_pair(src, tgt)
                if df_res is not None:
                    results.append(df_res)

        if not results:
            return None
        return pd.concat(results, ignore_index=True)


# ==========================================
# 2. 绘图函数 (复刻论文风格)
# ==========================================
def plot_paper_style_matrix(df, save_name="paper_style_matrix_4x4.png"):
    # 1. SOH 分箱 (Binning)
    # 论文里是 ~95%, ~90% 等。CALCE 数据通常在 0.5 - 1.0 之间。
    # 我们定义几个区间，例如: (0.9, 1.0], (0.8, 0.9], (0.7, 0.8], (0.0, 0.7]
    bins = [0.0, 0.7, 0.8, 0.9, 1.1]
    labels = ['<70%', '70-80%', '80-90%', '>90%']

    df['SOH Group'] = pd.cut(df['Measured SOH'], bins=bins, labels=labels)

    # 过滤掉 NaN (有些区间可能没数据)
    df = df.dropna(subset=['SOH Group'])

    # 2. 设置画布
    sources = [d['id'] for d in DATASETS]
    targets = [d['id'] for d in DATASETS]
    n = len(sources)  # n=4

    # 调整字体和风格
    sns.set_theme(style="whitegrid", font_scale=1.1)

    # 创建子图网格 (4行4列)
    fig, axes = plt.subplots(n, n, figsize=(16, 16), sharex=True, sharey=True)

    print("正在绘图...")

    for i, tgt_id in enumerate(targets):  # 行: Target
        for j, src_id in enumerate(sources):  # 列: Source
            ax = axes[i, j]

            # 对角线处理 (画虚线表示这是自身)
            if i == j:
                ax.plot([0, 1], [0, 1], transform=ax.transAxes, ls='--', c='gray', alpha=0.3)
                ax.text(0.5, 0.5, "Self-Test", ha='center', va='center', transform=ax.transAxes, color='gray')
                ax.grid(False)
            else:
                # 筛选当前单元格的数据
                subset = df[(df['Source'] == src_id) & (df['Target'] == tgt_id)]

                if len(subset) > 0:
                    # 画小提琴图 (Violin Plot)
                    sns.violinplot(
                        data=subset,
                        x='SOH Group',
                        y='Absolute Error',
                        ax=ax,
                        palette="Blues",  # 论文用的是蓝色系
                        inner="quartile",  # 显示四分位数线
                        linewidth=0.8,
                        cut=0  # 不延伸超过数据范围
                    )

                    # 可以在这里加一个红点或红线表示平均值(MAE)，像论文里的黑线一样
                    # 为了代码简洁暂时省略，violinplot的中间虚线已经是中位数了

            # --- 标签装饰 (模仿论文) ---

            # 顶部标题: Source Domain
            if i == 0:
                ax.set_title(f"Source {src_id}", fontweight='bold', fontsize=14, pad=15)

            # 左侧标题: Target Domain
            if j == 0:
                ax.set_ylabel(f"Target {tgt_id}\nAbs Error", fontweight='bold', fontsize=14)
            else:
                ax.set_ylabel("")

            # 底部标签
            if i == n - 1:
                ax.set_xlabel("Target SOH Range", fontsize=10)
                ax.tick_params(axis='x', rotation=45)  # 旋转X轴标签防止重叠
            else:
                ax.set_xlabel("")

            # Y轴范围控制 (例如误差 0% 到 10%)
            ax.set_ylim(0, 0.25)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: '{:.0%}'.format(x)))

    plt.suptitle("Cross-Dataset SOH Estimation Performance (4x4 Matrix)", y=0.98, fontsize=16)
    plt.tight_layout()
    plt.savefig(save_name, dpi=300)
    print(f"图表已保存至: {save_name}")


# ==========================================
# 主程序入口
# ==========================================
if __name__ == "__main__":
    runner = MatrixExperiment()

    # 1. 运行所有组合 (耗时步骤)
    # 如果你想快速测试代码能不能跑通，可以去 Config 把 Epoch 改成 1
    all_data = runner.run_all()

    if all_data is not None:
        # 2. 保存中间结果 (以防画图报错要重跑)
        all_data.to_csv("matrix_4x4_results.csv", index=False)
        print("实验数据已保存到 matrix_4x4_results.csv")

        # 3. 画图
        plot_paper_style_matrix(all_data)
    else:
        print("没有产生有效数据，请检查数据集路径。")