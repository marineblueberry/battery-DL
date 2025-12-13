import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from utils_layers import CKA_Calculator
from config import Config


class Visualizer:
    def __init__(self, save_dir="visualizations"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        self.device = Config.get_device()

    def plot_grad_cam(self, raw_data, cam_map, save_name, title="Grad-CAM"):
        plt.figure(figsize=(10, 4))
        # 简单反归一化以便显示趋势 (x NOMINAL_CAPACITY)
        disp_data = raw_data * 2.5
        x = np.arange(len(raw_data))

        plt.imshow(cam_map.reshape(1, -1), aspect='auto', cmap='jet', alpha=0.5,
                   extent=[0, len(raw_data), 0, disp_data.max()])
        plt.plot(x, disp_data, color='white', linewidth=2)
        plt.plot(x, disp_data, color='black', linewidth=1, linestyle='--')

        plt.colorbar(label='Importance')
        plt.title(title)
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=300)
        plt.close()

    def extract_features(self, model, loader):
        model.eval()
        features = []
        with torch.no_grad():
            for batch in loader:
                x = batch[0] if isinstance(batch, list) else batch
                x = x.to(self.device).float()
                feat, _ = model(x, return_features=True)
                features.append(feat.cpu())
        return torch.cat(features, dim=0)

    # ==============================
    # 新增: t-SNE 可视化
    # ==============================
    def plot_tsne(self, model, s_loader, t_loader, save_name="tsne_analysis.png"):
        print("[Analysis] Running t-SNE...")
        s_feat = self.extract_features(model, s_loader).numpy()
        t_feat = self.extract_features(model, t_loader).numpy()

        # 采样以加快速度 (各取最多 1000 个点)
        n_s = min(len(s_feat), 1000)
        n_t = min(len(t_feat), 1000)

        data = np.concatenate([s_feat[:n_s], t_feat[:n_t]], axis=0)
        labels = np.concatenate([np.zeros(n_s), np.ones(n_t)])  # 0: Source, 1: Target

        tsne = TSNE(n_components=2, random_state=42, perplexity=30, init='pca', learning_rate='auto')
        embedded = tsne.fit_transform(data)

        plt.figure(figsize=(10, 8))
        plt.scatter(embedded[labels == 0, 0], embedded[labels == 0, 1], c='blue', alpha=0.5, label='Source', s=20)
        plt.scatter(embedded[labels == 1, 0], embedded[labels == 1, 1], c='red', alpha=0.5, label='Target', s=20)

        plt.legend()
        plt.title("t-SNE Feature Distribution")
        plt.grid(True, alpha=0.3)
        plt.savefig(self.save_dir / save_name, dpi=300)
        plt.close()

    def plot_cka_matrix(self, source_feat, target_feat, save_name, num_resamples=20, sample_size=500):
        calculator = CKA_Calculator(self.device)
        max_sample = min(source_feat.size(0), target_feat.size(0))
        if sample_size > max_sample: sample_size = max_sample

        l_scores, r_scores = [], []

        for _ in range(num_resamples):
            idx_s = torch.randperm(source_feat.size(0))[:sample_size]
            idx_t = torch.randperm(target_feat.size(0))[:sample_size]
            s_f = source_feat[idx_s].to(self.device)
            t_f = target_feat[idx_t].to(self.device)

            with torch.no_grad():
                l_scores.append(calculator.calculate_cka(s_f, t_f, kernel='linear').item())
                r_scores.append(calculator.calculate_cka(s_f, t_f, kernel='rbf').item())

        avg_l, avg_r = np.mean(l_scores), np.mean(r_scores)
        print(f"[Result] CKA Linear: {avg_l:.4f} | RBF: {avg_r:.4f}")

        plt.figure(figsize=(6, 5))
        sns.heatmap([[avg_l, avg_r]], annot=True, cmap='viridis', vmin=0, vmax=1,
                    xticklabels=['Linear', 'RBF'], yticklabels=['Source vs Target'])
        plt.title('Feature Similarity (CKA)')
        plt.tight_layout()
        plt.savefig(self.save_dir / save_name, dpi=300)
        plt.close()

    def plot_trajectory_drift(self, model, source_loader, target_loader_ordered, save_name):
        s_feat = self.extract_features(model, source_loader).numpy()
        t_feat = self.extract_features(model, target_loader_ordered).numpy()

        pca = PCA(n_components=2)
        combined = pca.fit_transform(np.concatenate([s_feat, t_feat], axis=0))
        s_2d = combined[:len(s_feat)]
        t_2d = combined[len(s_feat):]

        plt.figure(figsize=(10, 8))
        plt.scatter(s_2d[:, 0], s_2d[:, 1], c='blue', alpha=0.1, label='Source Cloud')
        # 画 Target 轨迹，用颜色表示寿命进程
        plt.scatter(t_2d[:, 0], t_2d[:, 1], c=np.arange(len(t_2d)), cmap='magma', s=20, label='Target Trajectory')

        # 标注起点终点
        plt.text(t_2d[0, 0], t_2d[0, 1], "Start", fontsize=12, fontweight='bold', color='black')
        plt.text(t_2d[-1, 0], t_2d[-1, 1], "End", fontsize=12, fontweight='bold', color='black')

        plt.colorbar(label='Cycle')
        plt.legend()
        plt.title('Trajectory Analysis (PCA)')
        plt.savefig(self.save_dir / save_name, dpi=300)
        plt.close()