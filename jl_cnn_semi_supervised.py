import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
import sys

# 引入自定义模块
from data_loader import BatteryDataLoader
from config import Config

warnings.filterwarnings('ignore')

# ==========================================
# 1. 模型结构优化：残差块与改进的JLCNN
# ==========================================

class ResidualBlock1D(nn.Module):
    """一维残差块"""
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResidualBlock1D, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
            
        out += identity
        out = self.relu(out)
        return out

class ResNetJLCNN(nn.Module):
    """
    改进后的 JL CNN 模型
    """
    def __init__(self, input_size,in_channels=2, hidden_dim=128, jl_dim=64):
        super(ResNetJLCNN, self).__init__()
        
        # === 核心修正点 ===
        self.inplanes = 32
        
        # 错误原因：你之前可能写成了 nn.Conv1d(1, input_size, ...)
        # 修正：第二个参数必须是 32，与下面的 self.bn1(32) 对应
        self.conv1 = nn.Conv1d(in_channels, 32, kernel_size=7, stride=2, padding=3, bias=False)
        
        self.bn1 = nn.BatchNorm1d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        
        # 残差层
        self.layer1 = self._make_layer(32, 2)
        self.layer2 = self._make_layer(64, 2, stride=2)
        self.layer3 = self._make_layer(128, 2, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        
        # Johnson-Lindenstrauss 投影层
        self.jl_projection = nn.Linear(128, jl_dim)
        
        # SOH 预测头
        self.soh_predictor = nn.Sequential(
            nn.Linear(jl_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        # RUL 预测头
        self.rul_predictor = nn.Sequential(
            nn.Linear(jl_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1)
        )
        
        # 域分类器
        self.domain_classifier = nn.Sequential(
            nn.Linear(jl_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )
        
    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv1d(self.inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(planes),
            )
        
        layers = []
        layers.append(ResidualBlock1D(self.inplanes, planes, stride, downsample))
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(ResidualBlock1D(self.inplanes, planes))
            
        return nn.Sequential(*layers)

    def forward(self, x, extract_features=False, domain_adaptation=False):
        x = self.conv1(x)
        x = self.bn1(x)  # 报错就是发生在这里，因为 conv1 输出不对
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.avgpool(x)
        features = x.view(x.size(0), -1)
        
        jl_features = self.jl_projection(features)
        
        if extract_features:
            return jl_features
            
        soh_pred = self.soh_predictor(jl_features)
        
        if domain_adaptation:
            domain_pred = self.domain_classifier(jl_features)
            return soh_pred, domain_pred
            
        return soh_pred
    
    def predict_rul(self, x):
        features = self.forward(x, extract_features=True)
        rul_pred = self.rul_predictor(features)
        return rul_pred

# ==========================================
# 2. 训练器优化：调度器与损失函数
# ==========================================

class SemiSupervisedTrainer:
    """半监督学习训练器 (改进版)"""
    
    def __init__(self, config):
        self.config = config
        self.device = Config.get_device() if hasattr(Config, 'get_device') else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 改进：使用 SmoothL1Loss 替代 MSELoss，对异常值更鲁棒
        self.criterion = nn.SmoothL1Loss()
        
    def mmd_loss(self, source_features, target_features):
        """最大均值差异损失"""
        delta = source_features.mean(0) - target_features.mean(0)
        return torch.sum(delta * delta)
    
    def semi_supervised_loss(self, labeled_pred, labeled_target, unlabeled_pred, model, unlabeled_data):
        """半监督学习损失"""
        supervised_loss = self.criterion(labeled_pred, labeled_target)
        
        # 一致性正则化
        noise = torch.randn_like(unlabeled_data) * self.config.NOISE_LEVEL
        noisy_data = unlabeled_data + noise
        noisy_pred = model(noisy_data)
        consistency_loss = self.criterion(unlabeled_pred, noisy_pred)
        
        return supervised_loss + self.config.SEMI_SUPERVISED_WEIGHT * consistency_loss
    
    def train(self, model, source_loader, target_loader):
        """训练模型"""
        model = model.to(self.device)
        optimizer = optim.Adam(model.parameters(), lr=self.config.LEARNING_RATE, weight_decay=self.config.WEIGHT_DECAY)
        
        # 改进：添加学习率调度器
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.config.NUM_EPOCHS, eta_min=1e-6
        )
        
        labeled_loader, unlabeled_loader = self._split_semi_supervised_data(target_loader)
        
        train_losses = []
        
        print(f"开始训练: {self.config.NUM_EPOCHS} epochs, Device: {self.device}")
        
        for epoch in range(self.config.NUM_EPOCHS):
            model.train()
            total_loss = 0
            
            # 使用 zip 迭代 (处理 unlabeled_data 可能是 tuple 的情况)
            for (source_data, source_labels), (labeled_data, labeled_labels), batch_unlabeled in zip(
                source_loader, labeled_loader, unlabeled_loader):
                
                # 处理 unlabeled_data 解包
                if isinstance(batch_unlabeled, (list, tuple)):
                    unlabeled_data = batch_unlabeled[0]
                else:
                    unlabeled_data = batch_unlabeled

                # 移动到设备
                source_data = source_data.to(self.device).float()
                source_labels = source_labels.to(self.device).float()
                labeled_data = labeled_data.to(self.device).float()
                labeled_labels = labeled_labels.to(self.device).float()
                unlabeled_data = unlabeled_data.to(self.device).float()
                
                optimizer.zero_grad()
                
                # 前向传播
                source_features = model(source_data, extract_features=True)
                source_pred = model(source_data)
                
                labeled_pred = model(labeled_data)
                unlabeled_pred = model(unlabeled_data)
                labeled_features = model(labeled_data, extract_features=True)
                
                # 计算损失
                soh_loss = self.criterion(source_pred, source_labels)
                domain_loss = self.mmd_loss(source_features, labeled_features)
                semi_loss = self.semi_supervised_loss(
                    labeled_pred, labeled_labels, unlabeled_pred, model, unlabeled_data)
                
                loss = (soh_loss + 
                       self.config.DOMAIN_LOSS_WEIGHT * domain_loss + 
                       semi_loss)
                
                loss.backward()
                
                # 改进：添加梯度裁剪，防止爆炸
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
                total_loss += loss.item()
            
            # 更新学习率
            scheduler.step()
            train_losses.append(total_loss)
            
            if (epoch + 1) % 50 == 0:
                current_lr = scheduler.get_last_lr()[0]
                print(f'Epoch [{epoch+1}/{self.config.NUM_EPOCHS}], Loss: {total_loss:.4f}, LR: {current_lr:.6f}')
        
        return train_losses
    
    def _split_semi_supervised_data(self, target_loader):
        """分离有标签和无标签数据"""
        all_data = []
        all_labels = []
        
        # 从 DataLoader 中收集所有数据
        for batch in target_loader:
            if isinstance(batch, (list, tuple)):
                data = batch[0]
                labels = batch[1] if len(batch) > 1 else torch.zeros(len(data))
            else:
                data = batch
                labels = torch.zeros(len(data))
            
            all_data.append(data)
            all_labels.append(labels)
        
        if not all_data:
            raise ValueError("Target loader is empty")

        all_data = torch.cat(all_data)
        all_labels = torch.cat(all_labels)
        
        n_samples = len(all_data)
        n_labeled = max(1, int(n_samples * self.config.SEMI_SUPERVISED_RATIO))
        
        indices = torch.randperm(n_samples)
        labeled_indices = indices[:n_labeled]
        unlabeled_indices = indices[n_labeled:]
        
        # 防止无标签数据为空 (如果数据量极小)
        if len(unlabeled_indices) == 0:
             unlabeled_indices = labeled_indices # 此时全为有标签
        
        labeled_dataset = TensorDataset(all_data[labeled_indices], all_labels[labeled_indices])
        unlabeled_dataset = TensorDataset(all_data[unlabeled_indices])
        
        # 确保 drop_last=True 以避免 batch size 不匹配导致的 zip 问题
        labeled_loader = DataLoader(labeled_dataset, batch_size=self.config.BATCH_SIZE, shuffle=True, drop_last=True)
        unlabeled_loader = DataLoader(unlabeled_dataset, batch_size=self.config.BATCH_SIZE, shuffle=True, drop_last=True)
        
        return labeled_loader, unlabeled_loader

# ==========================================
# 3. 工具类 (Feature Analysis, Comparison)
# ==========================================

class FeatureSpectrumAnalyzer:
    """特征谱图分析器"""
    def extract_features(self, model, data_loader, device):
        model.eval()
        all_features = []
        all_labels = []
        
        with torch.no_grad():
            for batch in data_loader:
                if isinstance(batch, (list, tuple)):
                    if len(batch) >= 2:
                        data, labels = batch[0], batch[1]
                        all_labels.extend(labels.cpu().numpy())
                    else:
                        data = batch[0]
                else:
                    data = batch
                
                data = data.to(device).float()
                features = model(data, extract_features=True)
                all_features.extend(features.cpu().numpy())
        
        return np.array(all_features), np.array(all_labels) if len(all_labels) > 0 else None
    
    def plot_feature_spectrum(self, features, labels=None, save_path="feature_spectrum.png"):
        plt.figure(figsize=(12, 8))
        if labels is not None and len(labels) == len(features):
            try:
                from sklearn.manifold import TSNE
                # 样本过少时降低 perplexity
                perplexity = min(30, len(features) - 1)
                tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
                features_2d = tsne.fit_transform(features)
                plt.scatter(features_2d[:, 0], features_2d[:, 1], c=labels, cmap='viridis', alpha=0.6)
                plt.colorbar(label='SOH')
                plt.title('Feature Spectrum - t-SNE')
            except Exception as e:
                print(f"t-SNE 绘图失败: {e}, 切换到热力图")
                plt.imshow(features.T, aspect='auto', cmap='viridis')
        else:
            plt.imshow(features.T, aspect='auto', cmap='viridis')
            plt.title('Feature Spectrum Heatmap')
        
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
    
    def calculate_feature_similarity(self, features1, features2):
        from sklearn.metrics.pairwise import cosine_similarity
        # 确保维度匹配
        min_len = min(len(features1), len(features2))
        return cosine_similarity(features1[:min_len], features2[:min_len])

    def plot_feature_distribution_diff(self, source_features, target_features, save_path="feature_activation_diff.png"):
        """绘制源域和目标域的平均特征激活值对比"""
        # 计算每个特征维度的均值和标准差
        s_mean = np.mean(source_features, axis=0)
        t_mean = np.mean(target_features, axis=0)
        
        s_std = np.std(source_features, axis=0)
        t_std = np.std(target_features, axis=0)
        
        feature_indices = np.arange(len(s_mean))
        
        plt.figure(figsize=(15, 6))
        
        # 绘制源域曲线（带误差带）
        plt.plot(feature_indices, s_mean, color='blue', label='Source Domain Mean', linewidth=2)
        plt.fill_between(feature_indices, s_mean - s_std, s_mean + s_std, color='blue', alpha=0.1)
        
        # 绘制目标域曲线
        plt.plot(feature_indices, t_mean, color='orange', label='Target Domain Mean', linewidth=2, linestyle='--')
        plt.fill_between(feature_indices, t_mean - t_std, t_mean + t_std, color='orange', alpha=0.1)
        
        plt.title('Average Feature Activation Comparison (Source vs Target)')
        plt.xlabel('Feature Dimension Index (0-63)')
        plt.ylabel('Average Activation Value')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"特征分布对比图已保存至: {save_path}")

    def plot_top_features_kde(self, source_features, target_features, top_k=4, save_path="top_features_kde.png"):
        """绘制最重要的 Top-K 特征的密度分布对比"""
        import seaborn as sns
        
        # 1. 找出变化最剧烈的 Top-K 特征（方差最大的）
        # 我们假设方差大的特征携带了更多信息
        variances = np.var(source_features, axis=0)
        top_indices = np.argsort(variances)[::-1][:top_k]
        
        plt.figure(figsize=(15, 5))
        
        for i, dim_idx in enumerate(top_indices):
            plt.subplot(1, top_k, i+1)
            
            # 绘制密度图
            sns.kdeplot(source_features[:, dim_idx], fill=True, color='blue', alpha=0.3, label='Source')
            sns.kdeplot(target_features[:, dim_idx], fill=True, color='orange', alpha=0.3, label='Target')
            
            plt.title(f'Feature Dim #{dim_idx}')
            if i == 0:
                plt.legend()
            plt.xlabel('Activation Value')
            
        plt.suptitle(f'Distribution Alignment of Top {top_k} Most Active Features', y=1.05)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"特征密度分布图已保存至: {save_path}")


class ComparisonMethods:
    """对比方法实现"""
    def __init__(self):
        self.models = {
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'SVR': SVR(kernel='rbf', C=1.0, epsilon=0.1),
            # GP 计算量大，如果数据多可注释掉
            'Gaussian Process': GaussianProcessRegressor(kernel=C(1.0) * RBF(1.0), random_state=42)
        }
    
    def train_and_evaluate(self, X_train, y_train, X_test, y_test):
        results = {}
        # 展平数据用于 sklearn (Batch, Channels, Length) -> (Batch, Features)
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        X_test_flat = X_test.reshape(X_test.shape[0], -1)
        y_train_flat = y_train.ravel()
        y_test_flat = y_test.ravel()

        for name, model in self.models.items():
            print(f"训练对比模型: {name}...")
            try:
                model.fit(X_train_flat, y_train_flat)
                y_pred = model.predict(X_test_flat)
                
                results[name] = {
                    'MSE': mean_squared_error(y_test_flat, y_pred),
                    'MAE': mean_absolute_error(y_test_flat, y_pred),
                    'RMSE': np.sqrt(mean_squared_error(y_test_flat, y_pred)),
                    'predictions': y_pred
                }
            except Exception as e:
                print(f"{name} 训练失败: {e}")
        return results
    
    def plot_comparison(self, results, true_values, save_path="method_comparison.png"):
        if not results: return
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        for name, result in results.items():
            plt.plot(result['predictions'], label=name, alpha=0.7)
        plt.plot(true_values, label='True', color='black', linewidth=2)
        plt.legend()
        plt.title('Prediction Comparison')
        
        plt.subplot(1, 3, 2)
        errors = {name: result['RMSE'] for name, result in results.items()}
        plt.bar(errors.keys(), errors.values())
        plt.title('RMSE')
        plt.xticks(rotation=45)
        
        plt.subplot(1, 3, 3)
        maes = {name: result['MAE'] for name, result in results.items()}
        plt.bar(maes.keys(), maes.values())
        plt.title('MAE')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

# ==========================================
# 4. 辅助函数：从DataLoader提取数据
# ==========================================

def extract_data_from_loader(loader):
    """从 DataLoader 中提取所有数据为 numpy 数组"""
    all_data = []
    all_labels = []
    for batch in loader:
        if isinstance(batch, (list, tuple)):
            data = batch[0]
            labels = batch[1] if len(batch) > 1 else None
        else:
            data = batch
            labels = None
            
        all_data.append(data.numpy())
        if labels is not None:
            all_labels.append(labels.numpy())
            
    X = np.concatenate(all_data, axis=0)
    y = np.concatenate(all_labels, axis=0) if all_labels else None
    return X, y

# ==========================================
# 5. 主函数
# ==========================================

def main():
    config = Config()
    
    # 1. 初始化组件
    data_loader = BatteryDataLoader(config)
    trainer = SemiSupervisedTrainer(config)
    feature_analyzer = FeatureSpectrumAnalyzer()
    comparison = ComparisonMethods()
    
    print("正在准备数据...")
    # 确保此处文件名正确
    try:
        data_dict = data_loader.prepare_data(
            source_file=config.SOURCE_FILE,  # 使用 config 中的变量
            target_file=config.TARGET_FILE  # 使用 config 中的变量
        )
        source_loader, target_loader = data_loader.create_data_loaders(data_dict)
    except Exception as e:
        print(f"严重错误：数据加载失败。请检查文件路径和格式。\n详情: {e}")
        return

    # 2. 动态获取输入维度
    try:
        sample_batch = next(iter(source_loader))
        # 假设 batch[0] 是 (Batch, Channel, Length)
        sample_input = sample_batch[0]
        input_channels = sample_input.shape[1]
        input_length = sample_input.shape[-1]
        print(f"检测到输入序列长度: {input_length}")
        print(f"检测到输入通道数: {input_channels}")  # 这里应该打印 2
    except StopIteration:
        print("错误：DataLoader 为空")
        return

    # 3. 初始化改进后的模型 (ResNetJLCNN)
    model = ResNetJLCNN(
        input_size=input_length,
        in_channels=input_channels,
        hidden_dim=config.JL_CNN_HIDDEN_DIM, 
        jl_dim=config.JL_PROJECTION_DIM
    )
    
    # 4. 训练模型
    print("\n=== 开始训练 ResNet-JL-CNN (Semi-Supervised) ===")
    train_losses = trainer.train(model, source_loader, target_loader)
    
    # 5. 特征分析
    print("\n=== 生成特征谱图 ===")
    source_features, source_labels = feature_analyzer.extract_features(
        model, source_loader, trainer.device)
    feature_analyzer.plot_feature_spectrum(source_features, source_labels, 
                                         "source_feature_spectrum.png")
    
    target_features, target_labels = feature_analyzer.extract_features(
        model, target_loader, trainer.device)
    feature_analyzer.plot_feature_spectrum(target_features, target_labels,
                                         "target_feature_spectrum.png")
    
    similarity = feature_analyzer.calculate_feature_similarity(source_features, target_features)
    print(f"特征相似度 (Mean Cosine Similarity): {similarity.mean():.4f}")
    
    # ... (之前的代码) ...
    
    # 提取特征 (注意：这里使用之前提到的提取出来的 features)
    print("生成进阶对比分析图...")
    
    
    # 2. 平均激活值对比 (看整体对齐情况)
    feature_analyzer.plot_feature_distribution_diff(
        source_features, target_features, 
        "analysis_2_activation_diff.png"
    )
    
    # 3. 重点特征密度分布 (看细节对齐情况)
    feature_analyzer.plot_top_features_kde(
        source_features, target_features, 
        top_k=4, 
        save_path="analysis_3_kde_dist.png"
    )
    # 6. 剩余寿命(RUL) 预测演示
    print("\n=== RUL 预测演示 ===")
    model.eval()
    with torch.no_grad():
        # 获取一些目标域数据
        sample_batch = next(iter(target_loader))
        sample_data = sample_batch[0][:5].to(trainer.device).float()
        rul_predictions = model.predict_rul(sample_data).cpu().numpy()
        print(f"前5个样本的 RUL 预测值: {rul_predictions.flatten()}")

    # 7. 传统方法对比
    print("\n=== 与传统机器学习方法对比 ===")
    # 需要从 Loader 中反向提取 Numpy 数据给 Sklearn 使用
    print("提取数据用于对比...")
    X_train, y_train = extract_data_from_loader(source_loader)
    X_test, y_test = extract_data_from_loader(target_loader)
    
    if X_train is not None and y_train is not None:
        comparison_results = comparison.train_and_evaluate(X_train, y_train, X_test, y_test)
        comparison.plot_comparison(comparison_results, y_test.flatten(), "method_comparison.png")
        
        print("\n[方法性能对比榜单]")
        print(f"{'Method':<20} | {'RMSE':<10} | {'MAE':<10}")
        print("-" * 46)
        for name, result in comparison_results.items():
            print(f"{name:<20} | {result['RMSE']:.4f}     | {result['MAE']:.4f}")
            
        # 计算我们模型的指标
        model.eval()
        jl_preds = []
        jl_targets = []
        with torch.no_grad():
            for data, target in target_loader:
                data = data.to(trainer.device).float()
                pred = model(data)
                jl_preds.extend(pred.cpu().numpy())
                jl_targets.extend(target.numpy())
        
        jl_preds = np.array(jl_preds).flatten()
        jl_targets = np.array(jl_targets).flatten()
        jl_rmse = np.sqrt(mean_squared_error(jl_targets, jl_preds))
        jl_mae = mean_absolute_error(jl_targets, jl_preds)
        print(f"{'ResNet-JL-CNN':<20} | {jl_rmse:.4f}     | {jl_mae:.4f}")
        print("-" * 46)
    else:
        print("无法提取完整数据进行对比，跳过传统方法评估。")

    print("\n所有任务完成！图片已保存。")

if __name__ == "__main__":
    main()