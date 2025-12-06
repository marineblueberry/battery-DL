import torch
import numpy as np
from pathlib import Path
import json
import logging
from datetime import datetime
import matplotlib.pyplot as plt


class Trainer:
    def __init__(self, config, model_dir="models"):
        self.config = config
        self.device = self._setup_device()
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)

        # 创建检查点目录
        self.checkpoint_dir = Path(config.CHECKPOINT_DIR)
        self.checkpoint_dir.mkdir(exist_ok=True)

        # 设置日志
        self._setup_logging()

    def _setup_device(self):
        """设置并返回计算设备"""
        device = torch.device(self.config.DEVICE)
        print(f"使用设备: {device}")
        return device

    def _setup_logging(self):
        """设置日志记录"""
        log_file = self.model_dir / f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

    def save_checkpoint(self, model, optimizer, epoch, train_losses, val_losses, model_index):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_losses': train_losses,
            'val_losses': val_losses,
        }
        path = self.checkpoint_dir / f"checkpoint_model_{model_index}_epoch_{epoch}.pt"
        torch.save(checkpoint, path)

    def load_checkpoint(self, model, optimizer, model_index):
        """加载最新的检查点"""
        try:
            checkpoints = list(self.checkpoint_dir.glob(f"checkpoint_model_{model_index}_*.pt"))
            if not checkpoints:
                self.logger.info(f"没有找到模型 {model_index} 的检查点，从头开始训练")
                return model, 0, [], []

            latest_checkpoint = max(checkpoints, key=lambda x: int(str(x).split('_')[-1].split('.')[0]))
            checkpoint = torch.load(latest_checkpoint)

            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            self.logger.info(f"成功加载检查点: {latest_checkpoint}")
            return model, checkpoint['epoch'], checkpoint['train_losses'], checkpoint['val_losses']

        except Exception as e:
            self.logger.warning(f"加载检查点时出错: {str(e)}，从头开始训练")
            return model, 0, [], []

    def train_model(self, model, source_loader, target_loader, optimizer, model_index):
        """训练单个模型"""
        try:
            model = model.to(self.device)
            start_epoch = 0
            train_losses = []
            val_losses = []

            if self.config.RESUME_TRAINING:
                model, start_epoch, train_losses, val_losses = self.load_checkpoint(
                    model, optimizer, model_index
                )

            best_loss = float('inf')
            patience = self.config.PATIENCE
            patience_counter = 0

            for epoch in range(start_epoch, self.config.NUM_EPOCHS):
                model.train()
                total_loss = 0

                # ==========================================
                # 修改点：使用 batch_target 接收原始数据
                # ==========================================
                for (source_data, source_labels), batch_target in zip(source_loader, target_loader):
                    try:
                        # 1. 处理 Target 数据解包 (解决 'list' object has no attribute 'to')
                        if isinstance(batch_target, (list, tuple)):
                            target_data = batch_target[0]  # 只取数据，忽略标签
                        else:
                            target_data = batch_target

                        # 2. 将数据移动到设备
                        source_data = source_data.to(self.device, dtype=torch.float32)
                        source_labels = source_labels.to(self.device, dtype=torch.float32)
                        target_data = target_data.to(self.device, dtype=torch.float32)

                        optimizer.zero_grad()

                        # 3. 前向传播
                        source_pred = model(source_data)

                        # 源域监督损失
                        soh_loss = torch.nn.MSELoss()(source_pred, source_labels)

                        # 域适应损失 (MMD)
                        source_features = model(source_data, extract_features=True)
                        target_features = model(target_data, extract_features=True)
                        domain_loss = self._mmd_loss(source_features, target_features)

                        # 总损失
                        loss = soh_loss + self.config.DOMAIN_LOSS_WEIGHT * domain_loss

                        # 4. 反向传播
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()

                        total_loss += loss.item()

                    except Exception as e:
                        self.logger.error(f"Batch Error: {str(e)}")
                        continue

                # 验证
                val_loss = self._validate(model, source_loader)
                train_losses.append(total_loss)
                val_losses.append(val_loss)

                # 打印进度
                if (epoch + 1) % 10 == 0:  # 每10轮打印一次，避免刷屏
                    print(f"Model {model_index} | Epoch [{epoch + 1}/{self.config.NUM_EPOCHS}] | "
                          f"Train Loss: {total_loss:.4f} | Val Loss: {val_loss:.4f}")

                # 早停机制
                if val_loss < best_loss:
                    best_loss = val_loss
                    patience_counter = 0
                    self._save_model(model, epoch, val_loss)
                else:
                    patience_counter += 1

                if patience_counter >= patience and epoch >= self.config.MIN_EPOCHS:
                    print(f"Early stopping at epoch {epoch}")
                    break

                # 定期保存检查点
                if (epoch + 1) % self.config.CHECKPOINT_INTERVAL == 0:
                    self.save_checkpoint(model, optimizer, epoch + 1, train_losses, val_losses, model_index)

            return train_losses, val_losses

        except Exception as e:
            self.logger.error(f"训练过程致命错误: {str(e)}")
            raise

    def _validate(self, model, loader):
        """验证模型"""
        model.eval()
        total_loss = 0
        with torch.no_grad():
            for batch in loader:
                if isinstance(batch, (list, tuple)):
                    data, labels = batch[0], batch[1]
                else:
                    continue  # 验证集必须有标签

                data = data.to(self.device, dtype=torch.float32)
                labels = labels.to(self.device, dtype=torch.float32)

                pred = model(data)
                loss = torch.nn.MSELoss()(pred, labels)
                total_loss += loss.item()
        return total_loss

    def _mmd_loss(self, source_features, target_features):
        """计算MMD损失"""
        # 确保特征数量一致，取较小值
        min_len = min(source_features.size(0), target_features.size(0))
        s_f = source_features[:min_len]
        t_f = target_features[:min_len]

        delta = s_f.mean(0) - t_f.mean(0)
        return torch.sum(delta * delta)

    def _save_model(self, model, epoch, loss):
        """保存最佳模型"""
        save_path = self.model_dir / f"best_model_loss_{loss:.4f}.pth"
        torch.save(model.state_dict(), save_path)

    def plot_training_history(self, train_losses, val_losses, save_path=None):
        """绘制训练历史"""
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses, label='Training Loss')
        plt.plot(val_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training History')
        plt.legend()
        if save_path:
            plt.savefig(save_path)
        plt.close()

    def evaluate_model(self, model, test_loader):
        """评估模型性能"""
        model.eval()
        predictions = []
        targets = []

        with torch.no_grad():
            for batch in test_loader:
                # 同样处理解包
                if isinstance(batch, (list, tuple)):
                    data, target = batch[0], batch[1]
                else:
                    continue

                data = data.to(self.device, dtype=torch.float32)
                pred = model(data)

                predictions.extend(pred.cpu().numpy())
                targets.extend(target.numpy())

        if len(predictions) == 0: return None

        predictions = np.array(predictions)
        targets = np.array(targets)

        mse = np.mean((predictions - targets) ** 2)
        mae = np.mean(np.abs(predictions - targets))
        rmse = np.sqrt(mse)

        return {'MSE': mse, 'MAE': mae, 'RMSE': rmse}