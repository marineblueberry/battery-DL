import torch
import torch.nn as nn
import numpy as np
import logging
from pathlib import Path
from datetime import datetime
from main import BatterySOHNet  # 假设模型定义在 main.py
from config import Config


class MeanTeacherTrainer:
    def __init__(self, config, input_len):
        self.config = config
        self.device = torch.device(config.DEVICE)
        self.input_len = input_len
        self.logger = logging.getLogger(__name__)

        # 初始化检查点目录
        self.checkpoint_dir = Path(config.CHECKPOINT_DIR)
        self.checkpoint_dir.mkdir(exist_ok=True)

        # === 1. 初始化 Student 和 Teacher 模型 ===
        self.student = BatterySOHNet(input_len, in_channels=config.INPUT_CHANNELS).to(self.device)
        self.teacher = BatterySOHNet(input_len, in_channels=config.INPUT_CHANNELS).to(self.device)

        # 初始化时 Teacher 权重 = Student 权重
        self.teacher.load_state_dict(self.student.state_dict())

        # Teacher 不需要梯度 (只通过 EMA 更新)
        for param in self.teacher.parameters():
            param.requires_grad = False

        self.optimizer = torch.optim.Adam(
            self.student.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )

        self.global_step = 0
        self.train_losses = []  # 记录训练损失历史
        self.sup_losses = []  # 记录监督损失历史

    def update_ema_variables(self, alpha):
        """核心：更新 Teacher 权重 (Exponential Moving Average)"""
        # alpha 是衰减率 (如 0.999)
        for ema_param, param in zip(self.teacher.parameters(), self.student.parameters()):
            ema_param.data.mul_(alpha).add_(param.data, alpha=1 - alpha)

    def get_current_consistency_weight(self, epoch):
        """Ramp-up 策略：计算当前一致性 Loss 的权重"""
        # Sigmoid 形状的爬升曲线
        return self.config.CONSISTENCY_WEIGHT * self.sigmoid_rampup(epoch, self.config.CONSISTENCY_RAMPUP)

    @staticmethod
    def sigmoid_rampup(current, rampup_length):
        """从 0 平滑上升到 1"""
        if rampup_length == 0:
            return 1.0
        else:
            current = np.clip(current, 0.0, rampup_length)
            phase = 1.0 - current / rampup_length
            return float(np.exp(-5.0 * phase * phase))

    def add_noise(self, x):
        """数据增强：添加高斯噪声"""
        noise = torch.randn_like(x) * 0.02  # 2% 的噪声强度
        return x + noise

    def physics_loss(self, pred_soh):
        """
        物理约束 Loss:
        1. 边界约束: 0 <= SOH <= 1 (Sigmoid 已保证大部分，但可以强化)
        2. 单调性约束: SOH 随时间应当非递增 (Penalty for increasing SOH)
        """
        loss = 0.0

        # 1. 边界约束 (Boundary Loss)
        # 惩罚超出 [0, 1] 范围的 (虽然 Sigmoid 限制了，但加上更保险)
        loss += torch.mean(torch.relu(pred_soh - 1.0) + torch.relu(0.0 - pred_soh))

        # 2. 单调性约束 (Monotonicity Loss)
        # 假设 batch 内的数据是按时间片段采样的，对相邻样本进行约束
        if pred_soh.shape[0] > 1:
            # 计算相邻点的差分: SOH[t+1] - SOH[t]
            diff = pred_soh[1:] - pred_soh[:-1]
            # 我们希望 diff <= 0。如果 diff > 0 (SOH增加)，则产生惩罚
            loss += torch.mean(torch.relu(diff))

        return loss

    def train_epoch(self, source_loader, target_loader, epoch):
        self.student.train()
        self.teacher.train()  # Teacher 设为 train 模式主要是为了 BatchNorm 统计数据，但不更新梯度

        total_loss = 0
        sup_loss_meter = 0
        unsup_loss_meter = 0
        phy_loss_meter = 0

        # 获取当前 Epoch 的一致性权重
        consistency_weight = self.get_current_consistency_weight(epoch)

        iter_source = iter(source_loader)
        iter_target = iter(target_loader)

        # 以较长的 DataLoader 为准
        num_batches = max(len(source_loader), len(target_loader))

        for _ in range(num_batches):
            try:
                src_data, src_label = next(iter_source)
            except StopIteration:
                iter_source = iter(source_loader)
                src_data, src_label = next(iter_source)

            try:
                # 目标域数据 (无标签)
                tgt_data = next(iter_target)
                if isinstance(tgt_data, (list, tuple)): tgt_data = tgt_data[0]  # 只要 data
            except StopIteration:
                iter_target = iter(target_loader)
                tgt_data = next(iter_target)
                if isinstance(tgt_data, (list, tuple)): tgt_data = tgt_data[0]

            # 移至 GPU
            src_data = src_data.to(self.device).float()
            src_label = src_label.to(self.device).float()
            tgt_data = tgt_data.to(self.device).float()

            # === Mean Teacher 核心逻辑 ===

            # 1. 对目标域数据应用两次不同的扰动 (噪声注入)
            tgt_data_student = self.add_noise(tgt_data)
            tgt_data_teacher = self.add_noise(tgt_data)

            self.optimizer.zero_grad()

            # 2. Student 前向传播 (源域 + 目标域)
            student_src_pred = self.student(src_data)
            student_tgt_pred = self.student(tgt_data_student)

            # 3. Teacher 前向传播 (仅目标域)
            with torch.no_grad():
                teacher_tgt_pred = self.teacher(tgt_data_teacher)

            # === 计算 Loss ===

            # A. 监督 Loss (仅源域)
            supervised_loss = nn.MSELoss()(student_src_pred, src_label)

            # B. 一致性 Loss (半监督, 仅目标域)
            # Student 的预测应趋近于 Teacher 的预测
            consistency_loss = nn.MSELoss()(student_tgt_pred, teacher_tgt_pred)

            # C. 物理 Loss (源域 + 目标域 Student 预测)
            phy_loss = self.physics_loss(student_src_pred) + self.physics_loss(student_tgt_pred)

            # D. 总 Loss
            loss = supervised_loss + \
                   consistency_weight * consistency_loss + \
                   self.config.PHYSICS_WEIGHT * phy_loss

            # 反向传播 (仅更新 Student)
            loss.backward()
            self.optimizer.step()

            # 4. 更新 Teacher 权重 (EMA)
            self.update_ema_variables(self.config.EMA_DECAY)
            self.global_step += 1

            # 记录日志
            total_loss += loss.item()
            sup_loss_meter += supervised_loss.item()
            unsup_loss_meter += consistency_loss.item()
            phy_loss_meter += phy_loss.item()

        # 保存 epoch 损失历史
        avg_total_loss = total_loss / num_batches
        avg_sup_loss = sup_loss_meter / num_batches
        self.train_losses.append(avg_total_loss)
        self.sup_losses.append(avg_sup_loss)

        return avg_total_loss, avg_sup_loss

    def save_checkpoint(self, epoch, loss):
        """保存检查点，包含 Student、Teacher 模型和优化器状态"""
        try:
            checkpoint = {
                'epoch': epoch,
                'student_state_dict': self.student.state_dict(),
                'teacher_state_dict': self.teacher.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'global_step': self.global_step,
                'train_losses': self.train_losses,
                'sup_losses': self.sup_losses,
                'current_loss': loss
            }

            # 生成检查点文件名
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            checkpoint_path = self.checkpoint_dir / f"mean_teacher_checkpoint_epoch_{epoch}_{timestamp}.pt"

            # 保存检查点
            torch.save(checkpoint, checkpoint_path)
            self.logger.info(f"检查点已保存至: {checkpoint_path}")

        except Exception as e:
            self.logger.error(f"保存检查点失败: {str(e)}")

    def load_checkpoint(self, checkpoint_path):
        """加载检查点恢复训练状态"""
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

            self.student.load_state_dict(checkpoint['student_state_dict'])
            self.teacher.load_state_dict(checkpoint['teacher_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            self.global_step = checkpoint['global_step']
            self.train_losses = checkpoint['train_losses']
            self.sup_losses = checkpoint['sup_losses']

            self.logger.info(f"成功加载检查点: {checkpoint_path}，从 epoch {checkpoint['epoch']} 恢复训练")
            return checkpoint['epoch'], checkpoint['current_loss']

        except Exception as e:
            self.logger.error(f"加载检查点失败: {str(e)}")
            return 0, float('inf')