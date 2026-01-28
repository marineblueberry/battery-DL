import torch
import torch.nn as nn
import numpy as np
import logging
from pathlib import Path
from datetime import datetime
from model import BatterySOHEstimator
import torch.nn.functional as F
from config import Config


class GaussianSmoothing(nn.Module):
    """
    用于 Loss 的不可训练高斯平滑层
    """
    def __init__(self, channels=1, kernel_size=5, sigma=1.0, dim=1):
        super(GaussianSmoothing, self).__init__()
        # 生成高斯核
        x_cord = torch.arange(kernel_size).float() - kernel_size // 2
        gaussian_kernel = torch.exp(-(x_cord ** 2) / (2 * sigma ** 2))
        gaussian_kernel = gaussian_kernel / gaussian_kernel.sum()
        
        # Reshape 为 Conv1d 权重 (C, 1, K)
        self.weight = nn.Parameter(gaussian_kernel.view(1, 1, kernel_size).repeat(channels, 1, 1), requires_grad=False)
        self.padding = kernel_size // 2
        self.groups = channels

    def forward(self, x):
        # x: (B, C, L) -> (B, 1, 200)
        return F.conv1d(x, self.weight, padding=self.padding, groups=self.groups)


class SoftPeakLoss(nn.Module):
    def __init__(self, device, grid_size=200, beta=10.0):
        """
        :param beta: 温度系数。Beta 越大，聚焦越准（越像 max）；Beta 越小，越平滑（越抗噪）。推荐 100。
        """
        super(SoftPeakLoss, self).__init__()
        self.device = device
        self.beta = beta
        # 生成坐标轴 [0, 1/200, 2/200, ..., 1.0]
        self.indices = torch.linspace(0, 1, grid_size).to(device)
        
        # === 边缘抑制掩码 ===
        # 不动电压区间，但我们知道物理上 IC 峰绝不会出现在刚开始(0-5)或刚结束(195-200)
        # 用这个 mask 把首尾的伪影（特别是 4.2V 那里）压死
        self.mask = torch.ones(grid_size).to(device)
        self.mask[:10] = 0   # 忽略前 10 个点
        self.mask[-10:] = 0  # 忽略后 10 个点 (完美避开 4.2V 伪影)

    def get_peak_features(self, x):
        """
        输入: (Batch, 1, 200)
        输出: (Position_Expectation, Height_Expectation)
        """
        # 1. 预处理：去掉负值 (IC 峰通常是正的) 并应用边缘掩码
        x_masked = F.relu(x) * self.mask.view(1, 1, -1)
        
        # 2. 计算 Softmax 概率分布
        # (Batch, 1, 200)
        # beta 用于放大峰值差异，让 softmax 更尖锐
        weights = F.softmax(x_masked * self.beta, dim=-1)
        
        # 3. 计算位置 (重心) -> 可导！
        # sum( p_i * index_i )
        pos_expectation = torch.sum(weights * self.indices.view(1, 1, -1), dim=-1)
        
        # 4. 计算高度 (期望高度) -> 可导！
        # sum( p_i * value_i )
        height_expectation = torch.sum(weights * x_masked, dim=-1)
        
        return pos_expectation, height_expectation

    def forward(self, pred_ic, true_ic):
        # 获取真实值的特征 (不需要梯度，但用同样的方法提取最稳健)
        with torch.no_grad():
            true_pos, true_height = self.get_peak_features(true_ic)


            
        # 获取预测值的特征 (需要梯度)
        pred_pos, pred_height = self.get_peak_features(pred_ic)
        if np.random.rand() < 0.01:  # 随机抽样打印，别刷屏
            print(f"\n[Debug] True Pos: {true_pos[0].item():.4f} | Pred Pos: {pred_pos[0].item():.4f}")

        # === Loss 计算 ===
        # 1. 位置 Loss (最重要的 SOH 特征：峰位左移)
        loss_pos = F.mse_loss(pred_pos, true_pos)
        
        # 2. 高度 Loss (次要特征)
        loss_height = F.mse_loss(pred_height, true_height)
        
        # 权重建议：位置极其重要，高度容易受噪声影响，给小一点
        return 10.0 * loss_pos + 1.0 * loss_height


# ==========================================
# 在 trainer.py 中替换原有的 mmd_loss
# ==========================================
def monotonicity_loss(pred_soh, true_soh, margin=0.0):
    """
    成对排序损失：
    如果 True_SOH_i > True_SOH_j，则要求 Pred_SOH_i > Pred_SOH_j
    """
    # 生成所有配对索引
    batch_size = pred_soh.size(0)
    # 简单的做法：利用广播机制构建矩阵

    # 真实值的差分矩阵: diff_true[i, j] = true[i] - true[j]
    diff_true = true_soh.view(-1, 1) - true_soh.view(1, -1)

    # 预测值的差分矩阵
    diff_pred = pred_soh.view(-1, 1) - pred_soh.view(1, -1)

    # 我们只关心 true[i] > true[j] 的那些对子 (即 diff_true > 0)
    # 对于这些对子，我们希望 diff_pred 也 > 0
    # 如果 diff_pred < 0，说明违背了单调性，需要惩罚

    mask = (diff_true > 0.01).float()  # 只有当真实SOH差距足够大时才约束，避免噪声干扰

    # Loss = ReLU( -diff_pred ) * mask
    # 含义：应该 diff_pred > 0，如果 < 0，则 loss = -diff_pred (正数)
    loss = torch.relu(margin - diff_pred) * mask

    return loss.sum() / (mask.sum() + 1e-6)
def guassian_kernel(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    """计算高斯核矩阵"""
    n_samples = int(source.size()[0]) + int(target.size()[0])
    total = torch.cat([source, target], dim=0)

    total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
    total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
    L2_distance = ((total0 - total1) ** 2).sum(2)

    if fix_sigma:
        bandwidth = fix_sigma
    else:
        bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)

    bandwidth /= kernel_mul ** (kernel_num // 2)
    bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]

    kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]
    return sum(kernel_val)


def mmd_loss(source_features, target_features):
    """
    多核 MMD 损失 (MK-MMD)
    比简单的均值匹配更强，能拉齐分布的形状
    """
    batch_size = int(source_features.size()[0])
    kernels = guassian_kernel(source_features, target_features,
                              kernel_mul=8.0, kernel_num=5, fix_sigma=None)

    XX = kernels[:batch_size, :batch_size]
    YY = kernels[batch_size:, batch_size:]
    XY = kernels[:batch_size, batch_size:]
    YX = kernels[batch_size:, :batch_size]

    loss = torch.mean(XX + YY - XY - YX)
    return loss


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
        self.student = BatterySOHEstimator(input_len, device=self.device).to(self.device)
        self.teacher = BatterySOHEstimator(input_len, device=self.device).to(self.device)

        # 初始化时 Teacher 权重 = Student 权重
        self.teacher.load_state_dict(self.student.state_dict())
        self.peak_loss_fn = SoftPeakLoss(self.device).to(self.device)

        # Teacher 不需要梯度 (只通过 EMA 更新)
        for param in self.teacher.parameters():
            param.requires_grad = False

        # 初始化高斯平滑器
        self.smoother = GaussianSmoothing(channels=1, kernel_size=7, sigma=1.0).to(self.device)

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
        for ema_param, param in zip(self.teacher.parameters(), self.student.parameters()):
            ema_param.data.mul_(alpha).add_(param.data, alpha=1 - alpha)

    def get_current_consistency_weight(self, epoch):
        """Ramp-up 策略：计算当前一致性 Loss 的权重"""
        return self.config.CONSISTENCY_WEIGHT * self.sigmoid_rampup(epoch, self.config.CONSISTENCY_RAMPUP)

    @staticmethod
    def sigmoid_rampup(current, rampup_length):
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

    # ===== [删除或注释掉旧的 physics_loss] =====
    # def physics_loss(self, pred_soh):
    #     """物理约束 Loss"""
    #     loss = 0.0
    #     # 1. 边界约束
    #     loss += torch.mean(torch.relu(pred_soh - 1.0) + torch.relu(0.0 - pred_soh))
    #     # 2. 单调性约束 (Batch内近似)
    #     if pred_soh.shape[0] > 1:
    #         diff = pred_soh[1:] - pred_soh[:-1]
    #         loss += torch.mean(torch.relu(diff))
    #     return loss

    def train_epoch(self, source_loader, target_loader, epoch):
        """
        单轮训练函数（整合模块化Loss、MMD预热、维度适配）
        :param source_loader: 源域数据加载器
        :param target_loader: 目标域数据加载器
        :param epoch: 当前训练轮次
        :return: 平均总损失、平均监督损失
        """
        self.student.train()
        self.teacher.train()

        # 损失累计器（模块化管理，便于复用和调试）
        total_loss_meter = 0
        loss_dict = {
            'sup': 0.0, 'cons': 0.0, 'mmd': 0.0,
            'phy': 0.0, 'recon': 0.0, 'deriv': 0.0
        }

        # 1. 计算动态权重（复用原有逻辑）
        # 一致性损失权重（带ramp-up）
        consistency_weight = self.get_current_consistency_weight(epoch)
        # MMD域适应权重（前20epoch预热）
        if epoch < 20:
            current_domain_weight = 0.0
        else:
            current_domain_weight = self.config.DOMAIN_LOSS_WEIGHT * min(1.0, (epoch - 20) / 20)

        # 2. 初始化数据迭代器（复用原有逻辑）
        iter_source = iter(source_loader)
        iter_target = iter(target_loader)
        num_batches = max(len(source_loader), len(target_loader))

        # 3. 批量训练循环
        for batch_idx in range(num_batches):
            # ===== 数据加载（复用+防呆）=====
            try:
                src_data, src_label = next(iter_source)
            except StopIteration:
                iter_source = iter(source_loader)
                src_data, src_label = next(iter_source)

            try:
                tgt_data = next(iter_target)
                if isinstance(tgt_data, (list, tuple)):
                    tgt_data = tgt_data[0]  # 兼容多返回值的加载器
            except StopIteration:
                iter_target = iter(target_loader)
                tgt_data = next(iter_target)
                if isinstance(tgt_data, (list, tuple)):
                    tgt_data = tgt_data[0]

            # 设备和数据类型统一（复用）
            src_data = src_data.to(self.device, dtype=torch.float32)
            src_label = src_label.to(self.device, dtype=torch.float32)
            tgt_data = tgt_data.to(self.device, dtype=torch.float32)

            # ===== Mean Teacher 噪声添加（复用）=====
            tgt_data_student = self.add_noise(tgt_data)
            tgt_data_teacher = self.add_noise(tgt_data)

            # ===== 前向传播（复用+优化）=====
            self.optimizer.zero_grad()

            # Student 前向：一次调用获取预测、重构、特征（减少前向次数）
            student_src_pred, student_src_recon, student_src_features = self.student(
                src_data, return_recon=True, extract_features=True
            )
            # 目标域仅提取特征
            student_tgt_features = self.student(tgt_data, extract_features=True)
            # 目标域带噪声预测
            student_tgt_pred = self.student(tgt_data_student)

            # Teacher 前向（无梯度）
            with torch.no_grad():
                teacher_tgt_pred = self.teacher(tgt_data_teacher)

            # ===== 模块化 Loss 计算 (修复版) =====
            
            # 0. 准备掩码 (Masking Logic)
            # src_label 形状通常是 (B, 1)
            if self.config.TRAINING_MODE == 'expert':
                # [专家模式]：只关注 SOH < 0.92 的困难样本
                # 对于 SOH > 0.92 的样本，权重设为 0 (完全忽略)
                # 这样模型就会被迫专注于解决低 SOH 的非线性问题
                mask = (src_label < 0.92).float()
                
                # 如果一个 Batch 里全是高 SOH 数据，防止除以 0
                if mask.sum() == 0:
                    mask_valid = False
                else:
                    mask_valid = True
            else:
                # [通用模式]：关注所有数据
                mask = torch.ones_like(src_label)
                mask_valid = True

            # 1. 监督损失 (应用 Mask)
            # 使用 reduction='none' 获取每个样本的 loss，然后乘以 mask
            raw_loss_sup = nn.MSELoss(reduction='none')(student_src_pred, src_label)
            if mask_valid:
                loss_sup = (raw_loss_sup * mask).sum() / (mask.sum() + 1e-6)
            else:
                loss_sup = torch.tensor(0.0, device=self.device)

            # 2. 一致性损失（Student/Teacher目标域预测对齐）
            loss_cons = nn.MSELoss()(student_tgt_pred, teacher_tgt_pred)

            # 3. 域适应损失（MMD：源/目标域特征分布对齐）
            loss_mmd = mmd_loss(student_src_features, student_tgt_features)

            # 4. 物理约束（应用 Mask）
            if mask_valid:
                loss_phy = monotonicity_loss(student_src_pred * mask, src_label * mask)
            else:
                loss_phy = torch.tensor(0.0, device=self.device)

            # 5. 重构损失（Q曲线重构）
            # 现在的 true_input 就是 Q 曲线 (B, 200)
            if len(src_data.shape) == 3:
                true_input = src_data[:, 0, :]
            else:
                true_input = src_data
                
            loss_recon = nn.MSELoss()(student_src_recon, true_input)

            # ====================================================
            # 6. 导数约束损失 (使用SoftPeakLoss替代原来的MSE)
            # ====================================================
            strategy = self.config.DERIV_STRATEGY

            # 如果策略是 'none'，直接为 0
            if strategy == 'none':
                loss_deriv = torch.tensor(0.0, device=self.device)
            
            else:
                # 只有 static 或 dynamic 模式才需要计算导数
                
                # A. 预处理：高斯平滑 + 差分计算 IC
                # ------------------------------------------------
                if len(student_src_recon.shape) == 2:
                    student_src_recon_reshaped = student_src_recon.unsqueeze(1)
                else:
                    student_src_recon_reshaped = student_src_recon
                
                if len(true_input.shape) == 2:
                    true_input_reshaped = true_input.unsqueeze(1)
                else:
                    true_input_reshaped = true_input
                
                smooth_pred = self.smoother(student_src_recon_reshaped)
                smooth_true = self.smoother(true_input_reshaped)

                # 使用 prepend 参数，复制第一个元素填充，保持长度为 200
                # 物理含义：假设第0个时刻的导数为0 (因为 diff(x[0], x[0]) = 0)
                pred_ic = torch.diff(smooth_pred, dim=-1, prepend=smooth_pred[:, :, :1])
                true_ic = torch.diff(smooth_true, dim=-1, prepend=smooth_true[:, :, :1])

                # B. 生成 Mask (控制哪些样本参与 Loss 计算)
                # ------------------------------------------------
                if strategy == 'dynamic':
                    # [Dynamic模式]: 仅 SOH < 0.92 的样本参与
                    # 解释: 高 SOH 时 IC 变化微小，强制约束会引入噪声
                    mask_deriv = (src_label < self.config.DERIV_THRESHOLD).float()
                else:
                    # [Static模式]: 所有样本都参与
                    mask_deriv = torch.ones_like(src_label)

                # 使用进阶的 SoftPeakLoss
                loss_deriv = self.peak_loss_fn(pred_ic, true_ic)
                
                # 如果是 dynamic 策略，依然乘上 mask (只对低 SOH 生效)
                if strategy == 'dynamic':
                    # mask_deriv 是 (B, 1)，loss_deriv 是标量，需要广播或者加权平均
                    # 简单做法：按有效样本比例缩放loss
                    valid_ratio = mask_deriv.sum() / (mask_deriv.shape[0] + 1e-6)
                    loss_deriv = loss_deriv * valid_ratio

            # ====================================================
            # End of 导数逻辑
            # ====================================================

            # ===== 总 Loss 加权求和 =====
            final_loss = (
                    self.config.LAMBDA_SUP * loss_sup +
                    self.config.LAMBDA_CONS * loss_cons * consistency_weight +
                    self.config.LAMBDA_MMD * loss_mmd * current_domain_weight +
                    self.config.LAMBDA_PHY * loss_phy +
                    self.config.LAMBDA_RECON * loss_recon +
                    self.config.LAMBDA_DERIV * loss_deriv
            )

            # ===== 反向传播与优化（修改这里）=====
            self.optimizer.zero_grad()
            final_loss.backward()
            
            # 【新增】梯度裁剪：防止梯度爆炸导致权重变成 NaN
            # max_norm 一般设为 1.0 或 5.0
            torch.nn.utils.clip_grad_norm_(self.student.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            # 更新Teacher EMA权重
            self.update_ema_variables(self.config.EMA_DECAY)

            # ===== 损失累计（复用+模块化）=====
            total_loss_meter += final_loss.item()
            loss_dict['sup'] += loss_sup.item()
            loss_dict['cons'] += loss_cons.item()
            loss_dict['mmd'] += loss_mmd.item()
            loss_dict['phy'] += loss_phy.item()
            loss_dict['recon'] += loss_recon.item()
            loss_dict['deriv'] += loss_deriv.item()

        # 4. 计算平均损失（复用+防呆）
        avg_total_loss = total_loss_meter / num_batches if num_batches > 0 else 0.0
        for k in loss_dict:
            loss_dict[k] = loss_dict[k] / num_batches if num_batches > 0 else 0.0

        # 5. 详细日志打印（调试用，复用+增强）
        if epoch % 10 == 0 and self.config.DEBUG_LOSS_DETAILS:
            print(f"\n[Epoch {epoch}] Training Loss Details:")
            print(f"  Total Loss: {avg_total_loss:.4f}")
            print(f"  ├─ Supervised Loss: {loss_dict['sup']:.4f} (λ={self.config.LAMBDA_SUP})")
            print(f"  ├─ MMD Loss: {loss_dict['mmd']:.4f} (λ={self.config.LAMBDA_MMD * current_domain_weight:.4f})")
            print(
                f"  ├─ Consistency Loss: {loss_dict['cons']:.4f} (λ={self.config.LAMBDA_CONS * consistency_weight:.4f})")
            print(f"  ├─ Reconstruction Loss: {loss_dict['recon']:.4f} (λ={self.config.LAMBDA_RECON})")
            print(f"  ├─ Derivative Loss: {loss_dict['deriv']:.4f} (λ={self.config.LAMBDA_DERIV})")
            print(f"  └─ Physics Loss: {loss_dict['phy']:.4f} (λ={self.config.LAMBDA_PHY})")

        # 兼容原有返回值：平均总损失、平均监督损失
        return avg_total_loss, loss_dict['sup']

    def save_checkpoint(self, epoch, loss):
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
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
            torch.save(checkpoint, checkpoint_path)
        except Exception as e:
            self.logger.error(f"保存检查点失败: {str(e)}")

    def load_checkpoint(self, checkpoint_path):
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.student.load_state_dict(checkpoint['student_state_dict'])
            self.teacher.load_state_dict(checkpoint['teacher_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.global_step = checkpoint['global_step']
            return checkpoint['epoch'], checkpoint['current_loss']
        except Exception as e:
            print(f"加载检查点失败: {str(e)}")
            return 0, float('inf')