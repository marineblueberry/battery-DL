import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config


class ChannelAttention(nn.Module):
    """通道注意力机制"""

    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        self.fc1 = nn.Conv1d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu = nn.ReLU()
        self.fc2 = nn.Conv1d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """空间注意力机制"""

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv1d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class CBAM(nn.Module):
    """CBAM 注意力模块"""

    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


# 定义深度神经网络模型
class BatterySOHEstimator(nn.Module):
    def __init__(self, input_size, device, use_attention=True):
        super(BatterySOHEstimator, self).__init__()
        self.device = device
        self.input_size = input_size
        self.use_attention = use_attention

        # 1. 自动计算 Input Channels (防呆) - 强制单通道
        self.in_channels = 1
        print(f"初始化网络，输入大小: {input_size}, 通道数: {self.in_channels}")

        # === [移除] Input BN ===
        # 论文理由：In regression tasks where the target (SOH) is strongly correlated 
        # with the input amplitude (Capacity), Input BN removes the crucial 
        # 'global scale' information, degrading performance.
        # self.input_bn = nn.BatchNorm1d(self.in_channels)  <-- 删除

        # === 核心修改 B: 使用 LeakyReLU 替换 ReLU ===
        # 卷积层结构调整
        self.conv1 = nn.Sequential(
            nn.Conv1d(self.in_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool1d(2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool1d(2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool1d(2)
        )

        # CBAM 注意力（仅最后一层卷积后使用）
        if self.use_attention:
            self.cbam = CBAM(128)
            print("已启用CBAM注意力机制（仅最后一层卷积后）")
        else:
            self.cbam = nn.Identity()
            print("未启用注意力机制")

        # === 核心修复：动态计算展平尺寸 ===
        # 通过前向传播一次虚拟输入来计算实际展平尺寸
        with torch.no_grad():
            dummy_input = torch.randn(1, self.in_channels, self.input_size)
            dummy_output = self.conv3(self.conv2(self.conv1(dummy_input)))
            if self.use_attention:
                dummy_output = self.cbam(dummy_output)
            self.flatten_size = dummy_output.numel()
        
        print(f"动态计算展平尺寸: {self.flatten_size}")

        # 全连接层（SOH预测头）
        self.fc = nn.Sequential(
            nn.Linear(self.flatten_size, 256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.2),  # 降低Dropout比例
            nn.Linear(256, 128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

        # 解码器 (重构曲线头)
        self.decoder = nn.Sequential(
            nn.Linear(self.flatten_size, 256),
            nn.LeakyReLU(0.1),
            nn.Linear(256, input_size * self.in_channels)
        )

        # === 核心修改 C: 显式权重初始化 ===
        self._init_weights()

        # =======================================================
        # 【新增代码】 强制校准起跑线
        # =======================================================
        # 既然去掉了 Sigmoid，输出层默认初始化会让预测值接近 0。
        # 我们强制把最后一层的 Bias 设置为 1.0，让模型一开始就输出 1.0 左右。
        # 这样它只需要学习"如何向下衰减"，而不是"如何从0爬到1再衰减"。
        if isinstance(self.fc[-1], nn.Linear):
            print("[-] 已启用 Bias 强制初始化: Setting output bias to 1.0")
            nn.init.constant_(self.fc[-1].bias, 1.0)
            # 同时把权重设得非常小，让初始输出几乎纯粹由 Bias 决定
            nn.init.normal_(self.fc[-1].weight, mean=0.0, std=0.01)

    def _init_weights(self):
        """Kaiming初始化 + Xavier初始化：适配LeakyReLU，防止梯度消失"""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                # Conv层用Kaiming初始化（适配LeakyReLU）
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                # BN层权重初始化为1，偏置为0
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                # 全连接层用Xavier初始化
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x, extract_features=False, return_recon=False):
        try:
            # 1. 维度预处理（兼容不同输入维度）
            if len(x.shape) == 4:
                x = x[:, -1, :, :]  # 适配4维输入的降维
            if len(x.shape) == 2:
                x = x.unsqueeze(1)  # 2维输入 -> 3维 (B, C, L)

            # 2. 强制单通道截取（防呆）
            if x.shape[1] > 1:
                x = x[:, 0:1, :]

            # 3. 数据类型和设备对齐
            x = x.to(dtype=torch.float32, device=self.device)

            # 4. [移除] 输入端的 BatchNorm
            # 论文理由：在回归任务中，目标(SOH)与输入幅度(容量)强相关，
            # Input BN 会移除关键的"全局尺度"信息，降低性能。
            # x = self.input_bn(x)  <-- 删除

            # 5. 卷积层前向
            x = self.conv1(x)
            x = self.conv2(x)
            x = self.conv3(x)

            # 6. CBAM注意力（仅最后一层卷积后）
            x = self.cbam(x)

            # 7. 特征展平
            features = x.view(x.size(0), -1)

            # 校验展平尺寸（可选：用于调试）
            if features.shape[1] != self.flatten_size and self.training:
                print(f"警告：展平尺寸不匹配！实际{features.shape[1]}，预期{self.flatten_size}")

            # 仅提取特征（用于后续分析/可视化）
            if extract_features and not return_recon:
                return features

            # 主任务：SOH 预测
            soh_pred = self.fc(features)

            # 辅任务：曲线重构
            if return_recon:
                recon = self.decoder(features)
                # 重构结果reshape回 (B, C, L) 格式
                recon = recon.view(x.size(0), self.in_channels, -1)
                # 若同时需要特征，返回 (SOH预测, 重构曲线, 特征)
                if extract_features:
                    return soh_pred, recon, features
                return soh_pred, recon

            # 仅返回SOH预测
            return soh_pred

        except Exception as e:
            print(f"前向传播错误: {str(e)}")
            print(f"输入张量形状: {x.shape}")
            print(f"输入张量类型: {x.dtype}")
            print(f"输入张量设备: {x.device}")
            raise

    def predict(self, data=None):
        """预测方法（适配修改后的网络结构）"""
        self.eval()  # 设置为评估模式
        with torch.no_grad():
            if data is not None:
                # 数据类型和维度预处理
                if not isinstance(data, torch.Tensor):
                    data = torch.tensor(data, dtype=torch.float32)
                if len(data.shape) == 2:
                    data = data.unsqueeze(1)  # 2维->3维
                if data.shape[1] > 1:
                    data = data[:, 0:1, :]  # 强制单通道
                # 设备对齐
                data = data.to(self.device)
                # 执行预测并返回numpy格式
                return self(data).cpu().numpy()
            else:
                # 无输入时返回示例预测
                x = torch.randn(1, self.in_channels, self.input_size, device=self.device)
                return self(x).cpu().numpy()