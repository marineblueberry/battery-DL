import torch
import torch.nn as nn
from torch.autograd import Function
import numpy as np

# ==========================================
# 1. 梯度反转层 (Gradient Reversal Layer)
#    用于实现对抗域适应 (CDAN/DANN)
# ==========================================
class GradientReverseFunction(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None

class GradientReverseLayer(nn.Module):
    def __init__(self):
        super(GradientReverseLayer, self).__init__()

    def forward(self, x, alpha=1.0):
        return GradientReverseFunction.apply(x, alpha)

# ==========================================
# 2. CKA (Centered Kernel Alignment) 计算核心
#    用于分析层间特征相似性
# ==========================================
class CKA_Calculator:
    def __init__(self, device):
        self.device = device

    def _centering(self, K):
        n = K.shape[0]
        unit = torch.ones([n, n], device=self.device)
        I = torch.eye(n, device=self.device)
        H = I - unit / n
        return torch.matmul(torch.matmul(H, K), H)

    def _linear_kernel(self, X):
        return torch.matmul(X, X.t())

    def _rbf_kernel(self, X, sigma=None):
        GX = torch.matmul(X, X.t())
        KX = torch.diag(GX) - GX + (torch.diag(GX) - GX).t()
        if sigma is None:
            mdist = torch.median(KX[KX != 0])
            sigma = torch.sqrt(mdist)
        KX *= -0.5 / (sigma * sigma + 1e-8)
        KX = torch.exp(KX)
        return KX

    def _hsic(self, K1, K2):
        return torch.sum(self._centering(K1) * self._centering(K2))

    def calculate_cka(self, features_x, features_y, kernel='linear'):
        """
        计算两个特征矩阵的 CKA 相似度
        features_x: [N, D1]
        features_y: [N, D2] (N必须相同，维度D可以不同)
        """
        if kernel == 'linear':
            K1 = self._linear_kernel(features_x)
            K2 = self._linear_kernel(features_y)
        else:
            K1 = self._rbf_kernel(features_x)
            K2 = self._rbf_kernel(features_y)

        hsic_xy = self._hsic(K1, K2)
        hsic_xx = self._hsic(K1, K1)
        hsic_yy = self._hsic(K2, K2)

        return hsic_xy / (torch.sqrt(hsic_xx * hsic_yy) + 1e-8)