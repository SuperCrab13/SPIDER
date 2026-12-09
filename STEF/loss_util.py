import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class HSICLoss(nn.Module):
    """
    Hilbert-Schmidt Independence Criterion
    """
    def __init__(self, sigma=1.0):
        super().__init__()
        self.sigma = sigma
        
    def _rbf_kernel(self, X):
        """RBF kernel"""
        X_sqnorms = (X ** 2).sum(1)
        K = -2. * torch.mm(X, X.t()) + X_sqnorms.unsqueeze(1) + X_sqnorms.unsqueeze(0)
        K = torch.exp(-K / (2. * self.sigma ** 2))
        return K
        
    def forward(self, z1, z2):
        """
        """
        batch_size = z1.shape[0]

        H = torch.eye(batch_size, device=z1.device) - 1.0 / batch_size

        K = self._rbf_kernel(z1)
        L = self._rbf_kernel(z2)
        
        # HSIC = trace(K H L H) / (n-1)^2
        K_center = H @ K @ H
        L_center = H @ L @ H
        
        hsic = torch.trace(K_center @ L_center) / ((batch_size - 1) ** 2)
        
        return hsic


class RandomFeaturesMMD(nn.Module):
    def __init__(self, input_dim, n_features=32, sigma=1.0):
        super().__init__()
        self.n_features = n_features
        self.sigma = sigma
        self.W = nn.Parameter(torch.randn(input_dim, n_features) / sigma, requires_grad=False)
        self.b = nn.Parameter(torch.rand(n_features) * 2 * torch.pi, requires_grad=False)
    
    def phi(self, x):
        return torch.cos(x @ self.W + self.b) * np.sqrt(2.0 / self.n_features)
    
    def forward(self, x, y):
        fx = self.phi(x).mean(dim=0)
        fy = self.phi(y).mean(dim=0)
        return torch.norm(fx - fy, p=2) ** 2


class InfoNCELoss(nn.Module):
    def __init__(self, temperature: float = 0.07, learnable: bool = True):
        super().__init__()
        init_val = torch.tensor(1.0 / temperature).log()
        if learnable:
            self.logit_scale = nn.Parameter(init_val)
        else:
            self.register_buffer("logit_scale", init_val)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)

        B = z1.size(0)
        scale = self.logit_scale.exp()          # = 1/tau

        logits = z1 @ z2.t() * scale

        labels = torch.arange(B, device=z1.device)

        loss_12 = F.cross_entropy(logits, labels)
        loss_21 = F.cross_entropy(logits.t(), labels)
        return 0.5 * (loss_12 + loss_21)
