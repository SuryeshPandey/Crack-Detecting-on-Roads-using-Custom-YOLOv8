import torch
import torch.nn as nn
import torch.nn.functional as F

class SGAM(nn.Module):
    def __init__(self, channels, groups=8):
        super(SGAM, self).__init__()
        self.groups = groups
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.channel_attention = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 1, groups=groups),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, 1, groups=groups),
            nn.Sigmoid()
        )

        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Channel attention
        ca = self.avg_pool(x)
        ca = self.channel_attention(ca)
        x = x * ca

        # Spatial attention
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        sa = self.spatial_attention(torch.cat([max_out, avg_out], dim=1))
        x = x * sa

        return x
