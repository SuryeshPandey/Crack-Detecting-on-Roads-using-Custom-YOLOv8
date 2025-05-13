import torch
import torch.nn as nn
import torch.nn.functional as F

class CoordAttention(nn.Module):
    def __init__(self, in_channels, out_channels, reduction=32):
        super(CoordAttention, self).__init__()
        mid_channels = max(8, in_channels // reduction)

        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))  # height → context
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))  # width → context

        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act = nn.ReLU()

        self.conv_h = nn.Conv2d(mid_channels, out_channels, kernel_size=1)
        self.conv_w = nn.Conv2d(mid_channels, out_channels, kernel_size=1)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()

        # Pool along H and W
        x_h = self.pool_h(x)  # → (N, C, H, 1)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)  # → (N, C, W, 1)

        y = torch.cat([x_h, x_w], dim=2)  # → (N, C, H+W, 1)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = torch.sigmoid(self.conv_h(x_h))
        a_w = torch.sigmoid(self.conv_w(x_w))

        out = identity * a_h * a_w
        return out
