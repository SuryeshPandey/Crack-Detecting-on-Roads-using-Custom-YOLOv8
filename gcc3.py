import torch
import torch.nn as nn
import torch.nn.functional as F

class GCC3(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        # 3 different convs: 3x3, 5x5, and dilated 3x3
        self.conv1 = nn.Conv2d(in_channels, in_channels // 4, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels, in_channels // 4, kernel_size=5, padding=2)
        self.dilated = nn.Conv2d(in_channels, in_channels // 4, kernel_size=3, padding=2, dilation=2)

        # final 1x1 to merge features
        self.merge = nn.Conv2d(in_channels // 4 * 3, in_channels, kernel_size=1)

        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.dilated(x)
        out = torch.cat([x1, x2, x3], dim=1)
        out = self.merge(out)
        out = self.bn(out)
        return self.relu(out)
