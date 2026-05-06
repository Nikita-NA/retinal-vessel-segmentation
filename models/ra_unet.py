"""
RA-UNet — Residual Attention U-Net
Combines residual blocks (ResNet-style) with attention gates.
Third model in the comparison.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.attention_unet import AttentionGate


class ResidualBlock(nn.Module):
    """Conv-BN-ReLU x2 with residual connection."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        # 1x1 projection if channels differ
        self.skip = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch)
        ) if in_ch != out_ch else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.conv(x) + self.skip(x))


class ResDown(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.res  = ResidualBlock(in_ch, out_ch)

    def forward(self, x):
        return self.res(self.pool(x))


class ResAttentionUp(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up  = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.att = AttentionGate(F_g=in_ch // 2, F_l=skip_ch, F_int=skip_ch // 2)
        self.res = ResidualBlock(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        diffY = skip.size(2) - x.size(2)
        diffX = skip.size(3) - x.size(3)
        x = F.pad(x, [diffX//2, diffX-diffX//2,
                       diffY//2, diffY-diffY//2])
        skip_att = self.att(g=x, x=skip)
        x = torch.cat([skip_att, x], dim=1)
        return self.res(x)


class RAUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, features=[32, 64, 128, 256]):
        super().__init__()
        f = features
        self.inc        = ResidualBlock(in_channels, f[0])
        self.down1      = ResDown(f[0], f[1])
        self.down2      = ResDown(f[1], f[2])
        self.down3      = ResDown(f[2], f[3])
        self.bottleneck = ResidualBlock(f[3], f[3]*2)

        self.up1 = ResAttentionUp(f[3]*2, f[3], f[3])
        self.up2 = ResAttentionUp(f[3],   f[2], f[2])
        self.up3 = ResAttentionUp(f[2],   f[1], f[1])
        self.up4 = ResAttentionUp(f[1],   f[0], f[0])

        self.outc = nn.Conv2d(f[0], out_channels, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.bottleneck(x4)

        x = self.up1(x5, x4)
        x = self.up2(x,  x3)
        x = self.up3(x,  x2)
        x = self.up4(x,  x1)
        return torch.sigmoid(self.outc(x))
