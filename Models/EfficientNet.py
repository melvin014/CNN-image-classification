import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
# Squeeze-and-Excitation Block
# -----------------------------
class SqueezeExcitation(nn.Module):
    def __init__(self, in_channels, se_ratio=0.25):
        super().__init__()
        hidden = max(1, int(in_channels * se_ratio))
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, hidden, 1),
            nn.SiLU(),
            nn.Conv2d(hidden, in_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.se(x)


# -----------------------------
# MBConv (EfficientNet)
# -----------------------------
class MBConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, expansion=4, se_ratio=0.25, drop_connect=0.0):
        super().__init__()

        hidden_ch = in_ch * expansion
        self.use_residual = (stride == 1 and in_ch == out_ch)
        self.drop_connect_rate = drop_connect

        layers = []

        # 1) Expansion
        if expansion != 1:
            layers += [
                nn.Conv2d(in_ch, hidden_ch, 1, bias=False),
                nn.BatchNorm2d(hidden_ch),
                nn.SiLU()
            ]

        # 2) Depthwise
        layers += [
            nn.Conv2d(hidden_ch, hidden_ch, 3, stride, 1, groups=hidden_ch, bias=False),
            nn.BatchNorm2d(hidden_ch),
            nn.SiLU()
        ]

        # 3) SE
        layers.append(SqueezeExcitation(hidden_ch, se_ratio))

        # 4) Projection
        layers += [
            nn.Conv2d(hidden_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch)
        ]

        self.conv = nn.Sequential(*layers)

    def _drop_connect(self, x, p):
        if p == 0.0 or not self.training:
            return x
        keep = 1 - p
        mask = torch.rand(x.shape[0], 1, 1, 1, device=x.device) < keep
        return x / keep * mask

    def forward(self, x):
        out = self.conv(x)
        if self.use_residual:
            out = self._drop_connect(out, self.drop_connect_rate)
            return x + out
        return out


# -----------------------------
# EfficientNet for CIFAR-10
# -----------------------------
class EfficientNetCIFAR(nn.Module):
    def __init__(self, num_classes=10, width=1.0, depth=1.0):
        super().__init__()

        # Base model configuration (like EfficientNet-B0 but adapted to 32×32)
        settings = [
            # in, out, depth, stride, expansion
            (32, 16, 1, 1, 1),
            (16, 24, 2, 2, 6),
            (24, 40, 2, 2, 6),
            (40, 80, 3, 2, 6),
            (80, 112, 3, 1, 6),
            (112, 192, 4, 2, 6),
            (192, 320, 1, 1, 6),
        ]

        # Apply width + depth multipliers
        def scale_ch(c): return max(8, int(c * width))
        def scale_depth(d): return max(1, int(d * depth))

        # Stem (NO downsampling for CIFAR)
        stem_ch = scale_ch(32)
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_ch, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(stem_ch),
            nn.SiLU()
        )

        blocks = []
        in_ch = stem_ch
        drop_connect_rate = 0.2  # common for EfficientNet

        block_id = 0
        total_blocks = sum(scale_depth(s[2]) for s in settings)

        # Build stages
        for in_base, out_base, d, stride, exp in settings:
            out_ch = scale_ch(out_base)
            depth_n = scale_depth(d)

            for i in range(depth_n):
                b_stride = stride if i == 0 else 1

                # Linearly increasing drop-connect
                dc = drop_connect_rate * block_id / total_blocks

                blocks.append(
                    MBConvBlock(
                        in_ch,
                        out_ch,
                        stride=b_stride,
                        expansion=exp,
                        se_ratio=0.25,
                        drop_connect=dc
                    )
                )
                in_ch = out_ch
                block_id += 1

        self.blocks = nn.Sequential(*blocks)

        # Head
        head_ch = scale_ch(1280)
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, head_ch, 1, bias=False),
            nn.BatchNorm2d(head_ch),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(head_ch, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x


# Handy constructor
def EfficientNetB0_big():
    return EfficientNetCIFAR(width=1.0, depth=1.0)

def EfficientNet_Tiny():
    return EfficientNetCIFAR(width=0.5,depth=0.75)