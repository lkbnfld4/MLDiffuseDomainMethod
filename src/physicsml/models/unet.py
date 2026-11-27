import torch
from torch import nn


def _double_conv(in_c, out_c):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.GELU(),
        nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.GELU(),
    )


def _up_conv(in_c, out_c, scale=2):
    return nn.Sequential(
        nn.Upsample(scale_factor=scale, mode="bilinear", align_corners=False),
        nn.Conv2d(in_c, out_c, kernel_size=1),
    )


class EncoderBlock(nn.Module):
    def __init__(self, in_c, out_c, scale=2):
        super().__init__()
        self.conv = _double_conv(in_c, out_c)
        self.down = nn.MaxPool2d(kernel_size=scale)

    def forward(self, x):
        skip = self.conv(x)
        return self.down(skip), skip


class DecoderBlock(nn.Module):
    def __init__(self, in_c, out_c, scale=2, upsample=True):
        super().__init__()
        self.conv = _double_conv(2 * in_c, in_c)
        self.up = _up_conv(in_c, out_c, scale) if upsample else nn.Identity()

    def forward(self, x, skip):
        return self.up(self.conv(torch.cat([x, skip], dim=1)))


class UNet2d(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, levels=4, base_channels=16):
        super().__init__()
        c = base_channels
        scale = 2

        self.encoders = nn.ModuleList(
            EncoderBlock(
                in_channels if n == 0 else c * scale ** (n - 1),
                c * scale**n,
                scale,
            )
            for n in range(levels - 1)
        )

        bot_in = c * scale ** (levels - 2)
        bot_c = c * scale ** (levels - 1)
        self.bottleneck = nn.Sequential(
            _double_conv(bot_in, bot_c),
            _up_conv(bot_c, bot_in, scale),
        )

        self.decoders = nn.ModuleList(
            DecoderBlock(
                c * scale**n,
                c * scale ** (n - 1) if n > 0 else c,
                scale,
                upsample=(n > 0),
            )
            for n in reversed(range(levels - 1))
        )
        self.head = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x):
        skips = []
        for enc in self.encoders:
            x, skip = enc(x)
            skips.append(skip)

        x = self.bottleneck(x)

        for dec in self.decoders:
            x = dec(x, skips.pop())

        return self.head(x)
