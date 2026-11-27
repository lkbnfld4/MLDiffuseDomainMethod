from torch import nn


class DilatedCNN(nn.Module):
    """coprime dilated CNN (B, C, H, W)."""

    def __init__(
        self,
        in_channels=3,
        out_channels=1,
        channels=32,
        dilations=(1, 2, 5, 7, 11, 13),
    ):
        super().__init__()
        layers = []
        c_in = in_channels
        for d in dilations:
            layers.append(self._conv_block(c_in, channels, dilation=d))
            c_in = channels
        layers.append(nn.Conv2d(channels, out_channels, kernel_size=1))
        self.net = nn.Sequential(*layers)

    @staticmethod
    def _conv_block(in_c, out_c, dilation=1):
        # padding = dilation * (kernel_size - 1) // 2
        return nn.Sequential(
            nn.Conv2d(
                in_c,
                out_c,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_c),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)
