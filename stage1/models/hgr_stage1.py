import torch
import torch.nn as nn
import torch.nn.functional as F


class BottleneckResidualUnit(nn.Module):
    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        stride: int = 1,
    ) -> None:
        super().__init__()

        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(
            in_channels,
            mid_channels,
            kernel_size=1,
            stride=stride,
            bias=False,
        )

        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(
            mid_channels,
            mid_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        self.bn3 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(
            mid_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            bias=False,
        )

        self.proj = None
        if stride != 1 or in_channels != out_channels:
            self.proj = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=stride,
                bias=False,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.bn1(x)
        out = F.relu(out, inplace=True)

        if self.proj is not None:
            identity = self.proj(out)

        out = self.conv1(out)
        out = self.bn2(out)
        out = F.relu(out, inplace=True)

        out = self.conv2(out)
        out = self.bn3(out)
        out = F.relu(out, inplace=True)

        out = self.conv3(out)
        out = out + identity
        return out


class ResidualGroup(nn.Module):
    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        num_units: int,
        first_stride: int,
    ) -> None:
        super().__init__()

        layers = [
            BottleneckResidualUnit(
                in_channels=in_channels,
                mid_channels=mid_channels,
                out_channels=out_channels,
                stride=first_stride,
            )
        ]

        for _ in range(1, num_units):
            layers.append(
                BottleneckResidualUnit(
                    in_channels=out_channels,
                    mid_channels=mid_channels,
                    out_channels=out_channels,
                    stride=1,
                )
            )

        self.blocks = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class ASPP(nn.Module):
    def __init__(
        self,
        in_channels: int,
        branch_channels: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        self.branch_1x1 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )

        self.branch_r1 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                branch_channels,
                kernel_size=3,
                padding=1,
                dilation=1,
                bias=False,
            ),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )

        self.branch_r3 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                branch_channels,
                kernel_size=3,
                padding=3,
                dilation=3,
                bias=False,
            ),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )

        self.branch_r6 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                branch_channels,
                kernel_size=3,
                padding=6,
                dilation=6,
                bias=False,
            ),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )

        self.branch_r12 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                branch_channels,
                kernel_size=3,
                padding=12,
                dilation=12,
                bias=False,
            ),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )

        self.branch_r18 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                branch_channels,
                kernel_size=3,
                padding=18,
                dilation=18,
                bias=False,
            ),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )

        total_channels = branch_channels * 6
        self.dropout = nn.Dropout2d(p=dropout)
        self.project = nn.Conv2d(total_channels, 1, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [
            self.branch_1x1(x),
            self.branch_r1(x),
            self.branch_r3(x),
            self.branch_r6(x),
            self.branch_r12(x),
            self.branch_r18(x),
        ]
        x = torch.cat(feats, dim=1)
        x = self.dropout(x)
        x = self.project(x)
        return x


class HGRNetStage1(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        # Stem
        self.stem = nn.Conv2d(
            in_channels=3,
            out_channels=16,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        # Residual groups
        self.group1 = ResidualGroup(
            in_channels=16,
            mid_channels=8,
            out_channels=32,
            num_units=3,
            first_stride=1,
        )

        self.group2 = ResidualGroup(
            in_channels=32,
            mid_channels=16,
            out_channels=64,
            num_units=3,
            first_stride=2,
        )

        self.group3 = ResidualGroup(
            in_channels=64,
            mid_channels=32,
            out_channels=128,
            num_units=3,
            first_stride=2,
        )

        self.aspp = ASPP(
            in_channels=128,
            branch_channels=32,
            dropout=0.2,
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]

        x = self.stem(x)
        x = self.group1(x)
        x = self.group2(x)
        x = self.group3(x)

        x = self.aspp(x)
        x = F.interpolate(
            x,
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )

        return x