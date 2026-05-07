import torch
import torch.nn as nn
import torch.nn.functional as F


class BottleneckResidualUnit(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, stride=1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=stride, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, bias=False)
        self.proj = None
        if stride != 1 or in_channels != out_channels:
            self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(x), inplace=True)
        if self.proj is not None:
            identity = self.proj(out)
        out = self.conv1(out)
        out = F.relu(self.bn2(out), inplace=True)
        out = self.conv2(out)
        out = F.relu(self.bn3(out), inplace=True)
        out = self.conv3(out)
        return out + identity


class ResidualGroup(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, num_units, first_stride):
        super().__init__()
        layers = [BottleneckResidualUnit(in_channels, mid_channels, out_channels, first_stride)]
        for _ in range(1, num_units):
            layers.append(BottleneckResidualUnit(out_channels, mid_channels, out_channels, 1))
        self.blocks = nn.Sequential(*layers)

    def forward(self, x):
        return self.blocks(x)


class ASPP(nn.Module):
    def __init__(self, in_channels, branch_channels=32, dropout=0.2):
        super().__init__()
        self.branch_1x1 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )
        self.branch_r1 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=3, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )
        self.branch_r3 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=3, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )
        self.branch_r6 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=3, padding=6, dilation=6, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )
        self.branch_r12 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=3, padding=12, dilation=12, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )
        self.branch_r18 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=3, padding=18, dilation=18, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout2d(p=dropout)
        self.project = nn.Conv2d(branch_channels * 6, 1, kernel_size=1, bias=True)

    def forward(self, x):
        feats = [self.branch_1x1(x), self.branch_r1(x), self.branch_r3(x), self.branch_r6(x), self.branch_r12(x), self.branch_r18(x)]
        x = torch.cat(feats, dim=1)
        x = self.dropout(x)
        return self.project(x)


class SegModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.group1 = ResidualGroup(16, 8, 32, num_units=3, first_stride=1)
        self.group2 = ResidualGroup(32, 16, 64, num_units=3, first_stride=2)
        self.group3 = ResidualGroup(64, 32, 128, num_units=3, first_stride=2)
        self.aspp = ASPP(128, branch_channels=32, dropout=0.2)

    def forward(self, x):
        input_size = x.shape[-2:]
        x = self.stem(x)
        x = self.group1(x)
        x = self.group2(x)
        x = self.group3(x)
        x = self.aspp(x)
        return F.interpolate(x, size=input_size, mode="bilinear", align_corners=False)


class RecModel(nn.Module):
    def __init__(self, num_classes, seg_model):
        super().__init__()
        self.seg_model = seg_model
        for param in self.seg_model.parameters():
            param.requires_grad = False

        self.stream1 = nn.Sequential(
            nn.Conv2d(21, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveMaxPool2d((1, 1)),
        )
        self.stream2 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=3),
            nn.Conv2d(16, 32, kernel_size=3, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.AdaptiveMaxPool2d((1, 1)),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(96, 64, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, rgb, kp_heatmaps):
        with torch.no_grad():
            seg_logits = self.seg_model(rgb)
            seg_prob = torch.sigmoid(seg_logits)
        stream1_out = self.stream1(kp_heatmaps)
        stream2_out = self.stream2(seg_prob)
        fused = torch.cat((stream1_out, stream2_out), dim=1)
        return self.classifier(self.fusion(fused))
