import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=9, downsample=False):
        super().__init__()
        stride = 2 if downsample else 1
        pad = kernel // 2

        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=kernel, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=kernel, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)

        self.shortcut = None
        if downsample or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.shortcut is not None:
            identity = self.shortcut(identity)
        out = F.relu(out + identity)
        return out

class EMG1DCNN(nn.Module):
    def __init__(self, n_classes=3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=9, stride=1, padding=4, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )

        self.layer1 = ResidualBlock1D(32, 32, kernel=9, downsample=False)
        self.layer2 = ResidualBlock1D(32, 64, kernel=9, downsample=True)
        self.layer3 = ResidualBlock1D(64, 64, kernel=9, downsample=False)
        self.layer4 = ResidualBlock1D(64, 128, kernel=7, downsample=True)
        self.layer5 = ResidualBlock1D(128, 128, kernel=7, downsample=False)

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(p=0.3)
        self.fc = nn.Linear(128, n_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.pool(x).squeeze(-1)
        x = self.drop(x)
        return self.fc(x)
