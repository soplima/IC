import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """
    Basic ResNet block.

    Structure:
        Conv -> BN -> ReLU
        Conv -> BN
        Add shortcut
        ReLU

    Shortcut allows gradients to flow through deeper networks.
    """

    def __init__(self, in_channels, out_channels, activation):
        super().__init__()

        self.activation = activation

        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)

        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.activation(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        out += identity

        return self.activation(out)


class SmallResNet(nn.Module):
    """
    Small ResNet for regression.

    Pipeline:

    Image
      ↓
    Stem Conv
      ↓
    Residual Block
      ↓
    MaxPool
      ↓
    Residual Block
      ↓
    MaxPool
      ↓
    Residual Block
      ↓
    Global Average Pool
      ↓
    Fully Connected Layers
      ↓
    Predicted lesion diameter
    """

    def __init__(
        self,
        channels=32,
        hidden=256,
        activation="relu",
        dropout=0.0,
    ):
        super().__init__()

        if activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "gelu":
            self.activation = nn.GELU()
        else:
            self.activation = nn.SiLU()

        self.stem = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1),
            self.activation,
        )

        self.layer1 = ResidualBlock(channels, channels, self.activation)
        self.down1 = nn.MaxPool2d(2)

        self.layer2 = ResidualBlock(channels, channels * 2, self.activation)
        self.down2 = nn.MaxPool2d(2)

        self.layer3 = ResidualBlock(channels * 2, channels * 4, self.activation)

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * 4, hidden),
            self.activation,
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        x = self.stem(x)

        x = self.layer1(x)
        x = self.down1(x)

        x = self.layer2(x)
        x = self.down2(x)

        x = self.layer3(x)

        x = self.pool(x)

        x = self.head(x)

        return x
