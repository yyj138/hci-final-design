"""手写数字分类网络：全连接网络（4 层 MLP）。

结构：784 -> 512 -> 256 -> 128 -> 10
激活函数 ReLU，隐藏层后接 Dropout 抑制过拟合。
"""
import torch.nn as nn


class DigitFCNet(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)