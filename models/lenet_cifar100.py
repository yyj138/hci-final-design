"""CIFAR-100 图像分类网络：LeNet-5（经典卷积结构，适配 3 通道输入与 100 类输出）。

结构：
    Conv(3->6, k5) -> ReLU -> AvgPool(2)      : 6 x 14 x 14
    Conv(6->16, k5) -> ReLU -> AvgPool(2)     : 16 x 5 x 5
    FC(400->120) -> ReLU -> FC(120->84) -> ReLU -> FC(84->100)
"""
import torch.nn as nn


class LeNet5(nn.Module):
    def __init__(self, num_classes: int = 100):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=5),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(inplace=True),
            nn.Linear(120, 84),
            nn.ReLU(inplace=True),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))