"""Small CNN used for all methods. Single 10-class output head."""
import torch
import torch.nn as nn

class SmallCNN(nn.Module):
    def __init__(self, num_classes=10, conv1=32, conv2=64, fc1=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, conv1, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                      # 28 -> 14
            nn.Conv2d(conv1, conv2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                      # 14 -> 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv2 * 7 * 7, fc1),
            nn.ReLU(),
            nn.Linear(fc1, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

def count_params(model):
    return sum(p.numel() for p in model.parameters())
