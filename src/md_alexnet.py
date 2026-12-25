"""MD-AlexNet from Garillos-Manliguez and Chiang (2021), Sensors 21:1288, Figure 7, in PyTorch.

Layers as in the figure, for a 32 x 32 input:
    Conv1 48 filters 3x3 stride 2 -> 15x15, max pool 3x3 stride 1 -> 13x13
    Conv2 128 filters 3x3 stride 2 -> 6x6, max pool 2x2 stride 1 -> 5x5
    Conv3 192 filters 2x2 stride 1 -> 4x4
    Conv4 192 filters 2x2 stride 1 -> 3x3
    Conv5 128 filters 2x2 stride 1 -> 2x2, max pool 2x2 stride 1 -> 1x1
    FC 2048, dropout 0.4, FC 2048, dropout 0.4, FC n_classes
With 153 input channels this has 4,938,982 parameters, the number in the paper's Table 3.

The paper used Keras. Where Keras and PyTorch defaults differ, the Keras ones are copied:
no padding, Glorot uniform weights and zero biases. ReLU follows every convolution and the two
hidden FC layers, as in AlexNet; the figure does not draw the activations.
The softmax is left to the loss and to predict_proba.
"""
import torch
from torch import nn


class MDAlexNet(nn.Module):
    def __init__(self, in_channels, n_classes=6, dropout=0.4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 48, 3, stride=2), nn.ReLU(), nn.MaxPool2d(3, stride=1),
            nn.Conv2d(48, 128, 3, stride=2), nn.ReLU(), nn.MaxPool2d(2, stride=1),
            nn.Conv2d(128, 192, 2, stride=1), nn.ReLU(),
            nn.Conv2d(192, 192, 2, stride=1), nn.ReLU(),
            nn.Conv2d(192, 128, 2, stride=1), nn.ReLU(), nn.MaxPool2d(2, stride=1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 2048), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(2048, 2048), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(2048, n_classes),
        )
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)          # Keras glorot_uniform
                nn.init.zeros_(m.bias)                     # Keras zeros

    def forward(self, x):
        """x has shape (batch, channels, 32, 32). Returns logits of shape (batch, n_classes)."""
        return self.classifier(self.features(x))


def n_parameters(model):
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    for c in (153, 150, 29):
        m = MDAlexNet(c)
        assert m(torch.zeros(2, c, 32, 32)).shape == (2, 6)
        print(f"{c} input channels: {n_parameters(m):,} parameters")
