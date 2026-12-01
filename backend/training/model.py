import torch
import torch.nn as nn
import torchvision.models as models


class SkinSightCNN(nn.Module):
    def __init__(self, num_classes: int = 7, pretrained: bool = True):
        super(SkinSightCNN, self).__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)
