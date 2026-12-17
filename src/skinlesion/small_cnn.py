from typing import Any

import torch.nn as nn
import torch.nn.functional as F

# [Conv → BatchNorm → ReLU → MaxPool] × 3
# → AdaptiveAvgPool2d(1) → Flatten → Linear(channels → 7)

class Net(nn.Module):
    
    def __init__(self, num_classes = 7) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
                            nn.Conv2d(3, 32, kernel_size = 3, bias = False, padding = 1), # (C, H, W): (3, H, W) -> (32, H, W)
                            nn.BatchNorm2d(32),
                            nn.ReLU(),
                            nn.MaxPool2d(2), # (32, H, W) -> (32, H/2, W/2)
                            )
        self.block2 = nn.Sequential(
                            nn.Conv2d(32, 64, kernel_size = 3, bias = False, padding = 1), # (32, H/2, W/2) -> (64, H/2, W/2)
                            nn.BatchNorm2d(64),
                            nn.ReLU(),
                            nn.MaxPool2d(2), # (64, H/2, W/2) -> (64, H/4, W/4)
                            )
        self.block3 = nn.Sequential(
                            nn.Conv2d(64, 128, kernel_size = 3, bias = False, padding = 1), # (64, H/4, W/4) -> (128, H/4, W/4)
                            nn.BatchNorm2d(128),
                            nn.ReLU(),
                            nn.MaxPool2d(2), # (128, H/4, W/4) -> (128, H/8, W/8)
                            )
        
        self.avgpool = nn.AdaptiveAvgPool2d(1) # (128, 1, 1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(128, num_classes)
    
    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        
        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.fc(x)
        
        return x