import torchvision.models as models
import torch.nn as nn
import torch

class SkinLesionMobileNet(nn.Module):
    
    def __init__(self, num_classes = 7):
        super().__init__()
        
        # Load pre-trained MobileNetV2
        self.base_model = models.mobilenet_v2(weights = 'IMAGENET1K_V1')
        
        # Freeze base model parameters
        # for param in self.base_model.parameters():
        #     param.requires_grad = False 
        self.global_avg_pooling = nn.AdaptiveAvgPool2d((1, 1))
        self.output_layer = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(1280, num_classes)
        )
        
    
    def forward(self, x):
        x = self.base_model.features(x)
        x = self.global_avg_pooling(x)
        x = torch.flatten(x, 1)
        x = self.output_layer(x)
        return x