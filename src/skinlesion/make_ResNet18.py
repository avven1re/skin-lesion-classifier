import torchvision.models as models
import torch.nn as nn


class SkinLesionResNet18(nn.Module):
    
    def __init__(self, num_classes = 7):
        super().__init__()
        
        # Load pre-trained ResNet18
        self.base_model = models.resnet18(weights = 'IMAGENET1K_V1')
        in_f = self.base_model.fc.in_features 
        # Freeze base model parameters
        # for param in self.base_model.parameters():
        #     param.requires_grad = False 
        
        self.base_model.fc = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_f, num_classes)
            )

        
    
    def forward(self, x):
        x = self.base_model(x)
        
        return x