import torch
import matplotlib.pyplot as plt

def show_tensor(x: torch.Tensor):
    mean=torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std=torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    
    x = x * std + mean
    
    x = x.clamp(0, 1)
    x = x.permute(1, 2, 0)
    
    return x