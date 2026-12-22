import torch
from torch.utils.data import Dataset
import numpy as np

class SkinDataset(Dataset):
    
    def __init__(self, npz_path: str, split:str, transform = None,) -> None:
        assert split in ('train', 'val', 'test'), 'split should be train, val or test'
        
        self.data_dir = npz_path
        self.transform = transform
        
        with np.load(self.data_dir) as npz:
            self.images = npz[f"{split}_images"]
            self.labels = npz[f"{split}_labels"]
        
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, index) -> tuple[torch.Tensor, int]:
        if self.transform is None:
            image = self.images[index]
        else:
            image = self.transform(self.images[index])
            
        label = int(self.labels[index][0])
        return image, label
    
class ArrayDataset(Dataset):
    def __init__(self, images, labels, transform) -> None:
        
        self.images = images
        self.labels = labels
        self.transform = transform
    def __len__(self):
        return len(self.images)
        
    def __getitem__(self, index) -> tuple[torch.Tensor, int]:
        if self.transform is None:
            image = self.images[index]
        else:
            image = self.transform(self.images[index])
            
        label = int(self.labels[index])
        return image, label