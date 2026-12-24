import torch
import matplotlib.pyplot as plt
import pandas as pd
import skinlesion.config as config
import numpy as np
from pathlib import Path

def show_tensor(x: torch.Tensor):
    mean=torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std=torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    
    x = x * std + mean
    
    x = x.clamp(0, 1)
    x = x.permute(1, 2, 0)
    
    return x

def make_full_train(npz, metadata) -> tuple:
    X_train = npz['train_images']
    y_train_labels = npz['train_labels']
    X_val = npz['val_images']
    y_val_labels = npz['val_labels']
    
    X_full_train = np.concatenate([X_train, X_val])
    y_labels = np.concatenate([y_train_labels, y_val_labels]).ravel()
    
    meta_full = pd.concat(
            [
                metadata[metadata['split'] == 'train'], 
                metadata[metadata['split'] == 'val']
                ],
            ignore_index= True
            )
    dx_as_int = meta_full["dx"].map({c: i for i, c in enumerate(config.CLASS_NAMES)}).to_numpy()
    assert np.array_equal(dx_as_int, y_labels), "metadata and npz labels are not aligned"
    
    return (X_full_train, y_labels, meta_full)

def make_run_dir(model_name: str, img_size: int, weighted: str, root: str = 'runs')-> Path:
    weighting = weighted
    run_dir = Path(root) / f"{model_name}_{img_size}px_{weighting}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir