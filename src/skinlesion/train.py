from skinlesion.engine import fit
import numpy as np
import pandas as pd
from skinlesion.utils import make_full_train
from skinlesion.dataset import ArrayDataset
from skinlesion.transforms import build_transforms
import skinlesion.config as config
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader
import torch.optim as optim
from skinlesion.make_MobileNetV2 import SkinLesionMobileNet
import torch
import torch.nn as nn
import json

cfg = config.TRAIN_CONFIG

def main():
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    
    meta = pd.read_csv(config.META_PATH)

    with np.load(config.IMAGES_PATH) as images:
        X_full_dev, y_full_dev, _ = make_full_train(images, meta)



    train_transforms = build_transforms(cfg['input_size'], is_train=True)

    dtrain = ArrayDataset(X_full_dev, y_full_dev, transform=train_transforms)

    train_loader = DataLoader(dtrain, batch_size=cfg['batch_size'], shuffle=True)


    torch.manual_seed(cfg['seed'])
    model = SkinLesionMobileNet().to(device)
    y_train = dtrain.labels.ravel()
    weights = compute_class_weight("balanced", classes=np.arange(len(config.CLASS_NAMES)), y=y_train)
    weights = torch.tensor(weights, dtype=torch.float32).sqrt().to(device)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.AdamW(model.parameters(), lr = cfg['learning_rate'])

    model_dir = config.MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)

    res = fit(model, optimizer, train_loader, criterion, device, run_dir=model_dir, n_epochs=cfg['n_epochs'])
    
    
    res["config"] = cfg
    
    with open(model_dir/'train_logs.json', 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=4)
        print(f'Training logs saved at {str(model_dir)}/train_logs.json')
    return res

if __name__ == "__main__":
    main()