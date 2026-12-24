from pathlib import Path
from typing import Literal, get_args

ClassName = Literal['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
CLASS_NAMES = get_args(ClassName)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGES_PATH = PROJECT_ROOT / "data" / "dermamnist_corrected_224.npz"
META_PATH = PROJECT_ROOT / "data" / "DermaMNIST-C.csv"

MODEL_DIR = PROJECT_ROOT / "models"

TRAIN_CONFIG = {
    "model": "MobileNetV2",
    "input_size": 224,
    "batch_size": 64,
    "learning_rate": 1e-4,
    "optimizer": "AdamW",
    "n_epochs": 8,
    "seed": 42,
    "class_weighting": "sqrt_balanced",
    "class_names": CLASS_NAMES,
}

