from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

import skinlesion.config as config

def preprocess(
    image: Image.Image,
    input_size: int = config.TRAIN_CONFIG['input_size'],
    mean=config.IMAGENET_MEAN,
    std=config.IMAGENET_STD,
) -> np.ndarray:
    
    image = image.convert('RGB')
    image = image.resize((input_size, input_size), 
                        resample=Image.Resampling.BILINEAR)
    
    img = np.array(image).astype(np.float32) # (224, 224, 3)
    
    img = img / 255.0
    
    img = (img - mean) / std
    img = img.transpose(2, 0, 1) # (3, 224, 224)
    img = np.expand_dims(img, 0) # (1, 3, 224, 224)
    
    return img.astype(np.float32)

def load_model(model_path: Path) -> ort.InferenceSession:
    session = ort.InferenceSession(
        model_path,
        providers=['CPUExecutionProvider'],
    )
    return session

def softmax(logits: np.ndarray) -> np.ndarray:
    numerator = np.exp(logits  - logits.max(axis = -1, keepdims=True))
    denominator = np.sum(numerator, axis = -1, keepdims=True)
    
    probs = numerator / denominator
    return probs

def predict(
            image: Image.Image, 
            session: ort.InferenceSession,
            ) -> dict:
    img = preprocess(image)
    logits = session.run(['output'], {'input': img})[0]
    probs = softmax(logits)[0]
    output = {}
    output['predicted_class'] = config.CLASS_NAMES[probs.argmax()]
    output['confidence'] = float(probs.max())
    zipped = zip(config.CLASS_NAMES, probs.tolist(), strict=True)
    output['probabilities'] = dict(zipped)
    
    return output