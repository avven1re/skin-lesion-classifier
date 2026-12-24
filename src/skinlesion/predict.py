import numpy as np
import onnxruntime as ort
import skinlesion.config as config
from pathlib import Path
from PIL import Image
from typing import Literal, Annotated
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager


from fastapi import FastAPI, UploadFile, HTTPException
import uvicorn

Probability = Annotated[float, Field(ge=0.0, le=1.0)]

class PredictionResponse(BaseModel):
    predicted_class: config.ClassName
    confidence: Probability
    probabilities: dict[config.ClassName, Probability]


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
    output['confidence'] = probs.max()
    zipped = zip(config.CLASS_NAMES, probs, strict=True)
    output['probabilities'] = dict(zipped)
    
    return output

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.session = load_model(config.MODEL_DIR / "skinlesion_final_model.onnx")
    
    try:
        yield
    finally:
        del app.state.session
    
app = FastAPI(title='Skin Lesion CLassifier', lifespan=lifespan)

@app.post('/predict')
def predict_single(uploaded_image: UploadFile) -> PredictionResponse:
    session = app.state.session
    try:
        with Image.open(uploaded_image.file) as img:
            img.load()
            outputs = predict(img, session)
    except (OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(
            status_code= 400,
            detail= 'Invalid or Unusable image'
        ) from exc
    
    return PredictionResponse(**outputs)

@app.get('/health')
async def health():
    return {'status': 'healthy'}

if __name__ == "__main__":
    uvicorn.run(app, host = "0.0.0.0", port = 9696)