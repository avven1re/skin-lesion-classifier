import numpy as np
import onnxruntime as ort
import skinlesion.config as config
from pathlib import Path
from PIL import Image
from typing import Literal, Annotated
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from skinlesion.inference import load_model, predict


from fastapi import FastAPI, UploadFile, HTTPException
import uvicorn

Probability = Annotated[float, Field(ge=0.0, le=1.0)]

class PredictionResponse(BaseModel):
    predicted_class: config.ClassName
    confidence: Probability
    probabilities: dict[config.ClassName, Probability]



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