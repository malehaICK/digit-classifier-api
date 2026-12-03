"""FastAPI service that serves the trained digit classifier."""
import io

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from model import DigitCNN

app = FastAPI(title="Digit Classifier API", version="1.0.0")

model = DigitCNN()
model.load_state_dict(torch.load("model.pt", map_location="cpu"))
model.eval()


def preprocess(image_bytes: bytes) -> torch.Tensor:
    """Convert an uploaded image to the 1x1x8x8 tensor the model expects.

    Expects a light digit on a dark background (like the training data).
    """
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("L").resize((8, 8), Image.LANCZOS)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="File is not a valid image.")
    arr = np.asarray(img, dtype="float32") / 255.0
    return torch.from_numpy(arr)[None, None, :, :]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    x = preprocess(await file.read())
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    top = int(probs.argmax())
    return {
        "prediction": top,
        "confidence": round(float(probs[top]), 4),
        "probabilities": {str(i): round(float(p), 4) for i, p in enumerate(probs)},
    }
