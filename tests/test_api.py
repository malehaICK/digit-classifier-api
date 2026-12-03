import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from sklearn.datasets import load_digits

from app import app

client = TestClient(app)


def digit_png(index: int) -> bytes:
    img = Image.fromarray((load_digits().images[index] / 16.0 * 255).astype("uint8"))
    buf = io.BytesIO()
    img.resize((64, 64), Image.NEAREST).save(buf, format="PNG")
    return buf.getvalue()


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_returns_valid_response():
    r = client.post("/predict", files={"file": ("d.png", digit_png(0), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["prediction"] <= 9
    assert abs(sum(body["probabilities"].values()) - 1) < 0.01


def test_most_samples_classified_correctly():
    digits = load_digits()
    idx = range(0, 60)
    correct = 0
    for i in idx:
        r = client.post("/predict", files={"file": ("d.png", digit_png(i), "image/png")})
        correct += r.json()["prediction"] == digits.target[i]
    assert correct / len(idx) > 0.85


def test_rejects_non_image():
    r = client.post("/predict", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert r.status_code == 400
