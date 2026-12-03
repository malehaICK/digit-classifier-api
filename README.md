# Digit Classifier API

A small end-to-end computer vision project: a **PyTorch** convolutional neural network that classifies handwritten digit images, served through a **FastAPI** REST endpoint and packaged with **Docker**.

## Results

Trained on scikit-learn's bundled 8x8 handwritten digits dataset (1,797 images, 80/20 stratified split, seed 42).

| Metric | Value |
|---|---|
| Test accuracy | 97.78% (360 held-out images) |
| Epochs | 30 (Adam, lr 1e-3, batch size 64) |

Per-class precision and recall, plus the confusion matrix, are in `metrics.json`. The weakest class is digit 8 (recall 0.886). This is a small, easy dataset, so the point of the project is the pipeline from training to a served model, not the accuracy.

## Model

`model.py`: two 3x3 conv layers (16 and 32 filters) with ReLU, 2x2 max pooling, dropout, then a 64-unit dense layer and a 10-way output.

## Run locally

```bash
pip install -r requirements.txt
python train.py                # trains and writes model.pt and metrics.json
uvicorn app:app --reload       # serves on http://127.0.0.1:8000
pytest                         # runs the API tests
```

## Run with Docker

```bash
docker build -t digit-classifier-api .
docker run -p 8000:8000 digit-classifier-api
```

## API

`GET /health` returns `{"status": "ok"}`.

`POST /predict` takes an image file (multipart field `file`) and returns the predicted digit, its confidence and all class probabilities. The model expects a light digit on a dark background, like the training data. Images are converted to grayscale and resized to 8x8.

```bash
curl -F "file=@digit.png" http://127.0.0.1:8000/predict
```

```json
{"prediction": 3, "confidence": 0.9987, "probabilities": {"0": 0.0, "1": 0.0, "...": 0.0}}
```

Interactive docs are at `/docs`.

## Limitations

- The 8x8 digits dataset is small; real handwriting photos (MNIST-style 28x28) would need a larger model and retraining.
- Not deployed to a cloud service yet. A next step is pushing the Docker image to a cloud container service and adding CI.

## Stack

Python, PyTorch, scikit-learn, FastAPI, Uvicorn, Pillow, Docker, pytest.
