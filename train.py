"""Train a PyTorch CNN on scikit-learn's bundled 8x8 handwritten digits and save the model + metrics."""
import json

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from model import DigitCNN

SEED = 42
EPOCHS = 30
torch.manual_seed(SEED)
np.random.seed(SEED)


def main() -> None:
    digits = load_digits()
    X = (digits.images / 16.0).astype("float32")[:, None, :, :]  # pixels 0-16 -> 0-1, shape N x 1 x 8 x 8
    y = digits.target.astype("int64")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    X_train, X_test = torch.from_numpy(X_train), torch.from_numpy(X_test)
    y_train, y_test = torch.from_numpy(y_train), torch.from_numpy(y_test)

    model = DigitCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(X_train))
        total = 0.0
        for i in range(0, len(perm), 64):
            idx = perm[i : i + 64]
            optimizer.zero_grad()
            loss = loss_fn(model(X_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch:2d}  train loss {total / len(X_train):.4f}")

    model.eval()
    with torch.no_grad():
        preds = model(X_test).argmax(dim=1).numpy()
    y_true = y_test.numpy()
    acc = accuracy_score(y_true, preds)
    print(f"\nTest accuracy: {acc:.4f}")
    print(classification_report(y_true, preds, digits=3))

    torch.save(model.state_dict(), "model.pt")
    with open("metrics.json", "w") as f:
        json.dump(
            {
                "test_accuracy": round(float(acc), 4),
                "train_size": len(X_train),
                "test_size": len(X_test),
                "epochs": EPOCHS,
                "confusion_matrix": confusion_matrix(y_true, preds).tolist(),
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
