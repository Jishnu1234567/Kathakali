"""Trains the mudra MLP on samples collected via collect_data.py.

Usage:
    python scripts/train_model.py
    python scripts/train_model.py --epochs 80 --lr 0.001

Reads:  app/data/training_samples.csv
Writes: app/models/mudra_mlp.pt, app/models/labels.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from app.config import DATA_DIR, MODELS_DIR
from app.ml.model import MudraMLP

DATASET_PATH = DATA_DIR / "training_samples.csv"


def load_dataset():
    if not DATASET_PATH.exists():
        raise SystemExit(
            f"No training data found at {DATASET_PATH}.\n"
            "Run scripts/collect_data.py --label <mudra_id> first for each mudra you want to train."
        )
    rows = np.genfromtxt(DATASET_PATH, delimiter=",", dtype=str, skip_header=1)
    if rows.ndim == 1:
        rows = rows.reshape(1, -1)
    labels_raw = rows[:, 0]
    features = rows[:, 1:].astype(np.float32)

    unique_labels = sorted(set(labels_raw.tolist()))
    label_to_idx = {label: i for i, label in enumerate(unique_labels)}
    targets = np.array([label_to_idx[label] for label in labels_raw], dtype=np.int64)

    return features, targets, unique_labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-split", type=float, default=0.15)
    args = parser.parse_args()

    features, targets, labels = load_dataset()
    print(f"Loaded {len(features)} samples across {len(labels)} classes: {labels}")

    if len(features) < 20:
        print("WARNING: very few samples. Recognition quality will be poor. "
              "Aim for 100+ samples per mudra.")

    dataset = TensorDataset(torch.tensor(features), torch.tensor(targets))
    val_size = max(1, int(len(dataset) * args.val_split)) if len(dataset) > 10 else 0
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size]) if val_size else (dataset, None)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size) if val_ds else None

    model = MudraMLP(num_classes=len(labels))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        train_loss = total_loss / len(train_ds)

        msg = f"epoch {epoch:3d}/{args.epochs}  train_loss={train_loss:.4f}"
        if val_loader:
            model.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    preds = model(xb).argmax(dim=1)
                    correct += (preds == yb).sum().item()
                    total += yb.size(0)
            msg += f"  val_acc={correct / total:.3f}"
        if epoch % 10 == 0 or epoch == args.epochs:
            print(msg)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODELS_DIR / "mudra_mlp.pt")
    (MODELS_DIR / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    print(f"Saved model to {MODELS_DIR / 'mudra_mlp.pt'} and labels to {MODELS_DIR / 'labels.json'}")


if __name__ == "__main__":
    main()
