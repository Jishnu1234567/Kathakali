"""Trainable deep learning classifier: a small MLP over normalized
MediaPipe hand-landmark features (63-d: 21 landmarks x xyz).

This is intentionally a compact network (landmarks are already a strong,
low-dimensional feature representation - this is the same approach widely
used for sign-language / hand-gesture recognition). It is trained on
samples collected with `scripts/collect_data.py` via
`scripts/train_model.py`, and lets the platform genuinely satisfy the
"trained deep learning model" requirement for mudras beyond the 8 covered
by the geometric rule engine, given a bit of recorded data.
"""

import json
from pathlib import Path

import torch
import torch.nn as nn

INPUT_DIM = 63  # 21 landmarks * 3 (x, y, z)


class MudraMLP(nn.Module):
    def __init__(self, num_classes: int, hidden_dims: tuple[int, ...] = (128, 64)):
        super().__init__()
        layers = []
        in_dim = INPUT_DIM
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(0.3)]
            in_dim = h
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TrainedMudraClassifier:
    """Loads a checkpoint (weights + label list) and exposes a simple
    predict(feature_vector) -> (label, confidence) API."""

    def __init__(self, checkpoint_path: Path, labels_path: Path):
        self.available = checkpoint_path.exists() and labels_path.exists()
        if not self.available:
            self.model = None
            self.labels = []
            return

        self.labels = json.loads(labels_path.read_text(encoding="utf-8"))
        self.model = MudraMLP(num_classes=len(self.labels))
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        self.model.load_state_dict(state_dict)
        self.model.eval()

    @torch.no_grad()
    def predict(self, feature_vector) -> tuple[str, float]:
        if not self.available:
            return None, 0.0
        x = torch.tensor(feature_vector, dtype=torch.float32).unsqueeze(0)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0)
        best_idx = int(torch.argmax(probs).item())
        return self.labels[best_idx], float(probs[best_idx].item())
