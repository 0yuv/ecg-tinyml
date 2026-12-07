"""Small 1D-CNN for AAMI 5-class ECG beat classification, plus int8 quantization.

The model is deliberately tiny (2,789 params) so int8 inference fits comfortably on
an ESP32. Two artifacts come out of training:

  model.float.pt   - the trained float model
  model.int8.npz   - int8 weights + per-tensor scales, plus the JSON metadata the
                     C inference needs to reproduce predictions

Quantization is post-training, symmetric, per-tensor: q = round(w / scale),
scale = max|w| / 127. The float and int8 predictions on a held-out set are
compared so the accuracy cost is measured, not assumed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

CLASSES = ["N", "S", "V", "F", "Q"]
WIDTH = 200
OUT = Path(__file__).resolve().parents[2] / "artifacts"


class BeatCNN(nn.Module):
    def __init__(self, n_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 8, 11, stride=2, padding=5), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(8, 16, 7, stride=2, padding=3), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(6),
        )
        self.head = nn.Linear(16 * 6, n_classes)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return self.head(self.features(x).flatten(1))


def class_weights(y: np.ndarray) -> torch.Tensor:
    """Inverse-frequency weights — N dominates by ~90%, so unweighted training
    would collapse to predicting N."""
    counts = np.bincount(y, minlength=len(CLASSES)).astype(np.float64)
    counts[counts == 0] = 1.0
    w = counts.sum() / (len(CLASSES) * counts)
    return torch.tensor(w, dtype=torch.float32)


def train(Xtr, ytr, Xte, yte, epochs=12, seed=0):
    torch.manual_seed(seed)
    m = BeatCNN()
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(ytr))

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.long)

    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(Xtr))
        for s in range(0, len(Xtr), 256):
            idx = perm[s:s + 256]
            opt.zero_grad()
            loss = loss_fn(m(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()

    m.eval()
    with torch.no_grad():
        pred = m(torch.tensor(Xte, dtype=torch.float32)).argmax(1).numpy()
    return m, pred


def quantize(m: BeatCNN) -> dict:
    """Symmetric per-tensor int8 quantization of conv/linear weights."""
    q = {}
    for name, p in m.state_dict().items():
        w = p.detach().numpy()
        if w.ndim < 2:  # biases kept in float (tiny)
            q[name + ".float"] = w.astype(np.float32)
            continue
        scale = float(np.abs(w).max() / 127.0) or 1e-8
        qi = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
        q[name] = qi
        q[name + ".scale"] = np.array(scale, np.float32)
    return q


def int8_forward_sim(m: BeatCNN, q: dict, X: np.ndarray) -> np.ndarray:
    """Simulate the C int8 path in NumPy: dequantize weights, run the same ops.

    This is the golden check: the C implementation must reproduce these logits.
    """
    x = X.reshape(-1, 1, WIDTH).astype(np.float32)
    sd = m.state_dict()
    # (weight key, bias key, kernel, stride, padding, pool_after)
    convs = [("features.0.weight", "features.0.bias", 11, 2, 5, True),
             ("features.3.weight", "features.3.bias", 7, 2, 3, True),
             ("features.6.weight", "features.6.bias", 5, 2, 2, False)]

    h = x
    for wkey, bkey, k, stride, pad, pool in convs:
        w = q[wkey].astype(np.float32) * float(q[wkey + ".scale"])
        b = sd.get(bkey)
        b = b.detach().numpy() if b is not None else np.zeros(w.shape[0], np.float32)
        h = torch.nn.functional.conv1d(
            torch.tensor(h), torch.tensor(w), torch.tensor(b),
            stride=stride, padding=pad).relu().numpy()
        if pool:
            h = torch.nn.functional.max_pool1d(torch.tensor(h), 2).numpy()
    h = torch.nn.functional.adaptive_avg_pool1d(torch.tensor(h), 6).numpy()

    w = q["head.weight"].astype(np.float32) * float(q["head.weight.scale"])
    b = sd["head.bias"].detach().numpy()
    logits = h.reshape(len(h), -1) @ w.T + b
    return logits
