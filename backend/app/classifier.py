"""Lesion class estimate over the 7 HAM10000 classes.

By default this is a transparent feature-based estimator: a softmax over
hand-set linear scores of the ABCD features. It is NOT a trained CNN and its
numbers are illustrative. If SKINSIGHT_CHECKPOINT points at weights for
training/model.py's SkinSightCNN and torch is installed, the real network is
used instead.
"""
from __future__ import annotations

import math
import os

import numpy as np

from .vision import VisionResult

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
LABELS = {
    "akiec": "Actinic keratosis",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Nevus (mole)",
    "vasc": "Vascular lesion",
}
MALIGNANT = {"mel", "bcc", "akiec"}

_cnn = None


def _load_cnn():
    global _cnn
    path = os.getenv("SKINSIGHT_CHECKPOINT")
    if _cnn is not None or not path or not os.path.exists(path):
        return _cnn
    try:
        import torch  # noqa: F401
        from training.model import SkinSightCNN

        model = SkinSightCNN(num_classes=len(CLASSES), pretrained=False)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model.eval()
        _cnn = model
    except Exception:  # torch missing or bad checkpoint: stay on the feature estimator
        _cnn = None
    return _cnn


def method() -> str:
    return "cnn" if _load_cnn() is not None else "features"


def _cnn_probs(img_bgr: np.ndarray) -> dict[str, float]:
    import torch
    from PIL import Image
    from training.dataset import get_transforms

    _, tf = get_transforms()
    x = tf(Image.fromarray(img_bgr[:, :, ::-1].copy())).unsqueeze(0)
    with torch.no_grad():
        p = torch.softmax(_cnn(x), dim=1)[0].tolist()
    return dict(zip(CLASSES, p))


def _feature_probs(v: VisionResult, diameter_mm: float) -> dict[str, float]:
    a, b = v.asymmetry, max(0.0, v.border_index - 1.0)
    n = v.colour_count
    multi = max(0, n - 2)
    big = max(0.0, diameter_mm - 6.0)
    red = max(0.0, v.redness) / 10.0
    has = lambda name: 1.0 if name in v.colours else 0.0  # noqa: E731
    scores = {
        "mel": -1.4 + 3.0 * a + 1.6 * b + 0.55 * multi + 0.18 * big + 0.9 * has("blue-grey") + 0.5 * has("black"),
        "nv": 1.5 - 3.0 * a - 1.4 * b - 0.45 * multi - 0.1 * big,
        "bkl": -0.1 + 0.4 * has("light brown") + 0.3 * (n >= 2) - 0.3 * red,
        "bcc": -1.3 + 1.1 * red + 0.6 * has("white") + 0.4 * has("red"),
        "akiec": -1.7 + 0.8 * red + 0.6 * b,
        "vasc": -2.4 + 1.8 * red + 1.2 * has("red"),
        "df": -1.8 + 0.3 * (diameter_mm < 6) + 0.2 * has("light brown"),
    }
    m = max(scores.values())
    exp = {k: math.exp(s - m) for k, s in scores.items()}
    total = sum(exp.values())
    return {k: exp[k] / total for k in CLASSES}


def classify(img_bgr: np.ndarray, v: VisionResult, diameter_mm: float) -> dict:
    probs = _cnn_probs(img_bgr) if _load_cnn() is not None else _feature_probs(v, diameter_mm)
    probs = {k: round(float(p), 4) for k, p in probs.items()}
    ranked = sorted(probs.items(), key=lambda kv: -kv[1])
    return {
        "method": method(),
        "probabilities": probs,
        "top": [{"code": k, "label": LABELS[k], "p": p} for k, p in ranked],
        "malignant_share": round(sum(probs[k] for k in MALIGNANT), 4),
    }
