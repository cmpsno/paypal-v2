"""Offline ML model — standard library inference only.

This module scores rows from the Zenodo offline dataset. It NEVER
scores a live PayPal transaction: a live transaction has no v1-v28
features, and this model was trained on v1-v28 + amount.

How it works (Option C):
  - The model was trained offline with scikit-learn (see
    ~/workspace/paypal-ml-baseline/, train_january_only.py).
  - Its weights were exported to backend/ml/model.json: scaler means
    and scales, 29 coefficients, intercept, a Platt (sigmoid)
    calibration, and the decision threshold (0.39, the midpoint of
    the max-F1 region on calibrated out-of-fold probabilities).
  - Inference here is a dot product + two sigmoids in the standard
    library. No scikit-learn, numpy, or any new dependency at
    runtime — the training script verified this reproduces sklearn
    to within 8.9e-10.
  - Version ml-lr-2.0 is trained on January 2026 rows only. The
    pooled ml-lr-1.0 model (threshold 0.99) was retired because the
    432-row April batch in the file poisoned its scaler (see
    ~/workspace/paypal-ml-baseline/evaluation_step3.md).

Top signals: for a scored row, each feature's contribution is
coefficient * standardized value. The top 3 by absolute value are
returned as *statistical signals* (e.g. "v5") — never as behaviours.
v1-v28 are PCA components; nobody knows what behaviour one of them
represents, and this module never invents one. Contributions are in
base-logit units; the Platt calibration is a positive monotone
rescale, so it cannot change their ranking.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

_MODEL: dict | None = None
_SAMPLES: dict | None = None


def load_model() -> dict:
    """Load backend/ml/model.json (cached after first load)."""
    global _MODEL
    if _MODEL is None:
        _MODEL = json.loads((HERE / "model.json").read_text())
    return _MODEL


def load_samples() -> dict:
    """Load backend/ml/samples.json — real Zenodo rows (cached)."""
    global _SAMPLES
    if _SAMPLES is None:
        _SAMPLES = json.loads((HERE / "samples.json").read_text())
    return _SAMPLES


def feature_vector(amount: float, v: dict) -> list[float]:
    """Build the model's input: log1p(amount), then v1..v28.

    All 28 PCA features are required. A missing feature is an error,
    not a silent zero — a zero would be a made-up value.
    """
    missing = [f"v{i}" for i in range(1, 29) if f"v{i}" not in v]
    if missing:
        raise ValueError(f"missing PCA features: {', '.join(missing)}")
    return [math.log1p(amount)] + [float(v[f"v{i}"]) for i in range(1, 29)]


def _sigmoid(z: float) -> float:
    """Overflow-safe sigmoid.

    The January-only model gives April-batch rows logits in the
    millions (their v-values are ~10^6x the January scale), and
    math.exp(-z) overflows for very negative z. A plain
    1/(1+exp(-z)) crashed on exactly those rows.
    """
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def predict_proba(amount: float, v: dict) -> float:
    """Probability of fraud for one Zenodo-style row, 0.0–1.0.

    Base logit z from the exported weights, then the Platt
    calibration p = sigmoid(a*z + b) when the model carries one
    (ml-lr-2.0 does; ml-lr-1.0 did not — the calibration step is
    skipped when the key is absent, for backward compatibility).
    """
    model = load_model()
    x = feature_vector(amount, v)
    z = sum(
        c * ((xi - m) / s)
        for c, xi, m, s in zip(
            model["coefficients"], x, model["scaler_mean"], model["scaler_scale"]
        )
    )
    z += model["intercept"]
    cal = model.get("calibration")
    if cal is not None:
        z = cal["coef"] * z + cal["intercept"]
    return _sigmoid(z)


def top_signals(amount: float, v: dict, k: int = 3) -> list[dict]:
    """Top-k contributing features, by absolute contribution.

    Each entry is {"feature": "v5", "contribution": 2.31}. The
    contribution is coefficient * standardized value — a statistical
    signal, not a behaviour. Feature names only are shown in the UI;
    the numbers are here for transparency and tests.
    """
    model = load_model()
    x = feature_vector(amount, v)
    contribs = [
        {"feature": name, "contribution": round(float(c * ((xi - m) / s)), 3)}
        for name, c, xi, m, s in zip(
            model["features"], model["coefficients"], x,
            model["scaler_mean"], model["scaler_scale"],
        )
    ]
    contribs.sort(key=lambda d: -abs(d["contribution"]))
    return contribs[:k]


def score(amount: float, v: dict) -> dict:
    """Score one row: probability, FLAG/PASS at the tuned threshold,
    and the top contributing statistical signals."""
    model = load_model()
    prob = predict_proba(amount, v)
    return {
        "probability": round(prob, 4),
        "decision": "FLAG" if prob >= model["threshold"] else "PASS",
        "threshold": model["threshold"],
        "top_signals": top_signals(amount, v),
    }
