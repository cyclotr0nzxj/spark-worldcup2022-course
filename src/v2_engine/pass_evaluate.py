"""Validation calibration, scoring and paired match-level intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.v2_pass_fit import softmax


def log_loss(prob, y):
    return -np.log(prob[np.arange(len(y)), y].clip(min=1e-15))


def temperature(logits, y):
    """Convex one-parameter scaling of all alternatives, preserving their order."""
    correct = logits[np.arange(len(y)), y]

    def derivative(scale):
        return np.mean((softmax(logits * scale) * logits).sum(axis=1) - correct)

    lo, hi = 0.0, 1.0
    if derivative(0.0) >= 0:
        return 0.0
    while derivative(hi) < 0 and hi < 128:
        hi *= 2
    for _ in range(40):
        mid = (lo + hi) * 0.5
        if derivative(mid) > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) * 0.5


def reliability(p, hits, n_bins=10):
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = []
    for k in np.unique(bins):
        selected = bins == k
        rows.append(
            {
                "bin": int(k),
                "n": int(selected.sum()),
                "predicted": float(p[selected].mean()),
                "actual": float(hits[selected].mean()),
            }
        )
    return sum(b["n"] * abs(b["predicted"] - b["actual"]) for b in rows) / len(p), rows


def average_precision(p, y):
    # Stepwise average precision, aggregating all tied scores at once.
    order = np.argsort(-p, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(p[order]) != 0), len(p) - 1]
    tp = np.cumsum(y[order])[ends]
    if not tp[-1]:
        return np.nan
    return float(np.sum(np.diff(np.r_[0, tp]) * tp / (ends + 1)) / tp[-1])


def interval(frame, values):
    """Paired cluster resampling, with the entire match as the resampling unit."""
    totals = (
        pd.DataFrame({"game": frame.game_id.to_numpy(), "value": values})
        .groupby("game")
        .value.agg(["sum", "size"])
    )
    rng = np.random.default_rng(20221214)
    ids = rng.integers(0, len(totals), size=(6000, len(totals)))
    sampled = totals["sum"].to_numpy()[ids].sum(axis=1) / totals["size"].to_numpy()[ids].sum(axis=1)
    return {
        "mean": values.mean(),
        "lo": np.quantile(sampled, 0.025),
        "hi": np.quantile(sampled, 0.975),
        "games": len(totals),
        "positive": int((totals["sum"] > 0).sum()),
    }
