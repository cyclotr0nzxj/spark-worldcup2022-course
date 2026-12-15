"""Shared MLlib design matrices and portable scoring for v2_pass_direct_fit."""

from __future__ import annotations

import itertools

import numpy as np

SEEDS = (17, 29, 43)


def head_logits(data, model):
    """Portable forward pass. MLlib stores each affine matrix column-major."""
    x = data[..., model["indices"]].astype("float64")
    x = np.clip((x - model["mean"]) / model["scale"], -8, 8)
    if model["method"] == "lr":
        return x @ np.array(model["weights"]).T + model["intercept"]
    offset = 0
    w = np.asarray(model["weights"])
    dims = model["layers"]
    for i, (inp, out) in enumerate(itertools.pairwise(dims)):
        matrix = w[offset : offset + inp * out].reshape(inp, out)
        offset += inp * out
        x = x @ matrix + w[offset : offset + out]
        offset += out
        if i < len(dims) - 2:
            x = 1 / (1 + np.exp(-x.clip(-500, 500)))
    assert offset == len(w)
    return x


def score(data, model):
    z = head_logits(data, model)
    if model["task"] == "receiver":
        return z[..., 0] if z.shape[-1] == 1 else z[..., 1] - z[..., 0]
    return z


def softmax(value):
    exp = np.exp(value - value.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def matrix(features, labels, names, task, columns):
    """Standardize one feature subset on training observations only.

    A receiver example has ten candidates and one positive label. Failure
    prediction uses one binary label for the entire pass.
    """
    x = features[..., columns].astype("float64")
    n = len(labels)
    if task == "receiver":
        assert x.shape == (n, 10, len(columns))
        assert np.all((labels >= 0) & (labels < 10))
        y = (np.arange(10)[None, :] == labels[:, None]).ravel().astype(float)
        x = x.reshape(-1, len(columns))
    elif task == "failure":
        assert x.shape == (n, len(columns))
        y = labels
    else:
        raise ValueError(f"Unknown training task {task!r}")
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    x = np.clip((x - mean) / scale, -8, 8)
    assert np.isfinite(x).all()
    meta = {
        "task": task,
        "indices": columns,
        "n": n,
        "rows": len(y),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "columns": [str(names[i]) for i in columns],
    }
    return x, y, meta
