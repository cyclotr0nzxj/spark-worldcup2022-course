"""Explain the observed #10 vs #20 gap by swapping four groups within one decision.

Only the existing models and the exported decision inputs are used. A complete
exchange reverses the margin. Averaging half of each change over all 24 orders
gives an additive, reference-symmetric decomposition of the original margin.
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from scripts.v2_pass_direct_design import GROUPS, RECEIVER
from scripts.v2_pass_fit import softmax
from v2_engine.pass_direct import csv, out, save
from v2_engine.pass_direct_score import array_logits

TITLES = ["空间位置", "防守压力", "球员移动", "来球方向"]


def explain(candidates, context, spec, first=10, second=20):
    a = candidates.shirt.tolist().index(first)
    b = candidates.shirt.tolist().index(second)
    x = candidates[list(RECEIVER)].to_numpy(dtype=np.float32)
    risk = spec["failure"]
    choice = spec["receiver"]
    q = softmax(array_logits(context, risk["models"], "failure") * risk["scale"])[0, 1]
    groups = list(GROUPS.values())
    inputs = []
    for mask in range(16):
        pair = x.copy()
        for group, columns in enumerate(groups):
            if mask & (1 << group):
                indices = [RECEIVER.index(k) for k in columns]
                pair[a, indices], pair[b, indices] = x[b, indices], x[a, indices]
        inputs.append(pair)
    logits = array_logits(np.stack(inputs), choice["models"], "receiver")
    joint = (1 - q) * softmax(logits * choice["scale"])
    margin = 100 * (joint[:, a] - joint[:, b])
    assert np.allclose(margin, -margin[::-1], atol=1e-10, rtol=0)
    increments = []
    for order in itertools.permutations(range(4)):
        mask = 0
        delta = np.zeros(4)
        for g in order:
            new_mask = mask | (1 << g)
            delta[g] = (margin[mask] - margin[new_mask]) / 2
            mask = new_mask
        increments.append(delta)
    assert np.allclose(np.sum(increments, axis=1), margin[0], rtol=0, atol=1e-10)
    impact = np.asarray(increments)
    effects = pd.DataFrame(
        {
            "group": TITLES,
            "to_first_pp": impact.mean(axis=0),
            "low": impact.min(axis=0),
            "high": impact.max(axis=0),
            "positive_orders": (impact > 0).sum(axis=0),
            "only_group_swapped_margin_pp": margin[[1, 2, 4, 8]],
        }
    )
    swap = pd.DataFrame({"mask": range(16), "p10": joint[:, a], "p20": joint[:, b], "margin_pp": margin})
    return effects, swap, q


def main():
    folder = out()
    table = folder / "derived"
    spec = json.loads((folder / "models/inference.json").read_text())
    final = json.loads((folder / "checks/final_five.json").read_text())[3]
    candidates = pd.read_csv(table / "example_option_inputs.csv")
    context = pd.read_csv(table / "example_global_inputs.csv").value.to_numpy(dtype=np.float32)[None]
    effects, swap, risk = explain(candidates, context, spec)
    expected = final["parts"]
    assert final["frame"] == 68036 and final["shirts"][:2] == [10, 20] and final["receiver"] == 20
    assert np.allclose(
        [swap.p10[0], swap.p20[0], risk], [*expected[:2], expected[-1]], atol=1e-7, rtol=0
    )
    csv(effects, "example_groups")
    csv(swap, "example_swaps")
    save(
        folder / "checks/example.json",
        {
            "sample_id": final["sample_id"],
            "frame": final["frame"],
            "passer": final["passer"],
            "actual_receiver": final["receiver"],
            "percent_point_gap": float(swap.margin_pp[0]),
            "groups": json.loads(effects.to_json(orient="records", force_ascii=False)),
            "orders": 24,
            "evaluations": 16,
            "reference": "p(10) - p(20); half gap reduction per group swap, averaged over all orders",
        },
    )
    print(effects.round(4).to_string(index=False))
    print(swap.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
