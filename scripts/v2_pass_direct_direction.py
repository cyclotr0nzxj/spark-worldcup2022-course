"""Is the single incoming-direction column worth retaining?

No new fit, split or feature. Compare the same 10-column and 11-column MLlib
models on identical passes. The failure head is unchanged, so the log score
differences for known receivers also hold for their joint probabilities.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from scripts.v2_pass_fit import SEEDS
from v2_engine import pass_direct as d
from v2_engine.pass_direct_score import fit_scale, ranks
from v2_engine.pass_evaluate import interval, log_loss


def losses(p, y):
    rank = ranks(p, y)
    truth = np.eye(10)[y]
    return pd.DataFrame(
        {
            "top1": (rank == 1).astype(int),
            "top2": (rank <= 2).astype(int),
            "log_loss": log_loss(p, y),
            "brier": ((p - truth) ** 2).sum(axis=1),
            "p_actual": p[np.arange(len(y)), y],
        }
    )


def main():
    base = d.out()
    frames = d.panel().query("fold != 'train'").reset_index(drop=True)
    with np.load(base / "private/inference.npz", allow_pickle=False) as data:
        assert np.array_equal(frames.sample_id.to_numpy(), data["ids"])
        x = data["receiver"]
    summary, matches = [], []
    for method, keys in [("lr", [0]), ("mlp", SEEDS), *(("mlp", [seed]) for seed in SEEDS)]:
        predictions = []
        for name in ["add10", "all11"]:
            specs = [
                json.loads((base / "models" / f"receiver_{name}_{method}_{s}.json").read_text())
                for s in keys
            ]
            columns = list(d.RECEIVER)
            if name == "add10":
                columns.remove("incoming_alignment")
            assert all(m["columns"] == columns for m in specs)
            p, _ = fit_scale(specs, frames, x, "receiver")
            predictions.append(p)
        for split in ["valid", "test"]:
            include = ((frames.fold == split) & frames.use_receiver).to_numpy()
            rows = frames.loc[include].reset_index(drop=True)
            ids = rows.receiver_ix.to_numpy(int)
            first, second = [losses(p[include], ids) for p in predictions]
            seed = "mean" if len(keys) > 1 else str(keys[0])
            for metric in first:
                # Always positive for improvement. Lower is better for proper scoring rules.
                sign = -1 if metric in ("log_loss", "brier") else 1
                benefit = sign * (second[metric] - first[metric])
                summary.append(
                    dict(
                        fold=split,
                        model=method,
                        seed=seed,
                        metric=metric,
                        n=len(rows),
                        without=first[metric].mean(),
                        with_direction=second[metric].mean(),
                        **interval(rows, benefit.to_numpy()),
                    )
                )
                if seed == "mean":
                    for game, index in rows.groupby("game_id").groups.items():
                        matches.append(
                            dict(
                                fold=split,
                                game_id=game,
                                n=len(index),
                                metric=metric,
                                without=first.loc[index, metric].mean(),
                                with_direction=second.loc[index, metric].mean(),
                                improvement=benefit.loc[index].mean(),
                            )
                        )
    table = pd.DataFrame(summary)
    d.csv(table, "direction_review")
    d.csv(pd.DataFrame(matches), "direction_by_match")
    print(table[table.seed.eq("mean") | table.metric.eq("log_loss")].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
