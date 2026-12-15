"""Report the precision of a pass-failure alert, along with its recall.

Select the alert threshold on the validation games only. Probabilities, ranks,
the definition of failure and the split do not change.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from scripts.v2_pass_fit import SEEDS
from v2_engine import pass_direct as d
from v2_engine.pass_direct_score import fit_scale


def evaluate(y, p, threshold):
    flagged = p >= threshold
    tp = int((flagged & y).sum())
    fp = int((flagged & ~y).sum())
    fn = int((~flagged & y).sum())
    tn = int((~flagged & ~y).sum())
    return dict(
        threshold=threshold,
        n=len(y),
        actual=tp + fn,
        flagged=tp + fp,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
        accuracy=(tp + tn) / len(y),
    )


def select(y, p):
    """Pick one of the 99 integer percentages. Break exact F1 ties by precision."""
    grid = [evaluate(y, p, k / 100) for k in range(1, 100)]
    best = max(grid, key=lambda r: (r["f1"], r["precision"], r["threshold"]))
    return best, grid


def main():
    base = d.out()
    frame = d.panel().query("fold != 'train'").reset_index(drop=True)
    with np.load(base / "private/inference.npz", allow_pickle=False) as data:
        assert np.array_equal(frame.sample_id.to_numpy(), data["ids"])
        x = data["failure"]
    y = frame.fail.to_numpy(bool)
    known = frame.known.to_numpy(bool)
    valid = known & frame.fold.eq("valid").to_numpy()
    test = known & frame.fold.eq("test").to_numpy()
    assert valid.sum() == 6335 and test.sum() == 7304 and y[test].sum() == 992
    assert set(frame.loc[test, "game_id"]).isdisjoint(frame.loc[valid, "game_id"])
    detail = frame.loc[valid | test, ["sample_id", "fold", "game_id", "direct"]].copy()
    detail.rename(columns={"direct": "actual"}, inplace=True)
    summary, search, games = [], [], []
    result = {}
    for method, seeds in (("lr", [0]), ("mlp", SEEDS)):
        models = [
            json.loads((base / "models" / f"failure_scene_{method}_{seed}.json").read_text())
            for seed in seeds
        ]
        assert all(m["columns"] == list(d.CONTEXT) for m in models)
        scores, scale = fit_scale(models, frame, x, "failure")
        probability = scores[:, 1]
        detail[method + "_probability"] = probability[valid | test]
        best, grid = select(y[valid], probability[valid])
        for r in grid:
            search.append(dict(model=method, fold="valid", **r))
        threshold = best["threshold"]
        result[method] = dict(scale=scale, validation=best)
        for name, value in (("validation_f1", threshold), ("half", 0.5)):
            for fold, mask in [("valid", valid), ("test", test)]:
                record = evaluate(y[mask], probability[mask], value)
                summary.append(dict(model=method, rule=name, fold=fold, **record))
                if fold == "test":
                    result[method][name] = record
        for game, sub in frame.loc[test].groupby("game_id"):
            idx = sub.index.to_numpy()
            games.append(
                dict(model=method, game_id=game, **evaluate(y[idx], probability[idx], threshold))
            )
    saved = pd.read_csv(base / "derived/predicted_options.csv")
    checked = saved[saved.fold.eq("test") & saved.actual.ne("unknown")]
    assert np.array_equal(checked.sample_id.to_numpy(), frame.loc[test, "sample_id"].to_numpy())
    assert np.allclose(checked.p_loss.to_numpy(), probability[test], atol=1e-9, rtol=0)
    for name, rows in (
        ("alert_validation", search),
        ("alert_metrics", summary),
        ("alert_by_match", games),
    ):
        d.csv(pd.DataFrame(rows), name)
    d.csv(detail, "alert_predictions")
    result["rule"] = (
        "Validation only, maximize F1 on 0.01 to 0.99 by 0.01. Prefer precision then larger cutoff in a tie. Predict failure for p >= cutoff."
    )
    d.save(base / "checks/alerts.json", result)
    print(pd.DataFrame(summary).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
