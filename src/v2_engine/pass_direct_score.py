"""Evaluate the two MLlib families. Calibrate on validation games only."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from scripts.v2_pass_fit import SEEDS, head_logits, softmax
from v2_engine import pass_direct as d
from v2_engine.action_lab import checksum
from v2_engine.pass_evaluate import (
    average_precision,
    interval,
    log_loss,
    reliability,
    temperature,
)
from v2_engine.pass_replay import CLIPS


def array_logits(x, models, task):
    # Convert the binary MLP's two class scores to one log odds, exactly as in MLlib.
    z = []
    for model in models:
        h = head_logits(x, model)
        z.append(h[..., 0] if h.shape[-1] == 1 else h[..., 1] - h[..., 0])
    value = np.mean(z, axis=0)
    if task == "failure":
        return np.stack([np.zeros_like(value), value], axis=-1)
    return value


def ranks(p, y):
    order = np.argsort(-p, kind="stable")
    return np.argmax(order == y[:, None], axis=1) + 1


def stack_labels(y, p):
    return {
        "n": len(y),
        "positives": int(y.sum()),
        "observed": float(y.mean()),
        "predicted": float(p.mean()),
        "ap": average_precision(p, y),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": float(reliability(p, y)[0]),
    }


def receiver_metrics(p, y):
    order = ranks(p, y)
    return dict(
        n=len(p),
        first=int(np.sum(order == 1)),
        two=int(np.sum(order <= 2)),
        top1=float(np.mean(order == 1)),
        top2=float(np.mean(order <= 2)),
        logloss=float(log_loss(p, y).mean()),
    )


def fit_scale(models, frame, x, task):
    choose = frame.use_receiver if task == "receiver" else frame.known
    target = (frame.receiver_ix if task == "receiver" else frame.fail).to_numpy(int)
    valid = (choose & frame.fold.eq("valid")).to_numpy()
    z = array_logits(x, models, task)
    scale = temperature(z[valid], target[valid])
    assert np.isfinite(z).all() and scale > 0
    p = softmax(z * scale)
    assert np.abs(p.sum(1) - 1).max() < 1e-12
    return p, scale


def summarise(frame, p, task, variant, method, scale, table):
    for name in ("valid", "test"):
        use = frame.fold.eq(name)
        if task == "receiver":
            mask = (use & frame.use_receiver).to_numpy()
            target = frame.receiver_ix.to_numpy(int)[mask]
            result = receiver_metrics(p[mask], target)
        else:
            mask = (use & frame.known).to_numpy()
            target = frame.fail.to_numpy(int)[mask]
            result = stack_labels(target, p[mask, 1])
            result["logloss"] = float(log_loss(p[mask], target).mean())
        table.append(dict(task=task, fold=name, variant=variant, method=method, scale=scale, **result))


def effects(frame, pred):
    selection = frame.fold.eq("test") & frame.use_receiver
    group = frame.loc[selection]
    y = group.receiver_ix.to_numpy(int)
    results = []
    for method in ("lr", "mlp"):
        ids = {
            key[0]: ranks(p[selection], y)
            for key, p in pred.items()
            if key[1] == method and key[0] != "scene"
        }
        pairs = [
            ("add3", "add6", "add_defence"),
            ("add6", "add10", "add_motion"),
            ("add10", "all11", "add_ball"),
        ]
        pairs += [
            ("add10" if key == "ball" else "omit_" + key, "all11", "remove_" + key) for key in d.GROUPS
        ]
        for before, after, what in pairs:
            for k in (1, 2):
                diff = (ids[after] <= k).astype(int) - (ids[before] <= k).astype(int)
                results.append(
                    dict(
                        method=method,
                        effect=what,
                        k=k,
                        before=before,
                        after=after,
                        changed_to_correct=int((diff > 0).sum()),
                        changed_to_wrong=int((diff < 0).sum()),
                        net=int(diff.sum()),
                        **interval(group, diff),
                    )
                )
    d.csv(pd.DataFrame(results), "group_effects")


def display_tenths(p):
    # Largest remainder rounding keeps exactly 100.0% on screen.
    w = np.asarray(p) * 1000
    assert abs(w.sum() - 1000) < 1e-6 and np.all(w >= 0)
    units = np.floor(w).astype(int)
    units[np.argsort(-(w - units), kind="stable")[: 1000 - units.sum()]] += 1
    return units.tolist()


def one_outcome(mates, conditional, risk):
    p = (1 - float(risk)) * np.asarray(conditional)
    order = np.argsort(-p, kind="stable")
    shirts = np.asarray(mates, dtype=int)
    assert len(set(shirts)) == 10 and abs(p.sum() + risk - 1) < 1e-10
    probs = [*p[order[:3]].tolist(), float(p[order[3:]].sum()), float(risk)]
    return {
        "shirts": shirts[order[:3]].tolist(),
        "parts": probs,
        "tenths": display_tenths(probs),
        "mates": shirts.tolist(),
        "joint": p.tolist(),
        "conditional": np.asarray(conditional).tolist(),
    }


def examples(frame, pred):
    rp = pred["all11", "mlp"]
    risk = pred["scene", "mlp"][:, 1]
    assert np.max(np.abs((rp * (1 - risk[:, None])).sum(1) + risk - 1)) < 1e-11
    rows = []
    five = []
    for i, r in enumerate(frame.itertuples(index=False)):
        if r.fold == "valid":
            continue
        a = one_outcome(r.mates, rp[i], risk[i])
        event = dict(
            sample_id=r.sample_id,
            game_id=r.game_id,
            fold=r.fold,
            team=r.team_id,
            frame=int(r.frame),
            release=int(r.release),
            passer=int(r.passer),
            receiver=int(r.receiver) if r.use_receiver else None,
            actual=r.direct,
            rank=int(np.where(np.argsort(-rp[i], kind="stable") == r.receiver_ix)[0][0] + 1)
            if r.use_receiver
            else None,
        )
        s = a["shirts"]
        parts = a["parts"]
        rows.append(
            dict(
                **event,
                shirt1=s[0],
                p1=parts[0],
                shirt2=s[1],
                p2=parts[1],
                shirt3=s[2],
                p3=parts[2],
                p_other=parts[3],
                p_loss=parts[4],
            )
        )
        if r.sample_id in CLIPS[:5]:
            assert r.fold == "final"
            five.append(dict(**event, end=int(r.end), **a))
    assert len(five) == 5
    d.csv(pd.DataFrame(rows), "predicted_options")
    d.csv(pd.DataFrame(rows).query("sample_id in @CLIPS").reset_index(drop=True), "final_five")
    d.save(d.out() / "checks" / "final_five.json", five)


def risk_tables(frame, pred, receipt):
    risk = pred["scene", "mlp"][:, 1]
    test = frame.fold.eq("test").to_numpy()
    known = frame.known.to_numpy()
    y = frame.fail.to_numpy(int)
    groups = []
    for name, mask in [("known", test & known), ("all_inputs", test)]:
        ix = np.where(mask)[0]
        for j, ids in enumerate(np.array_split(ix[np.argsort(risk[ix], kind="stable")], 10), 1):
            evidence = known[ids]
            failures = y[ids].sum()
            n = len(ids)
            groups.append(
                dict(
                    sample=name,
                    decile=j,
                    n=n,
                    unknown=int((~evidence).sum()),
                    failed=int(failures),
                    predicted=float(risk[ids].mean()),
                    actual_known=float(failures / evidence.sum()),
                    lower=float(failures / n),
                    upper=float((failures + (~evidence).sum()) / n),
                )
            )
    d.csv(pd.DataFrame(groups), "risk_deciles")
    un = frame[test & ~known].copy()
    un["estimate"] = risk[test & ~known]
    d.csv(
        un.groupby("reason").estimate.agg(["size", "mean", "median"]).reset_index(),
        "unresolved_test_estimates",
    )
    cal = pd.DataFrame(reliability(risk[test & known], y[test & known])[1])
    d.csv(cal, "risk_calibration")
    receipt["unresolved_test"] = dict(
        n=len(un), mean_prediction=float(un.estimate.mean()), known_mean=float(risk[test & known].mean())
    )
    receipt["risk_deciles"] = [r for r in groups if r["sample"] == "known"]


def compare(frame, pred, receipt):
    indices = frame.fold.eq("test") & frame.use_receiver
    group = frame.loc[indices]
    y = group.receiver_ix.to_numpy(int)
    results = []
    for method in ("lr", "mlp"):
        prob = pred["all11", method][indices]
        rank = ranks(prob, y)
        effects_by_game = group[["game_id"]].copy()
        effects_by_game["top1"] = rank == 1
        effects_by_game["top2"] = rank <= 2
        for key, rows in effects_by_game.groupby("game_id"):
            results.append(
                dict(
                    method=method,
                    game_id=key,
                    n=len(rows),
                    first=int(rows.top1.sum()),
                    two=int(rows.top2.sum()),
                    top1=float(rows.top1.mean()),
                    top2=float(rows.top2.mean()),
                )
            )
        receipt[method] = dict(
            receiver_metrics(prob, y), second_only=interval(group, (rank == 2).astype(int))
        )
        use = frame.fold.eq("test") & frame.known
        outcome = frame.fail.to_numpy(int)[use]
        p = pred["scene", method][use, 1]
        receipt[method]["failure"] = stack_labels(outcome, p)
        joint = pred["all11", method] * (1 - pred["scene", method][:, 1:2])
        z = np.column_stack((joint, pred["scene", method][:, 1]))
        m = indices | (frame.fold.eq("test") & frame.fail)
        targets = np.where(frame.fail, 10, frame.receiver_ix).astype(int)
        assert (targets[m] >= 0).all()
        receipt[method]["joint_n"] = int(m.sum())
        receipt[method]["joint_logloss"] = float(log_loss(z[m], targets[m]).mean())
    d.csv(pd.DataFrame(results), "by_match")
    rr = {k: ranks(pred["all11", k][indices], y) for k in ("mlp", "lr")}
    for i in (1, 2):
        diff = (rr["mlp"] <= i).astype(int) - (rr["lr"] <= i).astype(int)
        receipt[f"mlp_minus_lr_top{i}"] = interval(group, diff)
    known = frame[frame.fold.eq("test") & frame.known]
    p_train = receipt["train_failure_rate"]
    receipt["risk_reference_brier"] = float(np.mean((known.fail.to_numpy(float) - p_train) ** 2))


def main(early=False):
    root = d.out()
    frame = d.panel()
    train = frame[frame.fold.eq("train") & frame.known]
    summary = {"train_failure_rate": float(train.fail.mean())}
    frame = frame[~frame.fold.eq("train")].reset_index(drop=True)
    with np.load(root / "private" / "inference.npz", allow_pickle=False) as arrays:
        assert np.array_equal(arrays["ids"], frame.sample_id.to_numpy())
        inputs = {k: arrays[k] for k in ("receiver", "failure")}
    metrics = []
    predictions = {}
    portable = {}
    records = []
    settings = list(d.designs())[: 2 if early else None]
    for task, variant, columns in settings:
        keys = d.RECEIVER if task == "receiver" else d.CONTEXT
        for method in ("lr", "mlp"):
            models = []
            for seed in SEEDS if method == "mlp" else (0,):
                path = root / "models" / f"{task}_{variant}_{method}_{seed}.json"
                model = json.loads(path.read_text())
                assert model["indices"] == columns and model["columns"] == [keys[i] for i in columns]
                assert model["input_digest"] == checksum(root / "private" / (task + ".npz"))
                assert model["max_error"] < 1e-6 and model["seed"] == seed
                models.append(model)
                records.append(
                    {
                        k: model[k]
                        for k in (
                            "task",
                            "variant",
                            "method",
                            "seed",
                            "n",
                            "rows",
                            "iterations",
                            "verified",
                            "max_error",
                            "native_reload",
                            "seconds",
                            "app",
                        )
                    }
                )
            p, scale = fit_scale(models, frame, inputs[task], task)
            summarise(frame, p, task, variant, method, scale, metrics)
            predictions[variant, method] = p
            if variant in ("scene", "all11") and method == "mlp":
                portable[task] = {"models": models, "scale": scale}
    d.save(root / "models" / "inference.json", portable)
    examples(frame, predictions)
    risk_tables(frame, predictions, summary)
    compare(frame, predictions, summary)
    if not early:
        effects(frame, predictions)
        d.csv(pd.DataFrame(metrics), "model_metrics")
        d.csv(pd.DataFrame(records), "spark_fits")
        summary["designs"] = len(settings)
        summary["fits"] = len(records)
        summary["models_verified_max_error"] = max(e["max_error"] for e in records)
    d.save(root / "checks" / ("summary.json" if not early else "preview.json"), summary)
    print(
        pd.DataFrame(metrics)
        .query("fold=='test'")[["task", "method", "variant", "n", "top1", "top2", "ap", "brier"]]
        .to_string(index=False),
        flush=True,
    )
    print((root / "derived/final_five.csv").read_text(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--early", action="store_true")
    main(p.parse_args().early)
