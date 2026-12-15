"""Prepare report figures 5–7 from the compact table and the verified model scores."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.v2_pass_direct_example import main as explain_decision
from v2_engine import pass_direct as d
from v2_engine.action_lab import clips_path, root
from v2_engine.pass_replay import FIRST, read_packets
from v2_engine.pass_rolling import roster_numbers
from v2_engine.pass_tactical_check import review_sample


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def aggregate(frame):
    # Reuse exactly matching historical endpoints. Evaluate additional eligible passes once.
    used = frame[frame.use_receiver].set_index("sample_id")
    path = root() / "derived/retrospective_breaks.csv"
    ledger = pd.read_csv(path, usecols=["sample_id", "mode", "reason", "last"]).set_index("sample_id")
    assert ledger.index.is_unique
    missing = list(used.index.difference(ledger.index))
    if missing:
        assert used.loc[missing, "short_added"].all()
        for row in pq.read_table(
            clips_path(), filters=[("sample_id", "in", missing)], use_threads=False
        ).to_pylist():
            key = row["sample_id"]
            result = review_sample(row, used.loc[key], {}, {})
            ledger.loc[key, ["mode", "reason", "last"]] = [
                result.get("mode"),
                result["reason"],
                result.get("last"),
            ]
    eligible = ledger.loc[used.index].copy()
    assert len(eligible) == 39256
    summaries = []
    for fold in d.FOLDS + ["all"]:
        part = eligible if fold == "all" else eligible[used.fold.eq(fold)]
        mode = part["mode"].value_counts().to_dict()
        inner = mode.get("Through", 0) + mode.get("Over", 0)
        outside = mode.get("Around", 0)
        summaries.append(
            dict(
                fold=fold,
                n=len(part),
                inside=inner,
                through=mode.get("Through", 0),
                over=mode.get("Over", 0),
                around=outside,
                not_classified=len(part) - inner - outside,
            )
        )
    d.csv(pd.DataFrame(summaries), "tactical_routes")
    d.csv(eligible.groupby("reason").size().reset_index(name="n"), "route_evidence")
    info = read(root() / "checks/reviewed_attack.json")
    readings = []
    for a in info["passes"]:
        details = a.get("details", [])
        readings.append(
            dict(
                start=a["release"],
                end=a["end"],
                sender=a["sender"],
                receiver=a["receiver"],
                type=a.get("mode") or "",
                status=a.get("reason"),
                crossing=details[0]["source_frame"] if details else None,
                bypassed=details[0]["group_bypassed"] if details else None,
            )
        )
    d.csv(pd.DataFrame(readings), "five_routes")
    d.csv(pd.DataFrame(info["runs"]), "final_runs")
    return summaries[-1]


def case_data(frame):
    folder = d.out()
    cases = frame[frame.fold.ne("train")].reset_index(drop=True)
    i = cases.index[cases.sample_id.eq("train_021702")].item()
    r = cases.loc[i]
    assert r.frame == 68036 and r.fold == "final"
    with np.load(folder / "private/inference.npz", allow_pickle=False) as arr:
        assert arr["ids"][i] == r.sample_id
        features = arr["receiver"][i]
        context = arr["failure"][i]
    values = pd.DataFrame(features, columns=d.RECEIVER)
    values.insert(0, "shirt", r.mates)
    d.csv(values, "example_option_inputs")
    d.csv(pd.DataFrame({"field": d.CONTEXT, "value": context}), "example_global_inputs")
    roster, p = read_packets()
    data = p[int(r.frame) - FIRST]
    assert data["frame_num"] == r.frame
    raw = roster_numbers(roster)
    selected = [9, 10, 20, -22, -18, -14, -4, -8, -7]
    previous = p[int(r.frame) - FIRST - 9]
    dt = (data["video_ms"] - previous["video_ms"]) / 1000
    points = []
    for shirt, (x, y), (a, b) in zip(raw, data["positions"], previous["positions"], strict=True):
        if shirt in selected:
            points.append(dict(id=shirt, x=x, y=y, vx=(x - a) / dt, vy=(y - b) / dt))
    # Draw the actual decision matrix, with columns ordered as in the feature legend.
    weights = read(folder / "models/inference.json")

    def normalize(key, raw):
        fitted = weights[key]["models"][0]
        return ((raw - np.asarray(fitted["mean"])) / np.asarray(fitted["scale"])).round(5)

    order = [d.RECEIVER.index(k) for names in d.GROUPS.values() for k in names]
    matrix = normalize("receiver", features)[:, order]
    scene = normalize("failure", context)
    # Only the small number of frames drawn in the projection are exported.
    panels = []
    for offset in [9, 5, 0]:
        stamp = p[int(r.frame) - FIRST - offset]
        panels.append(dict(players=np.round(stamp["positions"], 2).tolist(), ball=stamp["ball_xyz"][:2]))
    return dict(
        frame=int(r.frame),
        panels=panels,
        matrix=matrix.tolist(),
        scene=scene.tolist(),
        options=json.loads(values.to_json(orient="records")),
        points=points,
        ball=data["ball_xyz"],
        seconds=dt,
    )


def identity_evidence(frame):
    """Do not treat an identity match based on the event ledger as a video audit."""
    rankable = frame.loc[frame.use_receiver].copy()
    rankable["evidence"] = rankable.receiver_support
    # Visibility before release is the candidate-slot flag, even for a recovered shirt.
    rankable["receiver_visible"] = [bool(r.seen[r.receiver_ix]) for r in rankable.itertuples()]
    rankable.loc[rankable.short_added, "evidence"] = "short_proximity"
    assert rankable.evidence.notna().all()
    groups = rankable.groupby(["fold", "evidence"]).agg(
        n=("sample_id", "size"), across=("stitched", "sum"), visible_before=("receiver_visible", "sum")
    )
    d.csv(groups.reset_index(), "receiver_evidence")
    test = rankable.loc[
        rankable.fold.eq("test"), ["sample_id", "evidence", "stitched", "passer_support"]
    ]
    predictions = pd.read_csv(d.out() / "derived/predicted_options.csv")
    predictions = predictions.loc[predictions.fold.eq("test") & predictions["rank"].notna()]
    test = test.merge(predictions[["sample_id", "rank"]], on="sample_id", validate="one_to_one")
    assert len(test) == len(predictions) == 6288
    disputed = test.evidence.eq("disputed") | test.passer_support.eq("disputed")
    near = test.evidence.eq("confirmed") & test.passer_support.eq("confirmed")
    rows = []
    for name, part in (
        ("all", test),
        ("without_conflict", test[~disputed]),
        ("both_confirmed", test[near]),
        ("stitched", test[test.stitched]),
    ):
        rows.append(
            dict(
                group=name,
                n=len(part),
                first=int(part["rank"].eq(1).sum()),
                two=int(part["rank"].le(2).sum()),
                top1=part["rank"].eq(1).mean(),
                top2=part["rank"].le(2).mean(),
            )
        )
    d.csv(pd.DataFrame(rows), "identity_check")
    return rankable.evidence.value_counts().to_dict()


def main():
    folder = d.out()

    def check(k):
        return read(folder / "checks" / (k + ".json"))

    def table(k):
        return pd.read_csv(folder / "derived" / (k + ".csv"))

    frame = d.panel()
    proof = read(root() / "checks/spark_full_check.json")
    assert proof["rows"] == 106674 and not proof["differing_columns"]
    total = sum(item["n"] for item in read(root() / "checks/raw_events.json").values())
    assert total == 87939
    d.save(
        folder / "checks/feature_provenance.json",
        dict(
            source="SoccerNet-GAR tracking-full",
            clips=total,
            matched=proof["rows"],
            same_columns=proof["fields"],
            spark=proof["version"],
            app=proof["app"],
            kernel_plan=proof["plan"],
            scope="Shared Arrow features verified by Spark. Projection and training only use the 6-frame PASS subset.",
        ),
    )
    decision = case_data(frame)
    explain_decision()
    routes = aggregate(frame)
    metrics = table("model_metrics").query("fold=='test' and task=='receiver'")
    cohort = table("cohorts")
    forward = []
    for name, cols, label in [
        ("add3", 3, "空间位置"),
        ("add6", 6, "加入防守压力"),
        ("add10", 10, "加入球员移动"),
        ("all11", 11, "加入来球方向"),
    ]:
        row = dict(stage=label, features=cols)
        for model in ("lr", "mlp"):
            q = metrics[(metrics.method == model) & (metrics.variant == name)].iloc[0]
            for field in ("top1", "top2"):
                row[f"{model}_{field}"] = q[field]
        forward.append(row)
    d.csv(pd.DataFrame(forward), "ablation")
    raw_inputs = table("input_checks")
    input_count = int(raw_inputs[d.FOLDS].sum().sum())
    assert input_count == 51519
    data = dict(
        reg_pass=input_count,
        cohorts=json.loads(cohort.to_json(orient="records")),
        metrics=check("summary"),
        total=total,
        example=check("example"),
        alerts=check("alerts"),
        identity=identity_evidence(frame),
        candidate=decision,
        ablation=forward,
        final=check("final_five"),
        routes=routes,
    )
    d.save(folder / "derived/figure_data.json", data)
    print(routes, flush=True)
    print(pd.DataFrame(forward).round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
