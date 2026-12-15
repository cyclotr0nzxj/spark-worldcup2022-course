"""Decide on ten past frames and prepare local replay packets for the final."""

from __future__ import annotations

import json
from collections import deque

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.v2_pass_fit import score, softmax
from v2_engine.action_lab import FINAL, clips_path, dump, root
from v2_engine.pass_features import MATES, snapshot
from v2_lakehouse.compact import VISIBLE, unpack

FIRST, SHOT, LAST = 67872, 68200, 68240
FPS = 30000 / 1001
PERIOD_MS = 1000 / FPS
CLIPS = [f"train_{n:06d}" for n in range(21699, 21705)]
FIELDS = (
    "frame_num",
    "video_ms",
    "period_slots",
    "positions",
    "visibility",
    "sources",
    "roles",
    "ball_xyz",
    "ball_source",
)
KICKS = {67906: 26, 67952: 20, 68003: 10, 68042: 9, 68147: 20}
TASKS = ("receiver", "outcome", "direction")


def source():
    rows = pq.read_table(
        clips_path(),
        filters=[("game_id", "=", FINAL), ("sample_id", "in", CLIPS)],
        use_threads=False,
    ).to_pylist()
    rows.sort(key=lambda r: r["sample_id"])
    assert [r["sample_id"] for r in rows] == CLIPS
    roster = {"home_jerseys": rows[0]["home_jerseys"], "away_jerseys": rows[0]["away_jerseys"]}
    frames = {}
    comparisons = 0
    for row, frame in zip(rows, [*KICKS, SHOT], strict=True):
        assert row["attack_dir"] == 1 and row["period"] == 1 and row["team_side"] == "home"
        assert row["home_team_id"] == "364" and row["away_team_id"] == "363"
        assert all(row[k] == v for k, v in roster.items())
        a = unpack(row)
        assert a["frame_num"][row["anchor"]] == frame
        for j, num in enumerate(a["frame_num"]):
            f = int(num)
            if f < FIRST or f > LAST or not a["ball_source"][j]:
                continue
            data = {key: a[key][j].tolist() for key in FIELDS}
            if f in frames:
                # All inputs to the forecaster must be identical in overlapping clips.
                if data != frames[f]:
                    mismatches = [key for key in FIELDS if data[key] != frames[f][key]]
                    raise ValueError((row["sample_id"], f, mismatches))
                comparisons += 1
            else:
                frames[f] = data
    packets = [frames[i] for i in range(FIRST, LAST + 1)]
    times = np.asarray([a["video_ms"] for a in packets])
    assert np.max(abs(np.diff(times) - PERIOD_MS)) < 0.21
    assert all(len(a["positions"]) == 22 and min(a["visibility"]) > 0 for a in packets)
    assert all(
        np.isfinite(np.array(a["positions"])).all() and np.isfinite(a["ball_xyz"]).all()
        for a in packets
    )
    # In the supplied tracking the post-shot estimate crosses *outside* the posts.
    # Do not draw that segment or infer a goal from the numerical trajectory.
    assert rows[-1]["action"] == "GOAL"
    assert frames[68238]["ball_xyz"][0] >= 52.5 and abs(frames[68238]["ball_xyz"][1]) > 3.66
    return roster, packets, comparisons


def prepare():
    roster, packets, compared = source()
    dump(
        "replay_input",
        {
            "roster": roster,
            "source": CLIPS,
            "equal_overlaps": compared,
            "first": FIRST,
            "last": LAST,
            "shot": SHOT,
            "frames": len(packets),
            "goal_action": "GOAL",
            "post_shot_ball": "hidden",
            "external_passer": True,
            "feed": "replay",
            "age_frames": [6, 15],
        },
    )
    pq.write_table(
        pa.Table.from_pylist(packets), root() / "parquet/attack.parquet", compression="zstd"
    )
    print(len(packets), "packets", compared, "matching overlap observations", flush=True)


def read_packets():
    roster = json.loads((root() / "checks/replay_input.json").read_text())["roster"]
    packets = pq.read_table(root() / "parquet/attack.parquet").to_pylist()
    assert [r["frame_num"] for r in packets] == list(range(FIRST, LAST + 1))
    return roster, packets


def prepare_head(fits):
    """Fuse like-shaped, one-hidden-layer MLPs without changing mean logits."""
    base = fits[0]
    if len(fits) == 1:
        return [base]
    assert all(m["method"] == "mlp" for m in fits)
    for m in fits:
        for name in ("indices", "mean", "scale", "task", "layers"):
            assert m[name] == base[name]
    d, h, y = base["layers"]
    packed = np.array([m["weights"] for m in fits], dtype=float)
    w1, b1, w2, b2 = np.split(packed, [d * h, (d + 1) * h, (d + 1 + y) * h], axis=1)
    weights = np.concatenate(
        (
            w1.reshape(len(fits), d, h).transpose(1, 0, 2).ravel(),
            b1.ravel(),
            w2.ravel() / len(fits),
            b2.mean(axis=0),
        )
    )
    return [
        dict(
            base,
            layers=[d, h * len(fits), y],
            weights=weights,
            indices=np.asarray(base["indices"]),
            mean=np.asarray(base["mean"]),
            scale=np.asarray(base["scale"]),
        )
    ]


def forecast(features, selected, lead):
    result = {"mates": features["mates"]}
    for task in TASKS:
        if task == "receiver":
            x = np.frombuffer(features["candidates"], "<f4").reshape(10, len(MATES))
        else:
            x = np.frombuffer(features["analytic"], "<f4")
        fits, scale = selected[task, lead]
        logits = (
            score(x, fits[0]) if len(fits) == 1 else np.mean([score(x, m) for m in fits], axis=0)
        )
        probabilities = softmax(logits * scale)
        assert np.isfinite(probabilities).all() and abs(probabilities.sum() - 1) < 1e-9
        result[task] = probabilities.tolist()
    return result


class Replay:
    def __init__(self, roster, selected):
        self.context = dict(roster, team_side="home", period=1, attack_dir=1, sample_id="stream")
        self.history = deque(maxlen=10)
        self.selected = selected
        self.first_x = None
        self.previous = None

    def update(self, packet, signal):
        f = packet["frame_num"]
        if self.previous is not None and f != self.previous + 1:
            raise ValueError("Non-contiguous frame in replay")
        self.previous = f
        self.history.append(packet)
        pos = np.asarray(packet["positions"])
        ball = np.asarray(packet["ball_xyz"][:2])
        if self.first_x is None:
            self.first_x = ball[0]
        trace = {"frame": f, "visible": packet["visibility"].count(VISIBLE)}
        if f <= SHOT:
            d = np.linalg.norm(pos[11:] - ball, axis=1)
            trace.update(
                advance=float(ball[0] - self.first_x),
                gap=float(d.min()),
                nearest=int(self.context["away_jerseys"][d.argmin()]),
            )
            if len(self.history) > 6:
                r = self.history[-7]
                t = (packet["video_ms"] - r["video_ms"]) / 1000
                trace["speed"] = float(np.linalg.norm(ball - r["ball_xyz"][:2]) / t)
        if signal:
            passer, lead = signal
            assert len(self.history) == 10
            arrays = {key: np.asarray([p[key] for p in self.history]) for key in FIELDS}
            row = dict(self.context, anchor=9 + lead)
            features = snapshot(row, passer, lead, arrays)
            assert features["why"] == "ok" and features["frame"] == f
            # Intermediate ticks use the primary scale. Only -6 and -15 are
            # compared with batch and have their own validation calibration.
            model_lead = 15 if lead == 15 else 6
            pred = forecast(features, self.selected, model_lead)
            trace.update(passer=passer, lead=lead, scale_lead=model_lead, **pred)
        return trace
