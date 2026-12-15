"""One in-memory path for one game. MLlib fits offline, no per-frame Spark job.

Packets carry poses and timestamps only. The feed neither announces a release
time nor identifies the player. A scored tick answers "if this player passes".
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, deque

import numpy as np
import pandas as pd

from scripts.v2_pass_fit import softmax
from v2_engine import pass_direct as d
from v2_engine.pass_replay import FIELDS, FPS, prepare_head, read_packets
from v2_engine.pass_rolling import near_ball, roster_numbers


def supplement(people, ball, times):
    now = people[:, -1]
    mates = now[:, 1:11]
    dt = -times[:, 0, None, None]
    line = np.partition(now[:, 11:, 0], -2, axis=1)[:, -2, None]
    gap = np.clip(mates[:, :, 0] - line, -15, 10)
    targets = mates + ((mates - people[:, 0, 1:11]) / dt) * 0.5
    delta = targets - now[:, :1]
    axis = delta / np.maximum(np.linalg.norm(delta, axis=2, keepdims=True), 0.01)
    incoming = (ball[:, -1:, :2] - ball[:, :1, :2]) / dt
    direction = (incoming * axis).sum(axis=-1) / np.maximum(np.linalg.norm(incoming, axis=-1), 2)
    return gap, direction


class Scorer:
    """Three seed-specific MLPs with shared input scaling and one fused multiply."""

    def __init__(self, spec):
        model = prepare_head(spec["models"])[0]
        self.mu = model["mean"]
        self.sd = model["scale"]
        n, h, o = model["layers"]
        assert o == 2 and n == 11 and h == 48
        w = model["weights"]
        self.w = w[: n * h].reshape(n, h)
        self.b = w[n * h : (n + 1) * h]
        out = w[(n + 1) * h : -2].reshape(h, 2)
        self.u = (out[:, 1] - out[:, 0]) * spec["scale"]
        self.c = (w[-1] - w[-2]) * spec["scale"]

    def __call__(self, features):
        x = np.clip((features - self.mu) / self.sd, -8, 8)
        hidden = 1 / (1 + np.exp(np.clip(-(x @ self.w + self.b), -500, 500)))
        return hidden @ self.u + self.c


class Forecaster:
    def __init__(self):
        spec = json.loads((d.out() / "models" / "inference.json").read_text())
        self.receiver = Scorer(spec["receiver"])
        self.risk = Scorer(spec["failure"])

    def __call__(self, choices, context):
        q = softmax(self.receiver(choices))
        u = np.clip(self.risk(context), -500, 500)
        loss = 1 / (1 + np.exp(-u))
        return (1 - loss[..., None]) * q, loss


def small_scene(xy, ball, dt, keeper):
    """The two 11-column projections, sharing all distances and directions."""
    now, previous = xy[-1], xy[0]
    sender = now[0]
    mates = now[1:11]
    defence = now[11:]
    delta = mates - sender
    distance = np.maximum(np.linalg.norm(delta, axis=1), 0.01)
    axis = delta / distance[:, None]
    offset = defence - sender
    along = axis @ offset.T
    lateral = np.abs(axis[:, 0, None] * offset[:, 1] - axis[:, 1, None] * offset[:, 0])
    lane = np.minimum(
        10, np.where((along > 0.5) & (along < distance[:, None] - 0.5), lateral, 10).min(axis=1)
    )
    sep = np.linalg.norm(mates[:, None, :] - defence, axis=-1).min(axis=1)
    before = np.linalg.norm(previous[1:11, None, :] - previous[11:], axis=-1).min(axis=1)
    velocity = (now[:11] - previous[:11]) / dt
    speed = np.linalg.norm(velocity, axis=1)
    move = (velocity[1:] * axis).sum(axis=1)
    line = np.partition(defence[:, 0], -2)[-2]
    ball_speed = np.linalg.norm(ball[-1, :2] - ball[0, :2]) / dt
    gap, incoming = supplement(
        xy[None].astype(np.float32), ball[None].astype(np.float32), np.array([[-dt, 0]], np.float32)
    )
    choice = np.column_stack(
        (
            distance,
            np.minimum(sep, 12),
            lane,
            move.clip(-10, 10),
            ((sep - before) / dt).clip(-10, 10),
            axis @ velocity[0] / max(2, speed[0]),
            gap[0],
            delta[:, 0],
            np.minimum(speed[1:], 10),
            keeper,
            incoming[0],
        )
    )
    scene = [
        sender[0],
        abs(sender[1]),
        distance.min(),
        (distance <= 15).sum(),
        min(15, np.linalg.norm(offset, axis=1).min()),
        ((axis[:, 0] >= 0.5) & (sep >= 3) & (lane >= 1.5)).sum(),
        line - sender[0],
        speed[0],
        min(20, np.linalg.norm(ball[-1, :2] - sender)),
        min(5, ball[-1, 2]),
        min(40, ball_speed),
    ]
    return choice.astype(np.float32), np.asarray(scene, dtype=np.float32)


class Analyst:
    def __init__(self, model, roster, home_direction):
        self.model = model
        self.sign = home_direction
        self.shirts = roster_numbers(roster)
        self.history = deque(maxlen=10)
        self.indices = {}
        for ix, actor in enumerate(self.shirts):
            start = 0 if actor > 0 else 11
            own = [j for j in range(start, start + 11) if j != ix]
            self.indices[actor] = [ix] + own + list(range(11 - start, 22 - start))

    def update(self, p):
        if self.history:
            previous = self.history[-1]
            if (
                p["frame_num"] != previous["frame_num"] + 1
                or p["period_slots"] != previous["period_slots"]
                or not 15 <= p["video_ms"] - previous["video_ms"] <= 60
                or p["ball_source"] != previous["ball_source"]
                or p["sources"] != previous["sources"]
            ):
                self.history.clear()
        tick = {"frame": p["frame_num"], "status": "warmup"}
        if (
            not p["ball_source"]
            or min(p["visibility"]) <= 0
            or min(p["sources"]) <= 0
            or not np.isfinite(p["positions"]).all()
            or not np.isfinite(p["ball_xyz"]).all()
        ):
            self.history.clear()
            return dict(tick, status="missing")
        self.history.append(p)
        if len(self.history) < 10:
            return tick
        near = near_ball(
            *([q[k] for q in self.history] for k in ("positions", "ball_xyz", "video_ms")), self.shirts
        )
        actor = near["gated"]
        if not actor:
            return dict(tick, status=near["reason"])
        old = self.history[0]
        dt = (p["video_ms"] - old["video_ms"]) / 1000
        order = self.indices[actor]
        sign = self.sign * (1 if actor > 0 else -1)
        xy = np.asarray([old["positions"], p["positions"]], float)[:, order, :] * sign
        if np.max(np.linalg.norm(xy[-1] - xy[0], axis=1)) > 12 * dt:
            return dict(tick, status="jump")
        ball = np.asarray([old["ball_xyz"], p["ball_xyz"]], float)
        ball[:, :2] *= sign
        keepers = np.asarray(p["roles"])[order[1:11]] == 2
        features, context = small_scene(xy, ball, dt, keepers)
        probabilities, loss = self.model(features, context)
        return dict(
            tick,
            status="scored",
            passer=actor,
            mates=[abs(self.shirts[j]) for j in order[1:11]],
            joint=probabilities.tolist(),
            loss=float(loss),
        )


def parity():
    from v2_engine.pass_direct_score import array_logits
    from v2_engine.pass_rolling import estimate_samples

    with np.load(d.out() / "private/inference.npz", allow_pickle=False) as z:
        x, y, ids = z["receiver"], z["failure"], z["ids"]
    with np.load(d.out() / "scratch/choice/holdout.npz", allow_pickle=False) as raw:
        assert np.array_equal(ids, raw["ids"])
        gap, alignment = supplement(raw["people"], raw["ball"], raw["times"])
        assert np.allclose(gap, x[..., d.RECEIVER.index("line_gap")], atol=1e-6)
        assert np.allclose(alignment, x[..., d.RECEIVER.index("incoming_alignment")], atol=1e-6)
    spec = json.loads((d.out() / "models" / "inference.json").read_text())
    ps = []
    for task, inputs in [("receiver", x), ("failure", y)]:
        logits = array_logits(inputs, spec[task]["models"], task)
        ps.append(softmax(logits * spec[task]["scale"]))
    model = Forecaster()
    joint, risk = [], []
    for i in range(0, len(x), 128):
        h, k = model(x[i : i + 128], y[i : i + 128])
        joint.append(h)
        risk.append(k)
    err = float(
        max(
            np.abs(np.concatenate(joint) - ps[0] * ps[1][:, :1]).max(),
            np.abs(np.concatenate(risk) - ps[1][:, 1]).max(),
        )
    )
    assert err < 1e-10
    # Score sender screening independently on the test games at annotated instants.
    t = d.panel().query("fold=='test'").set_index("sample_id")
    contact = estimate_samples(t[["game_id", "frame"]]).reindex(t.index)
    pred = pd.read_csv(d.out() / "derived/predicted_options.csv").set_index("sample_id").loc[t.index]
    assert (pred.passer == t.passer).all() and len(t) == 7633
    correct = contact.gated.eq(contact.sign * t.passer)
    selected = t.use_receiver
    # A local, ephemeral table to test the numerical port of both fitted heads.
    columns = np.column_stack([x.reshape(len(x), -1), y, np.concatenate(joint), np.concatenate(risk)])
    columns.astype("<f8").tofile(d.out() / "private" / "port.bin")
    measured = {
        "observations": len(x),
        "max_error": err,
        "test_times": len(t),
        "emitted": int(contact.gated.ne(0).sum()),
        "right_sender": int(correct.sum()),
        "cohort_receiver": int(selected.sum()),
        "right_sender_with_receiver": int((selected & correct).sum()),
        "both_top1": int((selected & correct & pred["rank"].eq(1)).sum()),
        "both_top2": int((selected & correct & pred["rank"].le(2)).sum()),
        "scope": "Only known release times minus six frames. Rejections and incorrect senders count as misses.",
    }
    d.save(d.out() / "checks/portable.json", measured)
    print(measured, flush=True)


def check_ticks(ticks):
    reference = json.loads((d.out() / "checks/final_five.json").read_text())
    lookup = {t["frame"]: t for t in ticks}
    errors = []
    for e in reference:
        actual = lookup[e["frame"]]
        assert (
            actual["status"] == "scored"
            and actual["passer"] == e["passer"]
            and actual["mates"] == e["mates"]
        )
        delta = np.max(
            np.abs(
                np.array(actual["joint"] + [actual["loss"]]) - np.array(e["joint"] + [e["parts"][-1]])
            )
        )
        errors.append(float(delta))
    assert max(errors) < 1e-6, errors
    return errors


def stream_fixture():
    roster, packets = read_packets()
    messages = [
        json.dumps({name: p[name] for name in FIELDS}, separators=(",", ":"), allow_nan=False)
        for p in packets
    ]
    warm = Analyst(Forecaster(), roster, 1)
    expected = [warm.update(json.loads(b)) for b in messages]
    errors = check_ticks(expected)
    path = d.out() / "private"
    (path / "ticks.jsonl").write_text("\n".join(messages) + "\n")
    d.save(
        path / "benchmark.json",
        dict(
            shirts=roster_numbers(roster), expected=expected, fps=FPS, max_error_at_five_cuts=max(errors)
        ),
    )
    print(Counter(t["status"] for t in expected), errors, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parity", action="store_true")
    if parser.parse_args().parity:
        parity()
    stream_fixture()
