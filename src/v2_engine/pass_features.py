"""Score the ten possible receivers and describe the whole choice set at a cutoff.

Only the announced passer, side, attack direction and the last ten observed frames
are used. The two model tables share the same outfield geometry and velocity code.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pyarrow as pa

from v2_engine.action_lab import clips_path, record_plan, root, session, stage
from v2_lakehouse.compact import VISIBLE, unpack

LEADS = (6, 15)
MATES = (
    "distance",
    "near",
    "long",
    "advance",
    "angle",
    "infield",
    "keeper",
    "space",
    "lane",
    "blocked",
    "behind",
    "run",
    "widen",
    "alignment",
    "opening",
    "forward_run",
    "toward_ball",
    "lane_change",
    "press_distance",
)
SITUATION = (
    "x",
    "width",
    "keeper",
    "min_distance",
    "nearby",
    "ahead",
    "advanced",
    "width_support",
    "pressure",
    "pressure_count",
    "pressure_change",
    "nearest_lane",
    "free_mates",
    "free_forward",
    "free_back",
    "defence_depth",
    "forward_space",
    "sender_forward",
    "sender_side",
    "sender_speed",
    "forward_runs",
    "fast_runs",
    "returning",
    "fastest",
    "opening_options",
    "gap_to_ball",
    "ball_height",
    "ball_speed",
    "arrival_x",
    "arrival_y",
)
SCHEMA = pa.schema(
    [
        ("sample_id", pa.string()),
        ("lead", pa.int32()),
        ("why", pa.string()),
        ("frame", pa.int64()),
        ("mates", pa.list_(pa.int32())),
        ("seen", pa.list_(pa.bool_())),
        ("sender_seen", pa.bool_()),
        ("coverage", pa.int32()),
        ("analytic", pa.binary()),
        ("candidates", pa.binary()),
        ("direct_runs", pa.int32()),
        ("moving", pa.int32()),
    ]
)
REGULATION = """(period=1 AND match_ms>=0 AND match_ms<2700000) OR
                 (period=2 AND match_ms>=2700000 AND match_ms<5400000)"""


def lanes(points, passer, mates, defence):
    delta = points[mates] - points[passer]
    distance = np.maximum(np.linalg.norm(delta, axis=1), 0.01)
    direction = delta / distance[:, None]
    offset = points[defence] - points[passer]
    along = direction @ offset.T
    lateral = np.abs(direction[:, 0, None] * offset[:, 1] - direction[:, 1, None] * offset[:, 0])
    between = (along > 0.5) & (along < distance[:, None] - 0.5)
    lane = np.where(between, lateral, 10.0).min(axis=1).clip(max=10)
    return delta, distance, direction, lane


def scene(now, past, seconds, passer, mates, defence, keepers, ball, prior_ball):
    # Keep the original field order for the verified Arrow feature table.
    source = now[passer]
    delta, distance, direction, lane = lanes(now, passer, mates, defence)
    previous_lane = lanes(past, passer, mates, defence)[3]

    def separation(points):
        return np.linalg.norm(points[mates, None] - points[defence][None], axis=-1).min(axis=1)

    space = separation(now)
    movement = (now - past) / seconds
    velocity, sender = movement[mates], movement[passer]
    run = np.linalg.norm(velocity, axis=1).clip(max=10)
    projected = np.sum(velocity * direction, axis=1).clip(-10, 10)
    opening = ((space - separation(past)) / seconds).clip(-10, 10)
    speed = np.linalg.norm(sender)
    d = np.linalg.norm(now[defence] - source, axis=1)
    min_before = np.linalg.norm(past[defence] - past[passer], axis=1).min()
    line = np.partition(now[defence, 0], -2)[-2]
    free = (space >= 3) & (lane >= 1.5)
    front, back = direction[:, 0] >= 0.5, direction[:, 0] <= -0.5
    ball_xy = ball[:2] - source
    ball_motion = (ball[:2] - prior_ball[:2]) / seconds

    # Per-option pressure interaction. A constant field alone cancels in a ranking.
    pressure = max(0.0, 1.0 - d.min() / 5.0)
    candidates = np.column_stack(
        (
            distance,
            np.maximum(7 - distance, 0),
            np.maximum(distance - 20, 0),
            delta[:, 0],
            direction[:, 0],
            abs(source[1]) - np.abs(now[mates, 1]),
            keepers[mates],
            space.clip(max=12),
            lane,
            lane < 1.5,
            now[mates, 0] > line,
            run,
            projected,
            direction @ sender / max(2.0, speed),
            opening,
            velocity[:, 0].clip(-10, 10),
            np.maximum(-projected, 0),
            (lane - previous_lane).clip(-5, 5),
            distance * pressure,
        )
    )
    situation = np.asarray(
        [
            source[0],
            abs(source[1]),
            keepers[passer],
            distance.min(),
            (distance <= 15).sum(),
            front.sum(),
            np.max(delta[:, 0]),
            np.ptp(now[mates, 1]),
            min(d.min(), 15.0),
            (d < 5).sum(),
            np.clip((min_before - d.min()) / seconds, -12, 12),
            lane[distance.argmin()],
            free.sum(),
            (front & free).sum(),
            (back & free).sum(),
            line - source[0],
            space[front].max(initial=0.0).clip(max=15),
            sender[0],
            -np.sign(source[1]) * sender[1],
            speed,
            (velocity[:, 0] > 3).sum(),
            (run >= 5).sum(),
            (projected < -2).sum(),
            run.max(),
            (opening > 1.5).sum(),
            min(20.0, np.linalg.norm(ball_xy)),
            min(5.0, ball[2]),
            min(40.0, np.linalg.norm(ball_motion)),
            np.clip(ball_motion[0], -40, 40),
            np.clip(-np.sign(source[1]) * ball_motion[1], -40, 40),
        ]
    )
    assert candidates.shape == (10, len(MATES)) and situation.shape == (len(SITUATION),)
    assert np.isfinite(candidates).all() and np.isfinite(situation).all()
    return candidates.astype("<f4"), situation.astype("<f4")


def snapshot(row, passer_shirt, lead, arrays=None):
    result = {"sample_id": row["sample_id"], "lead": lead}
    if not passer_shirt or row["anchor"] is None or row["attack_dir"] not in (-1, 1):
        return dict(result, why="unknown_passer")
    home = row["team_side"] == "home"
    if len(row["home_jerseys"]) != 11 or len(row["away_jerseys"]) != 11:
        return dict(result, why="roster")
    shirts = np.array(list(row["home_jerseys"]) + list(row["away_jerseys"]), dtype=int)
    team = np.arange(11) + (0 if home else 11)
    defence = np.arange(11) + (11 if home else 0)
    if (
        len(set(shirts[team])) != 11
        or len(set(shirts[defence])) != 11
        or passer_shirt not in shirts[team]
    ):
        return dict(result, why="absent")
    passer = int(team[shirts[team] == passer_shirt][0])
    mates = team[team != passer]
    a = unpack(row) if arrays is None else arrays
    t = int(row["anchor"]) - lead
    if t < 9:
        return dict(result, why="short")
    window = slice(t - 9, t + 1)
    dt = np.diff(a["video_ms"][window])
    if not (
        np.all(np.diff(a["frame_num"][window]) == 1)
        and np.all((dt >= 15) & (dt <= 60))
        and np.all(a["period_slots"][window] == row["period"])
    ):
        return dict(result, why="clock")
    pos = a["positions"][window].astype(float) * row["attack_dir"]
    vis = a["visibility"][window]
    sources = a["sources"][window]
    if not np.isfinite(pos).all() or not (vis > 0).all():
        return dict(result, why="incomplete")
    if not (sources == sources[0]).all() or not (sources[0] > 0).all():
        return dict(result, why="position_source")
    b = a["ball_xyz"][window].astype(float)
    b[:, :2] *= row["attack_dir"]
    bs = a["ball_source"][window]
    if not (bs[0] and (bs == bs[0]).all() and np.isfinite(b[:, :2]).all() and np.isfinite(b[-1, 2])):
        return dict(result, why="ball")
    duration = dt.sum() / 1000
    if np.any(np.linalg.norm(pos[-1] - pos[0], axis=1) > 12 * duration):
        return dict(result, why="jump")
    options, context = scene(
        pos[-1], pos[0], duration, passer, mates, defence, a["roles"][t] == 2, b[-1], b[0]
    )
    seen = vis[-1] == VISIBLE
    on_camera = (vis[:, mates] == VISIBLE).all(axis=0)
    speed = options[:, MATES.index("run")]
    return dict(
        result,
        why="ok",
        frame=int(a["frame_num"][t]),
        mates=shirts[mates].tolist(),
        seen=seen[mates].tolist(),
        sender_seen=bool(seen[passer]),
        coverage=int(seen.sum()),
        candidates=options.tobytes(),
        analytic=context.tobytes(),
        moving=int(((speed >= 2) & on_camera).sum()),
        direct_runs=int(((speed >= 5) & on_camera).sum()),
    )


def batches(iterator):
    for batch in iterator:
        results = []
        for row in batch.to_pylist():
            a = unpack(row)
            for lead in LEADS:
                results.append(snapshot(row, row["passer"], lead, a))
        yield pa.RecordBatch.from_pylist(results, schema=SCHEMA)


def extract(smoke=False):
    from pyspark.sql import functions as F
    from pyspark.sql.pandas.types import from_arrow_schema

    out = root()
    tag = os.getenv("FEATURE_TABLE", "pass_smoke" if smoke else "pass_features")
    files = [
        str(out / f"parquet/labels_{split}.parquet")
        for split in (["valid"] if smoke else ["train", "valid", "test"])
    ]
    conf = {
        "spark.sql.files.maxPartitionBytes": "256m",
        "spark.python.use.daemon": os.getenv("PASS_DAEMON", "false"),
        "spark.network.timeout": "300s",
        "spark.python.worker.reuse": "true",
    }
    with session(tag, **conf) as spark:
        stage(spark, "prefix geometry")
        labels = spark.read.parquet(*files).select(
            "sample_id", F.col("passer").cast("int").alias("passer")
        )
        frame = (
            spark.read.parquet(str(clips_path())).where(REGULATION).where("action IN ('PASS','CROSS')")
        )
        if smoke:
            frame = frame.where("game_id = '3841'")
        joined = frame.join(F.broadcast(labels), "sample_id")
        if smoke:
            joined = joined.coalesce(1)
        table = joined.mapInArrow(batches, from_arrow_schema(SCHEMA))
        record_plan(table, tag + "_plan")
        table.write.mode("errorifexists").parquet(str(out / "parquet" / tag))


def arrow_reference(split):
    """Memory-bounded reference for the exact same Arrow kernel as Spark."""
    import pyarrow.parquet as pq

    from v2_engine.pass_labels import games

    start = time.monotonic()
    output = root() / "parquet" / "arrow_reference"
    output.mkdir(exist_ok=True)
    data = pq.read_table(root() / f"parquet/labels_{split}.parquet", columns=["sample_id", "passer"])
    known = dict(zip(data["sample_id"].to_pylist(), data["passer"].to_pylist()))
    path = output / f"{split}.parquet"
    with pq.ParquetWriter(path.with_suffix(".tmp"), SCHEMA, compression="zstd") as writer:
        for game, rows in games(split):
            results = []
            for row in rows:
                if row["sample_id"] not in known:
                    continue
                a = unpack(row)
                for lead in LEADS:
                    results.append(snapshot(row, known[row["sample_id"]], lead, a))
            writer.write_table(pa.Table.from_pylist(results, schema=SCHEMA))
            print(game, len(results), round(time.monotonic() - start, 1), flush=True)
    assert pq.read_metadata(path.with_suffix(".tmp")).num_rows == 2 * len(known)
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    import sys

    if "--reference" in sys.argv:
        for name in sys.argv[2:]:
            arrow_reference(name)
    else:
        extract("--smoke" in sys.argv)
