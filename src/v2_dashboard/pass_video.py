"""Local decode and frame-level verification of the licensed final clips."""

from __future__ import annotations

import csv
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from v2_engine.action_lab import FINAL, checksum, clips_path, dump, root
from v2_engine.pass_replay import FIRST, LAST
from v2_lakehouse.compact import unpack

RATE = "30000/1001"
WIDTH, HEIGHT = 1920, 1080
LEFT, TOP, VW, VH = 46, 158, 992, 558
# Chosen inside the intervals of shared frames, not at their endpoints.
SOURCES = [
    ("train_021699", 67833, FIRST),
    ("train_021701", 67931, 67954),
    ("train_021703", 68075, 68075),
    ("train_021704", 68128, 68162),
]
SHAPE = (LAST - FIRST + 1, VH, VW, 3)


def probe(path):
    return json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,pix_fmt,width,height,r_frame_rate,duration,nb_frames",
                "-of",
                "json",
                str(path),
            ]
        )
    )["streams"][0]


def frames(path, filters, count):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "2",
        "-i",
        str(path),
        "-an",
        "-filter_threads",
        "1",
        "-vf",
        filters,
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for _ in range(count):
            b = proc.stdout.read(VW * VH * 3)
            if len(b) != VW * VH * 3:
                raise ValueError(f"Short read: {path.name}")
            yield np.frombuffer(b, dtype=np.uint8).reshape(VH, VW, 3)
        if proc.stdout.read(1) or proc.wait() != 0:
            raise ValueError(f"Video length mismatch: {path.name}")


def broadcast(mode="r"):
    return np.memmap(root() / "scratch/broadcast.rgb", np.uint8, mode=mode, shape=SHAPE)


def prepare():
    base = Path(os.environ["GAR_VIDEO_DIR"])
    samples = [s for s, _, _ in SOURCES]
    md = pq.read_table(base / "videos/train/metadata.parquet", filters=[("sample_id", "in", samples)])
    meta = {r["sample_id"]: json.loads(r["sample_payload"])["metadata"] for r in md.to_pylist()}
    clips = pq.read_table(clips_path(), filters=[("sample_id", "in", samples)], use_threads=False)
    tracking = {row["sample_id"]: unpack(row)["frame_num"] for row in clips.to_pylist()}
    image = broadcast("w+")
    comparison = {}
    sources = []
    written = []
    joins = []
    for i, (s, start, switch) in enumerate(SOURCES):
        last = SOURCES[i + 1][2] - 1 if i < len(SOURCES) - 1 else LAST
        path = base / (s + ".mp4")
        assert meta[s]["game_id"] == FINAL and meta[s]["conversion"]["clip"]["start_frame"] == start
        delta = int(tracking[s][0]) - start
        assert delta == int(i == 0) and np.array_equal(
            tracking[s], np.arange(start + delta, start + 144 + delta)
        )
        info = probe(path)
        assert int(info["nb_frames"]) == 144 and info["r_frame_rate"] == RATE
        sources.append(
            {
                "clip": s,
                "start": start,
                "tracking_offset": delta,
                "from": switch,
                "to": last,
                "sha256": checksum(path),
                **info,
            }
        )
        low = {}
        for j, rgb in enumerate(frames(path, f"scale={VW}:{VH}:flags=lanczos", 144)):
            f = start + j
            if switch <= f <= last:
                image[f - FIRST] = rgb
                written.append(f)
            low[f] = rgb[::12, ::12].astype(np.int16)
        if comparison:
            shared = [f for f in low if f in comparison]
            assert shared or switch == max(comparison) + 1
            if len(shared) > 2:

                def difference(shift, current=low, previous=comparison, keys=shared):
                    return float(
                        np.median([np.abs(current[f] - previous[f + shift]).mean() for f in keys[1:-1]])
                    )

                diff = [difference(x) for x in (-1, 0, 1)]
                assert diff[1] < min(diff[0], diff[2]), diff
            else:
                diff = None
            joins.append({"at": switch, "shared": len(shared), "median_mae_left_same_right": diff})
        comparison = low
    image.flush()
    assert written == list(range(FIRST, LAST + 1))
    dump(
        "broadcast",
        {
            "sources": sources,
            "joins": joins,
            "n": len(written),
            "clock": "absolute source frame",
            "view": [LEFT, TOP, VW, VH],
            "audio": "no source audio",
        },
    )
    print(joins, flush=True)


def verify(name):
    """Decode the final encoding, crop the embedded view and compare every image to its source."""
    path = root() / "video" / (name + ".mp4")
    with (root() / "derived" / (name + "_frames.csv")).open(encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp))
    info = probe(path)
    assert info["r_frame_rate"] == RATE and int(info["nb_frames"]) == len(rows)
    assert info["width"] == WIDTH and info["height"] == HEIGHT and info["pix_fmt"] == "yuv420p"
    live = [int(r["source_frame"]) for r in rows if r["phase"] == "live"]
    assert live == list(range(FIRST, LAST + 1))
    data = broadcast()
    mae = []
    nearer = []
    for i, rgb in enumerate(frames(path, f"crop={VW}:{VH}:{LEFT}:{TOP}", len(rows))):
        f = int(rows[i]["source_frame"]) - FIRST
        assert int(rows[i]["output_frame"]) == i and 0 <= f < len(data)
        # A dense regular sample of the full unoccluded video. Compare ±1 frame as controls.
        x = rgb[::5, ::5].astype(np.int16)
        err = float(np.abs(data[f, ::5, ::5] - x).mean())
        mae.append(err)
        if 0 < f < len(data) - 1 and rows[i]["phase"] == "live":
            alt = min(float(np.abs(data[f + j, ::5, ::5] - x).mean()) for j in [-1, 1])
            if alt + 0.05 < err:
                nearer.append(FIRST + f)
    result = {
        "sha256": checksum(path),
        "video": info,
        "live": len(live),
        "verified": len(mae),
        "mean_mae": float(np.mean(mae)),
        "max_mae": max(mae),
        "closer_adjacent_frame": nearer,
    }
    dump(name + "_check", result)
    print(result, flush=True)
    assert max(mae) < 10 and not nearer


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        prepare()
    else:
        for movie in sys.argv[1:]:
            verify(movie)
