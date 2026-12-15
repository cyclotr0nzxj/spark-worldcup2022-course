"""Verify the broadcast frame sequence by decoding the encoded film locally."""

from __future__ import annotations

import csv
import json
import subprocess
from functools import lru_cache

import numpy as np
from PIL import Image

from v2_dashboard.pass_direct_film import (
    FIRST,
    FPS,
    LAST,
    LEFT,
    MOVIE,
    PH,
    PW,
    TOP,
    H,
    W,
)
from v2_dashboard.pass_video import broadcast, probe
from v2_engine.action_lab import checksum
from v2_engine.pass_direct import out, save


def main():
    dest = out()
    movie = dest / "replay" / MOVIE
    info = probe(movie)
    assert info["width"] == W and info["height"] == H and info["r_frame_rate"] == f"{FPS}/1"
    assert int(info["nb_frames"]) == 1200 and float(info["duration"]) == 40
    film = json.loads((dest / "checks/film.json").read_text())
    assert film["left"][2:] == film["right"][2:] == [PW, PH] and film["sha256"] == checksum(movie)
    labels = json.loads((dest / "checks/final_five.json").read_text())
    clock = []
    with (dest / "derived/video_timeline.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            i, j = int(row["first_output"]), int(row["last_output"])
            f = int(row["source"])
            assert i == len(clock) and j >= i
            cutoff = next((r for r in reversed(labels) if r["frame"] <= f), None)
            if row["mode"] == "original":
                assert i == j and i >= 831 and row["prediction_frame"] == ""
            else:
                assert i < 831
                if cutoff:
                    assert int(row["prediction_frame"]) == cutoff["frame"] == cutoff["release"] - 6
                    assert sum(cutoff["tenths"]) == 1000
            clock.extend([f] * (j - i + 1))
    assert len(clock) == 1200 and clock[831:] == list(range(FIRST, LAST + 1))
    assert sorted(set(clock[:831])) == clock[831:] and np.all(np.diff(clock[:831]) >= 0)
    source = broadcast()

    @lru_cache(5)
    def sample(f):
        image = Image.fromarray(source[f - FIRST]).resize((PW, PH), Image.Resampling.LANCZOS)
        return np.array(image, dtype=np.int16)[::4, ::4].copy()

    args = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-threads",
        "2",
        "-i",
        str(movie),
        "-an",
        "-filter_threads",
        "1",
        "-vf",
        f"crop={PW}:{PH}:{LEFT}:{TOP},scale=in_color_matrix=bt709:out_range=full,format=rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    maes = []
    adjacent = []
    source_mismatches = []
    with subprocess.Popen(args, stdout=subprocess.PIPE) as ff:
        for i, f in enumerate(clock):
            buffer = ff.stdout.read(PW * PH * 3)
            assert len(buffer) == PW * PH * 3
            actual = np.frombuffer(buffer, np.uint8).reshape(PH, PW, 3)[::4, ::4]
            error = float(np.abs(actual - sample(f)).mean())
            maes.append(error)
            if FIRST < f < LAST:
                other = min(float(np.abs(actual - sample(f + k)).mean()) for k in (-1, 1))
                if other + 0.05 < error:
                    (adjacent if i >= 831 else source_mismatches).append(i)
        assert not ff.stdout.read(1) and ff.wait() == 0
    result = dict(
        frames_verified=len(clock),
        analysis=831,
        original=len(clock[831:]),
        original_speed_start_s=831 / FPS,
        adjacent_closer=adjacent,
        analysis_adjacent_closer=source_mismatches,
        original_max_mae=max(maes[831:]),
        analysis_max_mae=max(maes[:831]),
        mean_mae=float(np.mean(maes)),
        equal_panels=True,
        source_view="left",
        sha256=film["sha256"],
    )
    save(dest / "checks/movie_check.json", result)
    print(result)
    assert max(maes) < 8 and not adjacent and not source_mismatches


if __name__ == "__main__":
    main()
