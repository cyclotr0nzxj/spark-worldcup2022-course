"""Reconstruct the two ten-frame matrices from ordinary PASS rows only.

Use --check on an existing authorised run. Without that flag this refuses to
overwrite arrays. Optional --tactics regenerates default-coordinate replay
context and the two tactical groups without any earlier study or fitted model.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from v2_engine import pass_direct as d
from v2_engine.action_lab import clips_path, root
from v2_engine.pass_replay import CLIPS, prepare
from v2_engine.pass_tactical_check import recheck_attack, review_sample, routes


def reconstruct(a, check):
    table = a[a.use_receiver | a.fold.ne("train")].reset_index(drop=True)
    n = len(table)
    directory = d.out() / "scratch/choice"
    directory.mkdir(exist_ok=True)
    indices = {
        r.sample_id: (i, int(r.passer), int(r.frame), r.mates)
        for i, r in enumerate(table.itertuples(index=False))
    }
    people = np.empty((n, 10, 22, 2), dtype="<f4")
    balls = np.empty((n, 10, 3), dtype="<f4")
    ticks = np.empty((n, 10), dtype="<f4")
    fields = [
        "sample_id",
        "team_side",
        "frame_num",
        "video_ms",
        "positions",
        "ball_xyz",
        "attack_dir",
        "anchor",
        "home_jerseys",
        "away_jerseys",
    ]
    reader = ds.dataset(clips_path(), format="parquet").scanner(
        columns=fields,
        filter=ds.field("action") == "PASS",
        batch_size=64,
        use_threads=False,
        batch_readahead=1,
        fragment_readahead=1,
    )
    for batch in reader.to_batches():
        for row in batch.to_pylist():
            meta = indices.pop(row["sample_id"], None)
            if meta is None:
                continue
            i, shirt, cutoff, mates = meta
            home = row["team_side"] == "home"
            team = np.arange(11) + 11 * int(not home)
            other = np.arange(11) + 11 * int(home)
            shirts = np.array(row["home_jerseys"] + row["away_jerseys"], int)
            actor = team[shirts[team] == shirt].item()
            own = team[team != actor]
            assert np.array_equal(shirts[own], mates)
            order = np.r_[actor, own, other]
            t = row["anchor"] - 6
            assert t >= 9
            window = slice(t - 9, t + 1)
            frames = np.frombuffer(row["frame_num"], "<i8")[window]
            assert frames[-1] == cutoff and (np.diff(frames) == 1).all()
            clock = np.frombuffer(row["video_ms"], "<f8")[window]
            ticks[i] = (clock - clock[-1]) / 1000
            sign = row["attack_dir"]
            people[i] = (
                np.frombuffer(row["positions"], "<f4").reshape(-1, 22, 2)[window][:, order] * sign
            )
            balls[i] = np.frombuffer(row["ball_xyz"], "<f4").reshape(-1, 3)[window]
            balls[i, :, :2] *= sign
    assert not indices
    receipt = {}
    for name, mask in [
        ("observations", table.use_receiver.to_numpy()),
        ("holdout", table.fold.ne("train").to_numpy()),
    ]:
        file = directory / (name + ".npz")
        arrays = {
            "ids": table.sample_id.to_numpy(dtype="U24")[mask],
            "people": people[mask],
            "ball": balls[mask],
            "times": ticks[mask],
        }
        if check:
            with np.load(file, allow_pickle=False) as previous:
                assert all(np.array_equal(previous[name], value) for name, value in arrays.items())
        else:
            if file.exists():
                raise FileExistsError(file)
            np.savez(file, **arrays)
        receipt[name] = int(mask.sum())
        print(name, receipt[name], flush=True)
    d.save(
        d.out() / "checks/default_coordinates.json",
        dict(compared_to_existing=check, unique_samples=n, counts=receipt, lead=6, history=10),
    )


def play(a):
    dest = root()
    if any(
        (dest / p).exists()
        for p in (
            "parquet/attack.parquet",
            "checks/reviewed_attack.json",
            "derived/five_passes.csv",
            "derived/retrospective_breaks.csv",
        )
    ):
        raise FileExistsError("Use a new RUN_ID for replay reconstruction")
    prepare()
    actions = a.set_index("sample_id").loc[CLIPS[:5], ["release", "end", "passer", "receiver"]]
    actions.index.name = "sample"
    actions.astype(int).to_csv(dest / "derived/five_passes.csv")
    recheck_attack()
    rows = a[a.use_receiver].set_index("sample_id")
    plan = routes(rows)
    needed = sorted({name for chain in plan.values() for name in chain})
    neighbors = {
        row["sample_id"]: row
        for row in pq.read_table(
            clips_path(), filters=[("sample_id", "in", needed)], use_threads=False
        ).to_pylist()
    }
    lookup = {r.Index: r for r in rows.itertuples()}
    results = []
    for file in sorted(clips_path().glob("*.parquet")):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=64, use_threads=False):
            for row in batch.to_pylist():
                sample = row["sample_id"]
                r = lookup.pop(sample, None)
                if r is None:
                    continue
                rec = review_sample(row, r, plan, neighbors)
                results.append(
                    {
                        "sample_id": sample,
                        "reason": rec["reason"],
                        "mode": rec.get("mode"),
                        "last": rec.get("last"),
                    }
                )
    assert not lookup
    frame = pd.DataFrame(results)
    frame.to_csv(dest / "derived/retrospective_breaks.csv", index=False)
    print(json.dumps(frame["mode"].value_counts().to_dict()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--tactics", action="store_true")
    options = parser.parse_args()
    a = d.panel()
    if options.tactics:
        play(a)
    else:
        reconstruct(a, options.check)
