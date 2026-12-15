"""Do adjacent-frame events have a plausible, observable touch? No label imputation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from v2_engine import pass_direct as d
from v2_engine.action_lab import clips_path
from v2_engine.core import direct_speed
from v2_engine.pass_rolling import HEIGHT, MARGIN, RADIUS
from v2_lakehouse.compact import VISIBLE, unpack


def verify(row, r):
    # Preserve the existing direct-flight continuity check and near-ball thresholds.
    a = unpack(row)
    i = row["anchor"]
    j = i + int(r.frames)
    assert a["frame_num"][i] == r.release and a["frame_num"][j] == r.end
    if not (r.direct_clock and r.distinct_id and r.duration_ms > 0):
        return "no_continuity"
    if direct_speed(a["ball_xyz"], a["video_ms"], a["ball_source"], i, j) is None:
        return "unreliable_ball"
    ball = a["ball_xyz"][j]
    if r.tag == "OUT":
        return "out" if (abs(ball[0]) >= 52.5 or abs(ball[1]) >= 34) else "no_exit"
    if r.tag != "OTB" or not (r.opponent or r.own) or r.same_actor or not r.who:
        return "unclear"
    if ball[2] > HEIGHT:
        return "high_ball"
    home = (row["team_side"] == "home") == r.own
    team = np.arange(11) if home else np.arange(11, 22)
    dist = np.linalg.norm(a["positions"][j, team] - ball[:2], axis=1)
    order = np.argsort(dist)
    n = team[order[0]]
    if not (dist[order[0]] <= RADIUS and a["visibility"][j, n] == VISIBLE):
        return "no_visible_contact"
    if r.code == "CH":
        return "contest"
    if r.opponent:
        return "opponent"
    numbers = row["home_jerseys"] + row["away_jerseys"]
    shirt = int(numbers[n])
    if shirt == r.passer or dist[order[1]] - dist[order[0]] < MARGIN:
        return "unclear_identity"
    assert shirt == r.own_number
    return "own"


def main():
    evidence = pd.read_parquet(d.out() / "private/recovery_evidence.parquet")
    assert not evidence.loc[evidence.reason.isin(["gap", "timeout"]), "direct_clock"].any()
    short = evidence[evidence.reason.eq("too_soon")]
    lookup = {r.sample_id: r for r in short.itertuples()}
    reader = ds.dataset(clips_path(), format="parquet").scanner(
        filter=ds.field("sample_id").isin(list(lookup)),
        batch_size=64,
        use_threads=False,
        batch_readahead=1,
        fragment_readahead=1,
    )
    output = []
    for chunk in reader.to_batches():
        for row in chunk.to_pylist():
            r = lookup.pop(row["sample_id"])
            why = verify(row, r)
            output.append(
                dict(
                    sample_id=r.sample_id,
                    fold=r.fold,
                    reason=why,
                    end=r.end,
                    receiver=r.own_number if why == "own" else -1,
                )
            )
    assert not lookup
    results = pd.DataFrame(output).sort_values("sample_id")
    results.to_parquet(d.out() / "private/short_results.parquet", index=False)
    summary = results.groupby(["reason", "fold"]).size().unstack(fill_value=0).reset_index()
    summary["all"] = summary[d.FOLDS].sum(axis=1)
    print(summary.to_string(index=False))
    print(results[results.reason.eq("own")].to_string(index=False))
    d.csv(summary, "short_checks")
    d.csv(
        evidence.groupby(["reason", "direct_clock"])
        .agg(
            n=("frames", "size"),
            min_gap=("max_gap", "min"),
            median_gap=("max_gap", "median"),
            max_gap=("max_gap", "max"),
        )
        .reset_index(),
        "recovery_clocks",
    )


if __name__ == "__main__":
    main()
