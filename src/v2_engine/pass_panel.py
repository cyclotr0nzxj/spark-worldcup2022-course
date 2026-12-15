"""Join cleaned release labels to the corresponding continuous pre-pass observations."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from v2_engine.action_lab import root
from v2_engine.pass_labels import SPLITS


def write_csv(table, name):
    table.to_csv(
        root() / "derived" / (name + ".csv"), index=False, float_format="%.9g", encoding="utf-8-sig"
    )


def labels():
    table = pd.concat(
        [pd.read_parquet(root() / f"parquet/labels_{s}.parquet") for s in SPLITS], ignore_index=True
    )
    assert table.sample_id.is_unique
    assert table.groupby("game_id").fold.nunique().eq(1).all()
    assert table.groupby("fold").game_id.nunique().to_dict() == {
        "train": 44,
        "valid": 9,
        "test": 10,
        "final": 1,
    }
    # Ambiguous anchors exist even for separate event IDs. Never count either
    # member of these groups as an independently observed physical release.
    repeated = table.release.notna() & table.duplicated(
        ["game_id", "period", "release"], keep=False
    )
    write_csv(table[repeated], "duplicate_releases")
    table.loc[repeated, ["outcome", "reason", "direction"]] = ["unknown", "duplicate_release", None]
    table["duplicate_release"] = repeated
    table["stitched"] = table.cross_clip.eq(True)
    table["confirmed"] = table.passer_support.eq("confirmed") & table.receiver_support.eq(
        "confirmed"
    )
    return table


def attach(records, features):
    merged = records.merge(features, on="sample_id", how="left", validate="1:1").sort_values(
        "sample_id"
    )
    assert len(records) == len(features) and merged.why.notna().all()
    merged.loc[merged.duplicate_release, "why"] = "duplicate_release"
    ok = merged.why.eq("ok")
    assert np.all(merged.loc[ok, "frame"] == merged.loc[ok, "release"] - merged.loc[ok, "lead"])
    idx = []
    visible = []
    for r in merged.itertuples():
        if r.why == "ok" and r.outcome == "own" and np.isfinite(r.receiver):
            options = list(r.mates)
            if int(r.receiver) in options:
                j = options.index(int(r.receiver))
                idx.append(j)
                visible.append(bool(r.seen[j]))
                continue
        idx.append(-1)
        visible.append(False)
    merged["receiver_ix"] = idx
    merged["receiver_visible"] = visible
    # A physical release may occur only once per fold and task.
    keys = ["game_id", "period", "release"]
    assert not merged.loc[ok].duplicated(keys).any()
    merged["use_receiver"] = merged.receiver_ix.ge(0)
    return merged.reset_index(drop=True)


def model_panel(lead):
    return pd.read_parquet(root() / "parquet" / f"panel_{lead}.parquet")


def package():
    """The final experiment uses the last observed frame six frames before release."""
    out = root()
    rec = labels()
    write_csv(rec, "labels")
    features = pd.read_parquet(
        out / "parquet" / os.getenv("FEATURE_TABLE", "pass_features"),
        filters=[("lead", "=", 6)],
    )
    joined = attach(rec, features)
    df = joined[joined.action.eq("PASS")].reset_index(drop=True)
    assert len(df) == 51_519 and df.why.eq("ok").sum() == 48_096
    df.to_parquet(out / "parquet/panel_6.parquet", index=False)
    write_csv(df.drop(columns=["analytic", "candidates", "mates", "seen"]), "eligibility")
    print(df.assign(usable=df.why.eq("ok")).groupby("fold").usable.agg(["size", "sum"]))


if __name__ == "__main__":
    package()
