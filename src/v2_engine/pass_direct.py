"""Direct pass outcome A and nested receiver designs, all at a single cutoff."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.v2_pass_direct_design import CONTEXT, GROUPS, RECEIVER
from scripts.v2_pass_direct_design import designs as designs
from scripts.v2_pass_direct_design import save as save
from v2_engine.action_lab import checksum, root
from v2_engine.pass_features import MATES, SITUATION
from v2_engine.pass_panel import model_panel
from v2_engine.pass_seven import ADDED, extend

ALL_CANDIDATES = MATES + ADDED
CHOICE_COLS = [ALL_CANDIDATES.index(n) for n in RECEIVER]
SCENE_COLS = [SITUATION.index(n) for n in CONTEXT]
FOLDS = ["train", "valid", "test", "final"]


def out():
    p = Path(os.environ["ADD"]).resolve()
    if p == root().resolve():
        raise ValueError("ADD must point to a separate run")
    for name in ("private", "scratch", "derived", "checks", "models", "logs", "figures", "replay"):
        (p / name).mkdir(parents=True, exist_ok=True)
    return p


def csv(frame, name):
    frame.to_csv(
        out() / "derived" / (name + ".csv"), index=False, encoding="utf-8-sig", float_format="%.10g"
    )


def classify(df):
    # The CH event itself identifies a contest, even when no team is attributed.
    contest = df.end_kind.eq("OTB") & df.end_code.eq("CH") & df.dt_ms.between(100, 5000)
    valid_contest = contest & df.reason.isin(["challenge", "unclear_first_event"])
    label = np.select(
        [valid_contest, df.outcome.eq("own"), df.outcome.eq("opponent"), df.outcome.eq("out")],
        ["contest", "own", "opponent", "out"],
        default="unknown",
    )
    return label


def panel(*, initial=False):
    resolved = None if initial else pd.read_parquet(out() / "private/short_results.parquet")
    return resolve_panel(model_panel(6), resolved)


def resolve_panel(t, short_results=None):
    """Reconstruct the exact training cohorts without writing to a previous run."""
    assert t.action.eq("PASS").all() and t.sample_id.is_unique
    assert t.groupby("game_id").fold.nunique().max() == 1
    a = t[t.why.eq("ok")].copy().reset_index(drop=True)
    assert (a.frame == a.release - 6).all()
    assert not a.duplicated(["game_id", "period", "release"]).any()
    assert a.sample_id.is_monotonic_increasing
    a["direct"] = classify(a)
    a["short_added"] = False
    if short_results is not None:
        resolved = short_results.set_index("sample_id", verify_integrity=True)
        assert set(resolved.index) == set(a.loc[a.reason.eq("too_soon"), "sample_id"])
        accepted = resolved[resolved.reason.isin(["opponent", "own", "out", "contest"])]
        for i in a.index[a.sample_id.isin(accepted.index)]:
            result = accepted.loc[a.at[i, "sample_id"]]
            assert a.at[i, "direct"] == "unknown"
            a.loc[i, ["short_added", "direct", "end"]] = [True, result.reason, result.end]
            if result.reason == "own":
                shirt = int(result.receiver)
                assert shirt != a.at[i, "passer"]
                a.at[i, "receiver"] = shirt
                a.at[i, "receiver_ix"] = list(a.at[i, "mates"]).index(shirt)
                a.at[i, "use_receiver"] = True
                a.at[i, "receiver_visible"] = bool(a.at[i, "seen"][a.at[i, "receiver_ix"]])
    a["known"] = a.direct.ne("unknown")
    a["fail"] = a.direct.isin(["opponent", "out", "contest"])
    a["recovered_ch"] = a.direct.eq("contest") & a.reason.eq("unclear_first_event")
    assert (a.fail | a.direct.eq("own")).equals(a.known)
    assert not (a.use_receiver & a.direct.ne("own")).any()
    return a


def context(frame):
    raw = np.frombuffer(b"".join(frame.analytic), "<f4").reshape(-1, len(SITUATION))
    return np.ascontiguousarray(raw[:, SCENE_COLS])


def choices(frame, source):
    path = out() / "scratch/choice" / (source + ".npz")
    with np.load(path, allow_pickle=False) as z:
        assert np.array_equal(frame.sample_id.to_numpy(), z["ids"])
        observed = {s: z[s] for s in ("people", "ball", "times")}
    raw = np.frombuffer(b"".join(frame.candidates), "<f4").reshape(-1, 10, len(MATES))
    return np.ascontiguousarray(extend(raw, observed)[..., CHOICE_COLS])


def prepare():
    a = panel()
    rows = []
    for split in FOLDS + ["all"]:
        g = a if split == "all" else a[a.fold.eq(split)]
        s = g.direct.value_counts().to_dict()
        rows.append(
            dict(
                fold=split,
                games=g.game_id.nunique(),
                input=len(g),
                observed=int(g.known.sum()),
                own=s["own"],
                opponent=s["opponent"],
                out=s["out"],
                contest=s["contest"],
                contest_no_team=int(g.recovered_ch.sum()),
                failure=int(g.fail.sum()),
                short_added=int(g.short_added.sum()),
                unknown=s["unknown"],
                receiver=int(g.use_receiver.sum()),
                stitched_receiver=int((g.stitched & g.use_receiver).sum()),
                stitched_label=int((g.stitched & g.known).sum()),
                own_not_ranked=int((g.direct.eq("own") & ~g.use_receiver).sum()),
            )
        )
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    assert rows[-1]["input"] == 48096 and rows[-1]["failure"] == 6501 and rows[-1]["receiver"] == 39256
    csv(pd.DataFrame(rows), "cohorts")
    csv(
        model_panel(6).groupby(["why", "fold"]).size().unstack(fill_value=0).reset_index(),
        "input_checks",
    )
    csv(
        a[~a.known].groupby(["reason", "fold"]).size().unstack(fill_value=0).reset_index(),
        "uncertain_counts",
    )
    selection = a[a.use_receiver]
    x = choices(selection, "observations")
    f = a[a.known]
    train = {}
    for task, inputs, frame, target, names in [
        ("receiver", x, selection, selection.receiver_ix, RECEIVER),
        ("failure", context(f), f, f.fail, CONTEXT),
    ]:
        mask = frame.fold.eq("train").to_numpy()
        assert np.isfinite(inputs).all() and frame[mask].game_id.nunique() == 44
        assert np.all(np.isfinite(target))
        dest = out() / "private" / (task + ".npz")
        np.savez_compressed(
            dest, x=inputs[mask], y=target.to_numpy(np.int32)[mask], names=np.asarray(names)
        )
        train[task] = {"n": int(mask.sum()), "sha256": checksum(dest), "names": names}
    hold = a[~a.fold.eq("train")]
    cx = choices(hold, "holdout")
    assert np.array_equal(cx[hold.use_receiver.to_numpy()], x[selection.fold.ne("train").to_numpy()])
    np.savez_compressed(
        out() / "private" / "inference.npz",
        receiver=cx,
        failure=context(hold),
        ids=hold.sample_id.to_numpy(dtype="U30"),
    )
    save(
        out() / "checks" / "prepare.json",
        {
            "cohorts": rows,
            "train": train,
            "panel": checksum(root() / "parquet/panel_6.parquet"),
            "identical_inputs_in_intersection": True,
            "history": 10,
            "lead": 6,
            "feature_groups": GROUPS,
        },
    )


if __name__ == "__main__":
    prepare()
