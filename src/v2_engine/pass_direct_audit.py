"""Inspect the first recorded event, including cases where intervening frames are missing.

Reading a later event does not restore an unobserved interval. Treat the latter
as a sensitivity check only. No model scores are used to create labels.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter

import pandas as pd
import pyarrow.dataset as ds

from v2_engine import pass_direct as d
from v2_engine.action_lab import root


def trace(part, ledger):
    # Multiple clips can contain part or all of an on-ball span.
    spans = sorted(
        set(
            (r.first, r.last, r.kind, r.event if pd.notna(r.event) else -1, r.team, r.player, r.code)
            for r in ledger.itertuples(index=False)
        )
    )
    starts = [v[0] for v in spans]
    cursor = 0
    active = []
    sides = set(part.team_id)
    assert len(sides) == 2
    for r in part.sort_values("release").itertuples(index=False):
        f = int(r.release)
        limit = bisect_right(starts, f)
        active = [v for v in active if v[1] >= f] + [v for v in spans[cursor:limit] if v[1] >= f]
        cursor = limit
        original = {v[2:6] for v in active}
        assert len(original) == 1 and next(iter(original))[2] == r.team_id
        current = next(iter(original))
        g = None
        next_events = set()
        for i in range(cursor, len(spans)):
            span = spans[i]
            if g is not None and span[0] > g:
                break
            if span[2:6] != current:
                g = span[0]
                next_events.add(span[2:])
        if len(next_events) != 1:
            yield (r.sample_id, "ambiguous", None, None, None, None)
            continue
        kind, event, other, actor, code = next(iter(next_events))
        if kind == "OUT":
            category = "out"
        elif kind == "OTB" and code == "CH":
            category = "contest"
        elif kind == "OTB" and other in sides:
            if other != r.team_id:
                category = "opponent"
            elif actor and actor == r.passer_id:
                category = "same_actor"
            else:
                category = "own"
        else:
            category = "unclear"
        if pd.notna(r.end) and not r.short_added:
            assert int(r.end) == g and kind == r.end_kind and code == r.end_code, (
                r.sample_id,
                g,
                r.end,
                kind,
                r.end_kind,
                code,
                r.end_code,
            )
        yield (r.sample_id, category, g - f, kind, code, other)


def main():
    a = d.panel()
    records = (
        ds.dataset(root() / "parquet/onball", format="parquet")
        .to_table(
            columns=["game_id", "period", "first", "last", "kind", "event", "team", "player", "code"],
            use_threads=False,
        )
        .to_pandas()
    )
    ledger = records.groupby(["game_id", "period"])
    results = []
    for key, group in a.groupby(["game_id", "period"]):
        results.extend(trace(group, ledger.get_group(key)))
    m = a.merge(
        pd.DataFrame(
            results,
            columns=["sample_id", "seen_next", "frames_later", "kind_next", "code_next", "team_next"],
        ),
        on="sample_id",
        validate="1:1",
    )
    assert len(m) == len(a)
    assert m.loc[m.known, "direct"].eq(m.loc[m.known, "seen_next"]).all()
    contest = m[m.recovered_ch]
    assert (
        len(contest) == 108
        and contest.team_next.eq("").all()
        and contest.kind_next.eq("OTB").all()
        and contest.code_next.eq("CH").all()
    )
    assert contest.dt_ms.between(100, 5000).all()
    m["adverse"] = m.seen_next.isin(["opponent", "contest", "out"])
    rows = []
    for fold in d.FOLDS + ["all"]:
        g = m if fold == "all" else m[m.fold.eq(fold)]
        for reason, subset in g[~g.known].groupby("reason"):
            counts = Counter(subset.seen_next)
            rows.append(
                dict(
                    fold=fold,
                    reason=reason,
                    n=len(subset),
                    **{
                        k: counts[k]
                        for k in [
                            "own",
                            "same_actor",
                            "opponent",
                            "out",
                            "contest",
                            "unclear",
                            "ambiguous",
                        ]
                    },
                    adverse=int(subset.adverse.sum()),
                    median_frames=float(subset.frames_later.median()),
                )
            )
    table = pd.DataFrame(rows)
    d.csv(table, "next_recorded_event")
    d.csv(
        m.loc[~m.known]
        .groupby(["reason", "kind_next", "code_next"], dropna=False)
        .size()
        .reset_index(name="n"),
        "unknown_event_codes",
    )
    d.csv(
        m[m.direct.eq("contest")]
        .groupby(["fold", "recovered_ch"])
        .agg(n=("sample_id", "size"), min_ms=("dt_ms", "min"), max_ms=("dt_ms", "max"))
        .reset_index(),
        "contests",
    )
    m.loc[
        ~m.known | m.recovered_ch,
        [
            "sample_id",
            "game_id",
            "period",
            "fold",
            "release",
            "direct",
            "reason",
            "frames_later",
            "seen_next",
            "kind_next",
            "code_next",
            "team_next",
        ],
    ].to_csv(d.out() / "private" / "unresolved.csv", index=False)
    summary = {}
    for fold in d.FOLDS + ["all"]:
        g = m if fold == "all" else m[m.fold.eq(fold)]
        missed = g[~g.known]
        summary[fold] = {
            "observed_failures": int(g.fail.sum()),
            "with_result": int(g.known.sum()),
            "unresolved": len(missed),
            "unresolved_later_adverse": int(missed.adverse.sum()),
            "counted_no_team_ch": int(g.recovered_ch.sum()),
            "observed_rate": float(g.fail.sum() / g.known.sum()),
            "lower_all_inputs": float(g.fail.mean()),
            "upper_all_inputs": float((g.fail.sum() + len(missed)) / len(g)),
        }
    d.save(
        d.out() / "checks" / "evidence.json",
        dict(
            reconciled=int(m.known.sum()),
            independent_ledger_rows=len(records),
            folds=summary,
            diagnostic_only="A subsequent recorded event need not be the immediate result across an unobserved gap.",
        ),
    )
    print(table.query("fold=='all'").to_string(index=False))
    print(summary["all"])


if __name__ == "__main__":
    main()
