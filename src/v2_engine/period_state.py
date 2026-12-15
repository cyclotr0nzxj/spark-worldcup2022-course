"""One Spark GroupState per (match, half). Keep only the accepted half in progress."""

from __future__ import annotations

import hashlib
import json

import pandas as pd
import pyarrow as pa

from v2_engine.contact import HEADER
from v2_engine.match_updates import current
from v2_engine.phase import timeline_minutes
from v2_engine.possession import timeline

STEP_MS = 180000
HALF_MS = 2700000
TICKS = HALF_MS // STEP_MS
PERIOD_BATCHES = TICKS + 1
CLOCK = "__clock__"
EXPIRED = "__expired__"
IDENTITY = ["split", "sample_id", "match_ms", "position_ms", "available_ms"]
OUTPUT = """
game_id string, period int, wave int, closed boolean,
added int, seen int, delayed int, state_bytes long, input_digest string,
snapshot string, closed_minutes binary
"""


def ready_time(row):
    clock = row["match_ms"] - (row["period"] - 1) * HALF_MS
    if clock < 0:
        raise ValueError("Inconsistent period clock")
    return clock + max(0, row["available_ms"] - row["position_ms"])


def wave_of(row):
    if row["period"] not in (1, 2):
        raise ValueError("Only the two regular halves can be replayed")
    return (row["period"] - 1) * PERIOD_BATCHES + min(TICKS, ready_time(row) // STEP_MS)


def digest(rows):
    """Match accepted IDs and media clocks without collecting trajectories on the driver."""
    keys = sorted(tuple(r[k] for k in IDENTITY) for r in rows)
    return hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()


def encode(table):
    stream = pa.BufferOutputStream()
    options = pa.ipc.IpcWriteOptions(compression="zstd")
    with pa.ipc.new_stream(stream, table.schema, options=options) as writer:
        writer.write_table(table)
    return stream.getvalue().to_pybytes()


def decode(packet):
    return pa.ipc.open_stream(bytes(packet)).read_all()


def update_half(key, frames, state, *, references):
    """The file clock advances even without touches. Late arrivals revise earlier bins."""
    game, period = str(key[0]), int(key[1])
    incoming = pd.concat(frames, ignore_index=True)
    marker = incoming.split.eq(CLOCK)
    if marker.sum() != 1 or incoming.wave.nunique() != 1:
        raise ValueError("Expected one clock tick for this half")
    clock = incoming.loc[marker].iloc[0]
    wave = int(clock.wave)
    tick = wave - (period - 1) * PERIOD_BATCHES
    prior, packet = state.get if state.exists else (-1, None)
    if not 0 <= tick <= TICKS or tick != prior + 1:
        raise ValueError("Out-of-order or missing half clock")
    data = incoming.loc[~marker]
    if data.split.eq(EXPIRED).any():
        raise ValueError("An expired control record reached the reducer")
    new = pa.Table.from_pandas(data, schema=HEADER, preserve_index=False).to_pylist()
    delayed = 0
    for row, ready in zip(new, data.ready_ms):
        due = wave_of(row)
        if ready_time(row) != ready or due > wave:
            raise ValueError("Clip received before the last source frame was available")
        delayed += int(due < wave)
    evidence = decode(packet).to_pylist() if packet else []
    evidence.extend(new)
    if len(evidence) != len({(r["split"], r["sample_id"]) for r in evidence}):
        raise ValueError("Duplicate reached the match state")

    closed = tick == TICKS
    limit = min(45, 3 * (tick + 1))
    teams = (clock.home, clock.away)
    if evidence:
        # The same timeline produces both the observable fraction and the minute ledger.
        tracked = timeline(evidence)
        minutes = timeline_minutes(tracked)
        reference = references.get(game, references["tournament"])
        sides, support = current(tracked, minutes, teams, limit, reference)
    else:
        if closed:
            raise ValueError("Cannot close an unobserved half")
        support = 0.0
        sides = {
            team: {
                "bars": [[None, None]] * (limit // 3),
                "phases": [-1] * (limit // 15),
                "goals": [],
            }
            for team in teams
        }
    if closed:
        final = encode(pa.Table.from_pandas(minutes, preserve_index=False))
        state.remove()
        size = 0
    else:
        final = None
        packed = encode(pa.Table.from_pylist(evidence, schema=HEADER))
        state.update((tick, packed))
        size = len(packed)
    yield pd.DataFrame(
        [
            {
                "game_id": game,
                "period": period,
                "wave": wave,
                "closed": closed,
                "added": len(new),
                "seen": len(evidence),
                "delayed": delayed,
                "state_bytes": size,
                "input_digest": digest(new),
                "snapshot": json.dumps(
                    {"support": support, "sides": sides},
                    allow_nan=False,
                    separators=(",", ":"),
                ),
                "closed_minutes": final,
            }
        ]
    )
