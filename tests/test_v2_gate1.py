"""Exercise the Gate 1 contract using made-up IDs only, without starting Spark."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from v2_engine.action_lab import PASS_MODES, RUN_CLASSES, validate_gates
from v2_engine.provenance import source_fingerprint


def test_review_must_match_kernel_samples_and_individual_verdicts(monkeypatch, tmp_path):
    seed = {
        "revision": "tracking-full",
        "split_probed": "valid",
        "clips_probed": 200,
        "velocity_30fps_audit": True,
        "frames": True,
        "world_cup_final_10517": True,
    }
    gate0 = tmp_path / "gate0.json"
    gate0.write_text(json.dumps(seed))
    monkeypatch.setenv("GATE0", str(gate0))
    monkeypatch.setenv("GATES", str(tmp_path))
    fingerprint = source_fingerprint()
    candidates = {kind: [f"test-{kind}-{i}" for i in range(4)] for kind in (*PASS_MODES, *RUN_CLASSES)}
    sample = {"samples": candidates, "source_fingerprint": fingerprint, "velocity_half_window": 3}
    (tmp_path / "gate1-samples.json").write_text(json.dumps(sample))
    passed = {kind: ids[:3] for kind, ids in candidates.items()}
    review = {
        "reviewer": "fixture",
        "half_window": 3,
        "source_fingerprint": fingerprint,
        "passed": passed,
        "cases": [
            {"classification": kind, "sample_id": sample_id, "verdict": "pass"}
            for kind, ids in passed.items()
            for sample_id in ids
        ],
    }
    path = tmp_path / "gate1-review.json"
    path.write_text(json.dumps(review))
    assert len(validate_gates()["passed"]) == 9
    for change in (
        {"source_fingerprint": "old"},
        {"half_window": 1},
        {"reviewer": "  "},
        {"cases": review["cases"][1:]},
        {"passed": {**passed, "Through": [*passed["Through"][:2], "unknown"]}},
        {"passed": {**passed, "Through": [passed["Through"][0]] * 3}},
    ):
        path.write_text(json.dumps({**review, **change}))
        with pytest.raises(RuntimeError, match="Gate 1"):
            validate_gates()
