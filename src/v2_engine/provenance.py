"""Fingerprint the exact inputs to the tactical-kernel acceptance."""

import hashlib
from pathlib import Path


def source_fingerprint():
    root = Path(__file__).resolve().parents[2]
    files = ("configs/v2_xt_12x8.json", "src/v2_engine/core.py", "src/v2_engine/formation.py", "src/v2_lakehouse/compact.py",
             "src/p0_etl/run_p0_etl.py", "src/p1_physics/core.py", "scripts/v2_probe_tracking_full.py")
    digest = hashlib.sha256()
    for name in files:
        digest.update(name.encode() + b"\0" + (root / name).read_bytes() + b"\0")
    return digest.hexdigest()
