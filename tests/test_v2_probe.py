"""Unit tests for v2 Step-0 tracking-full downloader & 30fps probe helpers."""
from __future__ import annotations

import io
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from v2_probe_tracking_full import (
    TRACKING_FULL_MANIFEST,
    compute_multistride_speeds,
    count_sustained_runs,
    main,
    run_probe,
)


class TestV2ProbeTrackingFull(unittest.TestCase):
    def test_probe_end_to_end_with_two_native_clips(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            split_dir = data_dir / "valid"
            (split_dir / "shards").mkdir(parents=True)
            shard_name = "shard-000000.tar"
            metadata = []
            with tarfile.open(split_dir / "shards" / shard_name, "w") as tar:
                for clip_index in range(2):
                    payload = {
                        "id": f"valid_{clip_index:06d}",
                        "metadata": {"game_id": "3841", "position_ms": 102400},
                        "labels": {"action": {"label": "CROSS"}},
                    }
                    metadata.append({
                        "shard_name": shard_name, "sample_index": clip_index,
                        "sample_payload": json.dumps(payload),
                    })
                    rows = []
                    for slot in range(144):
                        observed = clip_index == 0 or slot < 99
                        x = 0.0 if clip_index == 1 else slot * 0.2
                        player = {"jerseyNum": 7, "positionGroup": "MID", "x": x, "y": 0.0}
                        smoothed = {**player, "x": x + 1.0}
                        rows.append({
                            "frameNum": 3000 + slot,
                            "videoTimeMs": 100000 + slot * (1000 / 30) if observed else None,
                            "period": 1 if observed else -1,
                            "tracking_valid": observed,
                            "balls": "[]",
                            "ballsSmoothed": '{"x":0,"y":0,"z":0}' if observed else "[]",
                            "homePlayers": json.dumps([player]) if observed else "[]",
                            "homePlayersSmoothed": (
                                json.dumps([smoothed]) if observed and clip_index == 1 and slot % 4 < 2 else "[]"
                            ),
                            "awayPlayers": "[]", "awayPlayersSmoothed": "[]",
                            "possession_event_type": "CR" if slot in (12, 72) else "",
                            "game_event_type": "", "player_name": "", "team_id": "",
                        })
                    if clip_index == 1:
                        rows[1], rows[2] = rows[2], rows[1]
                    file = io.BytesIO()
                    pq.write_table(pa.Table.from_pylist(rows), file)
                    member = tarfile.TarInfo(f"{clip_index:09d}.0.parquet")
                    member.size = file.tell()
                    file.seek(0)
                    tar.addfile(member, file)
            pq.write_table(pa.Table.from_pylist(metadata), split_dir / "metadata.parquet")

            report = run_probe(data_dir)
            self.assertEqual(report["clips_probed"], 2)
            self.assertEqual(report["frames"]["missing_tracking_slots"], 45)
            self.assertEqual(report["frames"]["observed_tracking_frames"], 243)
            self.assertEqual(report["frames"]["longest_contiguous_observed"]["min"], 99)
            self.assertEqual(report["frames"]["non_monotonic_clips"], 1)
            self.assertEqual(report["events_and_passes"]["pass_cross_clips_aligned"], 2)
            self.assertEqual(report["events_and_passes"]["pass_cross_with_ge_1s_after_release_rate"], 0.5)
            for stride in report["velocity_30fps_audit"].values():
                self.assertEqual(stride["over_12mps_rate"], 0.0)
                self.assertEqual(stride["avg_sustained_sprints_per_clip"], 0.5)

            report_path = data_dir / "report.json"
            cli = [sys.executable, str(ROOT / "scripts" / "v2_probe_tracking_full.py")]
            failed = subprocess.run(
                [*cli, "--data-dir", str(data_dir), "--verify-only", "--probe",
                 "--report-json", str(report_path)],
                capture_output=True, text=True,
            )
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("[VERIFY]", failed.stdout)
            self.assertFalse(report_path.exists())

    def test_final_verify_checks_only_final_metadata_and_shards(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            train_dir = data_dir / "train"
            (train_dir / "shards").mkdir(parents=True)
            shard = "shard-000004.tar"
            payload = {
                "id": "train_000001", "metadata": {"game_id": "10517"},
                "labels": {"action": {"label": "PASS"}},
            }
            pq.write_table(pa.Table.from_pylist([{
                "shard_name": shard, "sample_payload": json.dumps(payload),
            }]), train_dir / "metadata.parquet")
            files = {
                "train/metadata.parquet": (train_dir / "metadata.parquet").stat().st_size,
                "train/shard_manifest.parquet": 1,
                f"train/shards/{shard}": 1,
                "valid/metadata.parquet": 1,
            }
            (train_dir / "shard_manifest.parquet").write_bytes(b"x")
            (train_dir / "shards" / shard).write_bytes(b"x")
            output = io.StringIO()
            with patch.dict(TRACKING_FULL_MANIFEST, files, clear=True), redirect_stdout(output):
                self.assertEqual(main(["--data-dir", str(data_dir), "--download", "final", "--verify-only"]), 0)
            self.assertNotIn("MISS/MISMATCH", output.getvalue())

    def test_manifest_exact_count_and_total_bytes(self):
        self.assertEqual(len(TRACKING_FULL_MANIFEST), 14)
        self.assertEqual(sum(TRACKING_FULL_MANIFEST.values()), 7106320804)
        tar_files = [k for k in TRACKING_FULL_MANIFEST if k.endswith(".tar")]
        self.assertEqual(len(tar_files), 8)

    def test_multistride_speeds_clean_jitter_and_gap_handling(self):
        # 60 frames at 30fps (dt = 1/30 s), constant true velocity = 6.0 m/s along x
        dt = 1.0 / 30.0
        n = 60
        t = np.arange(n, dtype=np.float64) * dt
        x_clean = 6.0 * t
        y_clean = np.zeros(n, dtype=np.float64)

        sp_clean = compute_multistride_speeds(t, x_clean, y_clean, strides=(1, 3, 5))
        for k in (1, 3, 5):
            arr = sp_clean[k]
            self.assertTrue(np.all(np.isnan(arr[:k])))
            self.assertTrue(np.all(np.isnan(arr[-k:])))
            inner = arr[k:-k]
            self.assertTrue(np.all(np.isfinite(inner)))
            self.assertTrue(np.allclose(inner, 6.0, atol=1e-9))

        # Alternating jitter cancels because both endpoints have the same parity.
        jitter = np.where(np.arange(n) % 2 == 0, 0.15, -0.15)
        sp_jit = compute_multistride_speeds(t, x_clean + jitter, y_clean, strides=(1, 3, 5))
        for k in (1, 3, 5):
            np.testing.assert_allclose(sp_jit[k], sp_clean[k], atol=1e-9, rtol=0, equal_nan=True)
        # A single spike tests how the window width affects the speed estimate.
        x_spike = x_clean.copy()
        x_spike[25] += 0.25
        sp_spike = compute_multistride_speeds(t, x_spike, y_clean, strides=(1, 3, 5))
        err_k1 = float(np.nanmax(np.abs(sp_spike[1] - 6.0)))
        err_k3 = float(np.nanmax(np.abs(sp_spike[3] - 6.0)))
        err_k5 = float(np.nanmax(np.abs(sp_spike[5] - 6.0)))
        self.assertGreater(err_k1, err_k3)
        self.assertGreater(err_k3, err_k5)

        # NaN coordinate and large time gap must NEVER be bridged
        x_gap = x_clean.copy()
        x_gap[20] = np.nan
        t_gap = t.copy()
        t_gap[40:] += 0.5  # 0.5s gap between frame 39 and 40
        sp_gap = compute_multistride_speeds(t_gap, x_gap, y_clean, strides=(1, 3))
        self.assertTrue(np.isnan(sp_gap[1][19]))
        self.assertTrue(np.isnan(sp_gap[1][20]))
        self.assertTrue(np.isnan(sp_gap[1][21]))
        self.assertTrue(np.isnan(sp_gap[3][20]))
        self.assertTrue(np.isnan(sp_gap[1][39]))
        self.assertTrue(np.isnan(sp_gap[1][40]))
        self.assertTrue(np.isnan(sp_gap[3][39]))
        self.assertTrue(np.isnan(sp_gap[3][40]))

    def test_count_sustained_runs_duration_spikes_and_breaks(self):
        dt = 1.0 / 30.0
        t = np.arange(90, dtype=np.float64) * dt
        v = np.full(90, 2.0, dtype=np.float64)
        # 2-frame noise spike (0.033s) -> must NOT count
        v[5:7] = 8.0
        # 20-frame sustained sprint (19 * dt = 0.633s >= 0.5s) -> counts as 1 run
        v[15:35] = 6.0
        # 20-frame sprint interrupted in the middle by NaN (two 9-frame halves = 0.267s each) -> 0 runs
        v[45:65] = 6.5
        v[55] = np.nan
        # 18-frame sustained sprint (17 * dt = 0.567s >= 0.5s) -> counts as 2nd run
        v[70:88] = 5.5

        n_runs, total_frames = count_sustained_runs(t, v, speed_threshold_mps=5.0, min_duration_s=0.5)
        self.assertEqual(n_runs, 2)
        self.assertEqual(total_frames, 20 + 18)

    def test_cli_help_exits_zero(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "v2_probe_tracking_full.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("--download", proc.stdout)
        self.assertIn("--probe", proc.stdout)


if __name__ == "__main__":
    unittest.main()
