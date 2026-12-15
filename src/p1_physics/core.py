#!/usr/bin/env python3
"""Pack 1 Shared Pure-Python Physics Core (ZERO PySpark dependency).

Implements the frozen shared interface from docs/final-plan.md (PR #8):
  - DEFAULT_PARAMS: reaction_s=0.7, vmax_mps=5.0, beta_s=1.0, dt in [0.15, 0.45]s,
    v_max_valid_mps=12.0, min_team_players=7, static_sigma_m=7.0, L=105.0m, W=68.0m.
  - make_grid(nx, ny, length, width): cell centers ordered by (iy, ix).
  - evaluate_frame(frame, grid, params): returns event-side Pitch Control share grid,
    MAT (s) + tie-broken jersey_num, pc_full, pc_local15, pc_final_third.
  - evaluate_frame_static(frame, grid, params): same-frame, same-grid, same-roster static baseline.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

MODEL_VERSION = "p1_kinematic_proxy_v1.0"

DEFAULT_PARAMS: Dict[str, Any] = {
    "reaction_s": 0.7,
    "vmax_mps": 5.0,
    "beta_s": 1.0,
    "dt_min_s": 0.15,
    "dt_max_s": 0.45,
    "v_max_valid_mps": 12.0,
    "min_team_players": 7,
    "static_sigma_m": 7.0,
    "pitch_length_m": 105.0,
    "pitch_width_m": 68.0,
}


def make_grid(
    nx: int = 21, ny: int = 14, length: float = 105.0, width: float = 68.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Return cell centers (cx, cy) ordered by (iy, ix) per docs/final-plan.md §2.2."""
    xs = -length / 2.0 + (np.arange(nx, dtype=np.float64) + 0.5) * (length / nx)
    ys = -width / 2.0 + (np.arange(ny, dtype=np.float64) + 0.5) * (width / ny)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")  # shape (ny, nx) -> row-major (iy, ix)
    return gx.ravel(), gy.ravel()


def _filter_valid_kinematic_players(players: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for p in players:
        if not p.get("identity_valid", False):
            continue
        x, y, vx, vy = p.get("x"), p.get("y"), p.get("vx"), p.get("vy")
        if x is None or y is None or vx is None or vy is None:
            continue
        if all(math.isfinite(float(v)) for v in (x, y, vx, vy)):
            out.append(p)
    return out


def evaluate_frame(
    frame: Dict[str, Any],
    grid: Tuple[np.ndarray, np.ndarray],
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Pure-Python/NumPy single-frame evaluator matching PR #8 shared interface.

    Args:
      frame: dict with keys:
        - event_team_side: 'home' | 'away' | None
        - event_attack_dir: +1 | -1 | None
        - attack_dir_status: 'verified' | ...
        - ball_x, ball_y: float | None
        - home_players, away_players: list of dicts with
          {jersey_num, x, y, vx, vy, identity_valid, is_gk}
      grid: (cx, cy) 1D float64 arrays ordered by (iy, ix)
      params: model configuration dict (defaults to DEFAULT_PARAMS)

    Returns:
      dict with keys: pc_grid (np.ndarray or None), mat_other_s (float or None),
      mat_other_jersey (str or None), pc_full, pc_local15, pc_final_third.
    """
    cfg = dict(DEFAULT_PARAMS)
    if params:
        cfg.update(params)

    ev_side = frame.get("event_team_side")
    if ev_side not in ("home", "away"):
        return {
            "pc_grid": None,
            "mat_other_s": None,
            "mat_other_jersey": None,
            "pc_full": None,
            "pc_local15": None,
            "pc_final_third": None,
        }

    min_n = int(cfg["min_team_players"])
    ev_list = _filter_valid_kinematic_players(frame.get("home_players" if ev_side == "home" else "away_players", []))
    ot_list = _filter_valid_kinematic_players(frame.get("away_players" if ev_side == "home" else "home_players", []))
    if len(ev_list) < min_n or len(ot_list) < min_n:
        return {
            "pc_grid": None,
            "mat_other_s": None,
            "mat_other_jersey": None,
            "pc_full": None,
            "pc_local15": None,
            "pc_final_third": None,
        }

    cx, cy = grid
    t_react = float(cfg["reaction_s"])
    vmax = float(cfg["vmax_mps"])
    beta = float(cfg["beta_s"])
    L = float(cfg["pitch_length_m"])

    all_p = ev_list + ot_list
    xs = np.array([float(p["x"]) for p in all_p], dtype=np.float64)
    ys = np.array([float(p["y"]) for p in all_p], dtype=np.float64)
    vxs = np.array([float(p["vx"]) for p in all_p], dtype=np.float64)
    vys = np.array([float(p["vy"]) for p in all_p], dtype=np.float64)
    n_ev = len(ev_list)

    rx = xs + vxs * t_react
    ry = ys + vys * t_react

    # Arrival time to each grid cell: (N_players, N_cells)
    tau = t_react + np.hypot(rx[:, None] - cx[None, :], ry[:, None] - cy[None, :]) / vmax
    tau0 = tau.min(axis=0, keepdims=True)
    w = np.exp(-(tau - tau0) / beta)
    w_ev = w[:n_ev].sum(axis=0)
    w_all = w.sum(axis=0)
    pc_grid = w_ev / w_all  # guaranteed finite in [0, 1] since w_all >= 1.0

    pc_full = float(pc_grid.mean())

    # Ball-dependent MAT (other side) & local 15m PC
    bx = frame.get("ball_x")
    by = frame.get("ball_y")
    ball_ok = (bx is not None) and (by is not None) and math.isfinite(float(bx)) and math.isfinite(float(by))
    mat_other_s: Optional[float] = None
    mat_other_jersey: Optional[str] = None
    pc_local15: Optional[float] = None

    if ball_ok:
        bxf, byf = float(bx), float(by)
        ot_rx = rx[n_ev:]
        ot_ry = ry[n_ev:]
        ot_taus = t_react + np.hypot(bxf - ot_rx, byf - ot_ry) / vmax
        best_tau = float(ot_taus.min())
        mat_other_s = best_tau
        # Tie-break lexicographically by jersey_num string
        tied_jerseys = [
            str(ot_list[i].get("jersey_num") or "")
            for i in range(len(ot_list))
            if abs(float(ot_taus[i]) - best_tau) <= 1e-12
        ]
        mat_other_jersey = min(tied_jerseys) if tied_jerseys else None

        bmask = ((cx - bxf) ** 2 + (cy - byf) ** 2) <= 225.0
        if bmask.any():
            pc_local15 = float(pc_grid[bmask].mean())

    # Attacking final third ONLY when attack_dir_status == 'verified'
    pc_final_third: Optional[float] = None
    ev_dir = frame.get("event_attack_dir")
    if frame.get("attack_dir_status") == "verified" and ev_dir in (1, -1):
        ft_mask = (cx * float(ev_dir)) >= (L / 6.0)
        if ft_mask.any():
            pc_final_third = float(pc_grid[ft_mask].mean())

    return {
        "pc_grid": pc_grid,
        "mat_other_s": mat_other_s,
        "mat_other_jersey": mat_other_jersey,
        "pc_full": pc_full,
        "pc_local15": pc_local15,
        "pc_final_third": pc_final_third,
    }


def evaluate_frame_static(
    frame: Dict[str, Any],
    grid: Tuple[np.ndarray, np.ndarray],
    params: Optional[Dict[str, Any]] = None,
) -> Optional[float]:
    """Static distance-decay baseline on the EXACT same roster, frame, and grid: exp(-(d_i - d_min)/sigma)."""
    cfg = dict(DEFAULT_PARAMS)
    if params:
        cfg.update(params)

    ev_side = frame.get("event_team_side")
    if ev_side not in ("home", "away"):
        return None
    min_n = int(cfg["min_team_players"])
    ev_list = _filter_valid_kinematic_players(frame.get("home_players" if ev_side == "home" else "away_players", []))
    ot_list = _filter_valid_kinematic_players(frame.get("away_players" if ev_side == "home" else "home_players", []))
    if len(ev_list) < min_n or len(ot_list) < min_n:
        return None

    cx, cy = grid
    sigma = float(cfg["static_sigma_m"])
    all_p = ev_list + ot_list
    xs = np.array([float(p["x"]) for p in all_p], dtype=np.float64)
    ys = np.array([float(p["y"]) for p in all_p], dtype=np.float64)
    d = np.hypot(xs[:, None] - cx[None, :], ys[:, None] - cy[None, :])
    d0 = d.min(axis=0, keepdims=True)
    w = np.exp(-(d - d0) / sigma)
    return float((w[: len(ev_list)].sum(axis=0) / w.sum(axis=0)).mean())
