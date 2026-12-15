"""Candidate features from the ten observed frames preceding the pass."""

from __future__ import annotations

import numpy as np

from v2_engine.pass_features import MATES

ADDED = (
    "line_gap",
    "log_length",
    "lead_space",
    "lead_lane",
    "line_cross",
    "recent_alignment",
    "incoming_alignment",
)


def length(vector):
    return np.linalg.norm(vector, axis=-1)


def alignment(velocity, axis):
    return (velocity * axis).sum(axis=-1) / np.maximum(length(velocity), 2)


def extrapolate(people, ball, times):
    """The predicted target and opponents move at constant velocity for 0.5 s.

    The lane uses defenders 0.25 s ahead, midway through the hypothetical pass.
    This is not a measured ball-flight time or an offside decision.
    """
    assert people.shape[1:] == (10, 22, 2) and np.all(times[:, -1] == 0)
    assert np.all(np.diff(times, axis=1) > 0)
    current = people[:, -1]
    sender = current[:, :1]
    mates = current[:, 1:11]
    dt = -times[:, 0, None, None]
    velocity = (current - people[:, 0]) / dt
    projected = current + velocity * 0.5
    targets = projected[:, 1:11]
    opponents = projected[:, 11:]
    line = np.partition(current[:, 11:, 0], -2, axis=1)[:, -2, None]
    after_line = np.partition(opponents[:, :, 0], -2, axis=1)[:, -2, None]
    gap = mates[:, :, 0] - line
    crossing = (gap <= 0) & (targets[:, :, 0] > after_line)
    future_space = length(targets[:, :, None] - opponents[:, None, :]).min(axis=2)
    midpoint = current[:, 11:] + velocity[:, 11:] * 0.25
    offset = midpoint - sender
    delta = targets - sender
    distance = np.maximum(length(delta), 0.01)
    axis = delta / distance[:, :, None]
    along = (axis[:, :, None] * offset[:, None, :]).sum(axis=-1)
    lateral = np.abs(
        axis[:, :, 0, None] * offset[:, None, :, 1] - axis[:, :, 1, None] * offset[:, None, :, 0]
    )
    between = (along > 0.5) & (along < distance[:, :, None] - 0.5)
    clearance = np.where(between, lateral, 10).min(axis=2)
    recent = (sender - people[:, -4, :1]) / -times[:, -4, None, None]
    incoming = (ball[:, -1:, :2] - ball[:, :1, :2]) / dt
    return np.stack(
        [
            gap.clip(-15, 10),
            np.log1p(length(mates - sender)),
            future_space.clip(max=12),
            clearance.clip(max=10),
            crossing,
            alignment(recent, axis),
            alignment(incoming, axis),
        ],
        axis=-1,
    )


def extend(base, observed):
    full = np.empty((*base.shape[:-1], len(MATES) + len(ADDED)), np.float32)
    full[..., : len(MATES)] = base
    for start in range(0, len(base), 512):
        rows = slice(start, start + 512)
        full[rows, :, len(MATES) :] = extrapolate(
            *(observed[key][rows] for key in ("people", "ball", "times"))
        )
    assert np.all(np.isfinite(full))
    return full


def exits(candidates):
    # Short outlets are defined *before* the kick. Keep ties together.
    distance = candidates[..., MATES.index("distance")]
    near = distance <= np.partition(distance, 2, axis=1)[:, 2:3]
    lane = candidates[..., MATES.index("lane")]
    space = candidates[..., MATES.index("space")]
    opening = candidates[..., MATES.index("opening")]
    return np.stack(
        [
            np.mean(lane, axis=1, where=near),
            np.max(space, axis=1, where=near, initial=0),
            np.sum(near & (lane >= 1.5) & (space >= 3) & (opening > 0), axis=1),
        ],
        axis=1,
    ).astype("<f4")
