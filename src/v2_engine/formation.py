"""Observed team shapes from pre-action tracking, with explicit uncertain states."""

from functools import lru_cache
from itertools import combinations

import numpy as np

ROLE_NAMES = {
    2: ("back", "front"),
    3: ("back", "midfield", "front"),
    4: ("back", "deep_midfield", "advanced_midfield", "front"),
}
SLOPES = (0.0, -0.15, 0.15, -0.30, 0.30)


def pre_action_slots(times, contiguous, anchor):
    start = anchor
    while start > 0 and contiguous[start - 1] and times[anchor] - times[start - 1] <= 650:
        start -= 1
    return np.arange(start, anchor + 1)


def _observed_players(points, roles, players, slots):
    observed = points[np.ix_(slots, players)]
    visible = (roles[np.ix_(slots, players)] == 1) & np.isfinite(observed).all(axis=-1)
    middle = len(slots) // 2
    first_ok = visible[:middle].sum(axis=0) >= (middle + 1) // 2
    last_ok = visible[middle:].sum(axis=0) >= (len(slots) - middle + 1) // 2
    keep = first_ok & last_ok
    clean = np.where(visible[:, keep, None], observed[:, keep], np.nan)
    return players[keep], np.stack((np.nanmedian(clean[:middle], axis=0), np.nanmedian(clean[middle:], axis=0)))


@lru_cache(maxsize=32)
def _partitions(size, lines):
    partitions = []
    for cuts in combinations(range(2, size), lines - 1):
        widths = np.diff((0, *cuts, size))
        if (widths[:-1] >= 2).all():
            partitions.append(cuts)
    if not partitions:
        return np.empty((0, lines - 1), dtype=int), None, None
    cuts = np.asarray(partitions)
    starts = np.column_stack((np.zeros(len(cuts), dtype=int), cuts))
    ends = np.column_stack((cuts, np.full(len(cuts), size, dtype=int)))
    indices = np.arange(size)
    mask = (indices >= starts[..., None]) & (indices < ends[..., None])
    return cuts, ends - starts, mask


def _stable_partitions(medians, first, last, members, slope):
    axis = medians[:, 0] - medians[:, 1] * slope
    order = np.argsort(axis, kind="stable")
    depth = axis[order]
    samples = np.stack((first[:, 0] - first[:, 1] * slope, last[:, 0] - last[:, 1] * slope))[:, order]
    length = len(depth)
    cumulative = np.r_[0.0, np.cumsum(depth)]
    squares = np.r_[0.0, np.cumsum(depth * depth)]
    all_error = float(squares[-1] - cumulative[-1] ** 2 / length)
    if all_error <= 0:
        return
    gaps = np.r_[0.0, np.diff(depth)]
    for lines in range(2, 5):
        cuts, sizes, mask = _partitions(length, lines)
        eligible = (gaps[cuts] >= 1.5).all(axis=1)
        if not eligible.any():
            continue
        cuts, sizes, mask = cuts[eligible], sizes[eligible], mask[eligible]
        starts = np.column_stack((np.zeros(len(cuts), dtype=int), cuts))
        ends = starts + sizes
        sums = cumulative[ends] - cumulative[starts]
        error = np.sum(squares[ends] - squares[starts] - sums * sums / sizes, axis=1)
        centres = np.einsum("pi,mki->pmk", samples, mask) / sizes
        positions = samples[:, None, None, :]
        lo = np.where(mask, positions, np.inf).min(axis=-1)
        hi = np.where(mask, positions, -np.inf).max(axis=-1)
        stable = ((np.diff(centres, axis=-1) >= 5.5).all(axis=(0, 2))
                  & ((lo[:, :, 1:] - hi[:, :, :-1]) >= 0.75).all(axis=(0, 2))
                  & ((hi - lo) <= 11.0).all(axis=(0, 2)))
        for row in np.flatnonzero(stable & (error <= 0.45 * all_error)):
            split = np.split(order, cuts[row])
            groups = tuple(tuple(sorted(map(int, members[group]))) for group in split)
            score = float(error[row] / length + 4.0 * (lines - 1) + 2.5 * abs(slope))
            yield groups, score


def team_shape(points, roles, players, slots, forward_sign, visible=None):
    result = {"status": "insufficient_history", "tracked_outfield": 0, "observed_frames": len(slots), "lines": []}
    if len(slots) < 9:
        return result
    members, snapshots = _observed_players(points, roles, players, slots)
    result["tracked_outfield"] = len(members)
    # Estimated coordinates can describe the far side of the block. Only direct
    # coverage in both half-windows can corroborate a particular line or runner.
    supported = set(members)
    if visible is not None:
        direct = visible[np.ix_(slots, members)] & (roles[np.ix_(slots, members)] == 1)
        middle = len(slots) // 2
        support = (direct[:middle].mean(axis=0) >= 0.5) & (direct[middle:].mean(axis=0) >= 0.5)
        supported = set(members[support])
    result["visible_outfield"] = len(supported)
    if len(members) < 7:
        result["status"] = "insufficient_outfield"
        return result
    if len(supported) < 5:
        result["status"] = "insufficient_visibility"
        return result
    first, last = snapshots * forward_sign
    median = (first + last) / 2
    candidates = {}
    for slope in SLOPES:
        for groups, score in _stable_partitions(median, first, last, members, slope):
            candidates[groups] = min(score, candidates.get(groups, np.inf))
    if not candidates:
        result["status"] = "unstable_or_unseparated"
        return result
    ranked = sorted(candidates, key=lambda item: (candidates[item], len(item), item))
    best = ranked[0]
    if max(map(len, best)) > 6:
        # A compact mass can separate from a pressing pair without resolving its internal lines.
        result["status"] = "compressed"
        return result
    if len(ranked) > 1 and candidates[ranked[1]] - candidates[best] < 0.6:
        result["status"] = "ambiguous"
        return result
    actual = dict(zip(members, snapshots.mean(axis=0)))
    result["status"] = "partial" if len(supported) < 10 else "observed"
    result["lines"] = [
        {"role": role, "members": list(group), "supported": [i for i in group if i in supported],
         "x_center": round(float(np.median([actual[i][0] for i in group])), 2)}
        for group, role in zip(best, ROLE_NAMES[len(best)])
    ]
    return result


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def block_relation(points, roles, players, ball, visible=None):
    """Require the full and directly observed envelopes to agree."""
    tracked = (roles[players] == 1) & np.isfinite(points[players]).all(axis=-1)
    if tracked.sum() < 7 or not np.isfinite(ball[:2]).all():
        return "unknown"
    relation = _hull_relation(points[players][tracked], ball)
    if visible is None or visible[players][tracked].all():
        return relation
    direct = tracked & visible[players]
    if direct.sum() < 5 or _hull_relation(points[players][direct], ball) != relation:
        return "unknown"
    return relation


def convex_hull(points):
    xy = sorted(set(map(tuple, points)))
    lower, upper = [], []
    for direction, hull in ((xy, lower), (reversed(xy), upper)):
        for point in direction:
            while len(hull) >= 2 and _cross(hull[-2], hull[-1], point) <= 0:
                hull.pop()
            hull.append(point)
    return lower[:-1] + upper[:-1]


def _hull_relation(points, ball):
    polygon = convex_hull(points)
    if len(polygon) < 3:
        return "unknown"
    gaps = [
        _cross(a, b, ball) / np.hypot(b[0] - a[0], b[1] - a[1])
        for a, b in zip(polygon, polygon[1:] + polygon[:1])
    ]
    if min(gaps) < -0.5:
        return "outside"
    return "edge" if min(gaps) <= 0.5 else "inside"


def line_x_at_y(line, y):
    """Interpolate within a line's full lateral extent, clamping for an outside route."""
    order = np.argsort(line[:, 1], kind="stable")
    return float(np.interp(y, line[order, 1], line[order, 0]))


def formation_context(points, roles, attack, defence, times, contiguous, anchor, end, ball, visible):
    slots = pre_action_slots(times, contiguous, anchor)
    context = {}
    for side, players, sign in (("attacking", attack, 1), ("defending", defence, -1)):
        context[side] = team_shape(points, roles, players, slots, sign, visible)
    for name, t in (("ball_at_release", anchor), ("ball_at_next_touch", end)):
        if t is not None:
            context[name] = {
                side: block_relation(points[t], roles[t], players, ball[t], visible[t])
                for side, players in (("attacking", attack), ("defending", defence))
            }
    return context
