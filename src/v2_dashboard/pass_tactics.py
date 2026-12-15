"""Label placement and licensed stills for the five-pass sequence in the final."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import ImageFont

# These offsets identify players by their feet in the 992 x 558 broadcast.
# They do not calibrate the image to the tactical coordinate system.
STILLS = {
    67935: {26: (152, 390), -7: (407, 326), -14: (421, 421), 20: (539, 339)},
    67965: {20: (456, 324), -8: (505, 329), -18: (552, 416), 10: (711, 356)},
    67997: {10: (537, 346), 20: (469, 285), 9: (451, 480)},
    68036: {9: (533, 449), -22: (409, 433)},
    68141: {20: (425, 417)},
    68213: {20: (742, 399), 11: (436, 278)},
}


@lru_cache(None)
def font(size, weight=1):
    if weight == 3:
        path = os.getenv("LATIN_FONT")
        if not path:
            din = Path("/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf")
            path = str(din) if din.exists() else "DejaVuSansCondensed-Bold.ttf"
        return ImageFont.truetype(path, int(size))
    cjk = os.getenv("CJK_FONT")
    if not cjk:
        candidates = Path("/System/Library/AssetsV2").glob(
            "com_apple_MobileAsset_Font*/*/AssetData/PingFang.ttc"
        )
        cjk = str(next(candidates, "NotoSansCJK-Regular.ttc"))
    index = (3, 7, 11)[weight] if Path(cjk).name.lower() == "pingfang.ttc" else 0
    return ImageFont.truetype(cjk, int(size), index=index)


def displace(players, ball, radii, previous):
    """Move only the number labels, anchor any displaced label back to the player."""
    keys = sorted(players)
    freq = np.asarray([players[k] for k in keys])
    pos = freq + 0.75 * np.array([previous.get(k, (0.0, 0.0)) for k in keys])
    radii = np.array([radii[k] for k in keys])
    a, b = np.triu_indices(len(keys), 1)
    for _ in range(70):
        dist = np.linalg.norm(pos[a] - pos[b], axis=1)
        close = np.flatnonzero(dist < radii[a] + radii[b] + 1.2)
        if ball is not None:
            near = np.flatnonzero(np.linalg.norm(pos - ball, axis=1) < radii + 9.5)
        else:
            near = []
        if not len(close) and not len(near):
            break
        for j in close:
            u, v = a[j], b[j]
            delta = pos[u] - pos[v]
            mag = max(0.001, float(np.linalg.norm(delta)))
            move = max(0.0, radii[u] + radii[v] + 1.65 - mag) * delta / mag * 0.5
            pos[u] += move
            pos[v] -= move
        for u in near:
            delta = pos[u] - ball
            mag = float(np.linalg.norm(delta))
            if mag < 0.001:
                delta, mag = np.array([0.0, -1.0]), 1.0
            pos[u] = ball + delta / mag * (radii[u] + 10.0)
    gaps = np.linalg.norm(pos[a] - pos[b], axis=1) - radii[a] - radii[b]
    assert gaps.min() >= -0.25
    checks = {
        "min_label_gap": float(gaps.min()),
        "max_displacement": float(np.linalg.norm(pos - freq, axis=1).max()),
    }
    return dict(zip(keys, pos)), dict(zip(keys, pos - freq)), checks
