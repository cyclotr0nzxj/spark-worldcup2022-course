"""Pure, portable design specification and output helpers for the CPU trainer."""

import hashlib
import json
import os
from pathlib import Path

GROUPS = {
    "position": ("distance", "advance", "keeper"),
    "defence": ("space", "lane", "line_gap"),
    "motion": ("alignment", "run", "widen", "opening"),
    "ball": ("incoming_alignment",),
}
# Keep the original column order used by the 32 archived models.
RECEIVER = (
    "distance",
    "space",
    "lane",
    "widen",
    "opening",
    "alignment",
    "line_gap",
    "advance",
    "run",
    "keeper",
    "incoming_alignment",
)
CONTEXT = (
    "x",
    "width",
    "min_distance",
    "nearby",
    "pressure",
    "free_forward",
    "defence_depth",
    "sender_speed",
    "gap_to_ball",
    "ball_height",
    "ball_speed",
)


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def out():
    path = Path(os.environ["ADD"]).resolve()
    if path.is_relative_to("/content/drive"):
        raise ValueError("Use a local Spark scratch directory")
    for name in ("models", "logs", "scratch"):
        (path / name).mkdir(exist_ok=True, parents=True)
    return path


def save(path, data):
    temp = path.with_suffix(".part")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )
    temp.replace(path)


def designs():
    yield "failure", "scene", list(range(len(CONTEXT)))
    yield "receiver", "all11", list(range(len(RECEIVER)))
    assert set(RECEIVER) == set(sum(GROUPS.values(), ()))
    running = ()
    for name, keys in GROUPS.items():
        running += keys
        if name != "ball":
            yield "receiver", f"add{len(running)}", [i for i, n in enumerate(RECEIVER) if n in running]
    for group, names in GROUPS.items():
        if group != "ball":
            yield "receiver", "omit_" + group, [i for i, n in enumerate(RECEIVER) if n not in names]
