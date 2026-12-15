"""Render committed Spark snapshots as a deterministic 60 fps broadcast graphic."""

from __future__ import annotations

import json
import math
import subprocess

import numpy as np
from PIL import Image, ImageColor, ImageDraw

from v2_engine.action_lab import checksum, dump, root

FPS = 60
SIZE = (1920, 1440)
SCALE = SIZE[0] / 1600


def easing(t):
    """Smooth start and stop, with zero velocity and acceleration at both ends."""
    t = min(1.0, max(0.0, t))
    return t * t * t * (10 + t * (-15 + 6 * t))


def box(*coords):
    return tuple(round(c * SCALE) for c in coords)


def score(snapshot):
    return tuple(len(s["goals"]) for s in snapshot["sides"])


def still(path):
    with Image.open(path) as src:
        if src.size != (3200, 2400):
            raise ValueError("Expected a 2x raster from the 4:3 renderer")
        return src.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS)


def reveal(image, dest, piece, amount=1.0, drift=0, vertical=False):
    if amount <= 0:
        return
    if amount >= 1:
        image.paste(piece, dest[:2])
        return
    patch = image.crop(dest)
    if drift:
        # Blend adjacent subpixel positions. A 3 px movement must not snap to 3 steps.
        offset = (1 - amount) * drift * SCALE
        piece = piece.transform(
            piece.size,
            Image.Transform.AFFINE,
            (1, 0, 0 if vertical else offset, 0, 1, offset if vertical else 0),
            Image.Resampling.BICUBIC,
            fillcolor=piece.getpixel((0, 0)),
        )
    image.paste(Image.blend(patch, piece, amount), dest[:2])


class Plate:
    def __init__(self, tag):
        out = root()
        self.base = still(out / "scratch" / (tag + "_base.png"))
        self.sheet = still(out / "scratch" / (tag + "_sheet.png"))
        self.final = still(out / "images" / (tag + ".png"))
        layout = json.loads((out / "scratch/geometry.json").read_text())
        self.layout = layout
        self.paper = ImageColor.getrgb(layout["paper"])
        self.metrics = layout["metrics"]
        self.colors = [ImageColor.getrgb(c) for c in layout["colors"]]
        history = json.loads((out / "derived" / (tag + "_ticks.json")).read_text())
        if len(history) != 32:
            raise ValueError("Missing committed snapshots")
        empty = {
            "wave": -1,
            "minute": 0,
            "sides": [{"bars": [], "goals": [], "phases": []} for _ in range(2)],
        }
        self.states = [empty, *history]
        self.icons = {}
        for side, team in enumerate(history[-1]["sides"]):
            points = [
                layout["left"] + (layout["right"] - layout["left"]) * ms / 5400000 for ms in team["goals"]
            ]
            for i, (x, ms) in enumerate(zip(points, team["goals"])):
                y = layout["clockY"] + (-31 if side == 0 else 31)
                before = (i + 1 < len(points) and points[i + 1] - x < 57) or x > layout["right"] - 48
                crop = box(x - (56 if before else 11), y - 15, x + (11 if before else 56), y + 15)
                self.icons[ms] = (side, crop, self.final.crop(crop))

    def counter(self, index):
        x, y = 500 * (index % 3), 524 + (index // 3) * 62
        left, top = box(x, y - 27)
        return self.sheet.crop((left, top, left + round(470 * SCALE), top + round(54 * SCALE)))

    def number(self, home, away):
        x, y = 140 + away * 280, 60 + home * 120
        return self.sheet.crop(box(x - 115, y - 55, x + 115, y + 55))

    def arrow(self, code):
        x = 1190 + code * 88
        return self.sheet.crop(box(x - 35, 32, x + 35, 92))

    def bar(self, image, side, i, field, value, opacity):
        geometry = self.layout
        axis = self.metrics[field]
        if value is None or value <= 0 or opacity <= 0:
            return
        if value > axis["max"]:
            raise ValueError(f"Live observation outside the common scale: {value}")
        height = value / axis["max"] * geometry["amplitude"]
        left = geometry["left"] + i * geometry["step"]
        pad = geometry["step"] * (1 - 0.9375) / 2
        x1 = (left + pad) * SCALE
        x2 = (left + geometry["step"] - pad) * SCALE
        y1 = (axis["y"] - (0 if side else height)) * SCALE
        y2 = (axis["y"] + (height if side else 0)) * SCALE
        dest = (math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))
        # Fractional edge coverage keeps slow-moving tips smooth at 60 fps.
        xs = np.arange(dest[0], dest[2], dtype=np.float32)
        ys = np.arange(dest[1], dest[3], dtype=np.float32)
        vx = np.minimum(x2, xs + 1) - np.maximum(x1, xs)
        vy = np.minimum(y2, ys + 1) - np.maximum(y1, ys)
        mask = Image.fromarray(np.rint(np.outer(vy, vx) * (255 * opacity)).clip(0, 255).astype("uint8"))
        image.paste(self.colors[side], dest, mask)

    def cursor(self, image, minute):
        # Retain white space around each time label.
        y = self.layout["clockY"]
        pos = self.layout["left"] + self.layout["step"] * minute / 3
        for i in range(6):
            left = self.layout["left"] + self.layout["step"] * 5 * i + 32
            right = left + self.layout["step"] * 5 - 64
            if left >= pos:
                continue
            target = box(left - 5, y - 5, right + 5, y + 5)
            w, h = image.crop(target).size
            layer = Image.new("RGB", (w * 4, h * 4), self.paper)
            draw = ImageDraw.Draw(layer)
            edge = (min(right, pos) * SCALE - target[0]) * 4
            draw.line((5 * SCALE * 4, h * 2, edge, h * 2), fill="#C5BFC3", width=7)
            if pos < right:
                r = 3 * SCALE * 4 * min(1, (pos - left) / 7, (right - pos) / 7)
                draw.ellipse((edge - r, h * 2 - r, edge + r, h * 2 + r), fill="#514855")
            image.paste(layer.resize((w, h), Image.Resampling.LANCZOS), target[:2])

    def transition(self, index):
        previous, current = self.states[index - 1], self.states[index]
        fixed = self.base.copy()
        fixed.paste(self.counter(index - 1), box(1080, 37))
        fixed.paste(self.number(*score(previous)), box(685, 3))
        moving, arrows, goals = [], [], []
        for side, (old, new) in enumerate(zip(previous["sides"], current["sides"])):
            for i, pair in enumerate(new["bars"]):
                prior = old["bars"][i] if i < len(old["bars"]) else [None, None]
                for field, (start, end) in enumerate(zip(prior, pair)):
                    if start == end or (start is not None and end is not None and abs(start - end) < 1e-7):
                        self.bar(fixed, side, i, field, end, 1)
                    else:
                        moving.append((side, i, field, start, end))
            for i, code in enumerate(new["phases"]):
                x = self.layout["left"] + self.layout["step"] * 5 * (i + 0.5)
                y = self.layout["phaseY"] + 66 * side
                dest = box(x - 35, y - 30, x + 35, y + 30)
                before = old["phases"][i] if i < len(old["phases"]) else -1
                if before >= 0:
                    reveal(fixed, dest, self.arrow(before))
                if before != code:
                    arrows.append((dest, code, side))
            for ms in new["goals"]:
                _, dest, icon = self.icons[ms]
                if ms in old["goals"]:
                    reveal(fixed, dest, icon)
                else:
                    goals.append(ms)
        goals.sort()
        hold = 60
        if arrows:
            hold += 19
        if goals:
            hold += 26 + 35 * (len(goals) - 1)
        if index == 16:
            hold += 24
        current_counter = self.counter(index)

        def frame(k):
            canvas = fixed.copy()
            t = k / FPS
            elapsed = previous["minute"] + (current["minute"] - previous["minute"]) * easing(t / 0.81)
            self.cursor(canvas, elapsed)
            reveal(canvas, box(1080, 37, 1550, 91), current_counter, easing(t / 0.31))
            for side, i, field, start, end in moving:
                progress = easing((t - 0.06 * field) / 0.66)
                value = (start or 0) + ((end or 0) - (start or 0)) * progress
                opacity = 1
                if start is None:
                    opacity = easing((t - 0.06 * field) / 0.43)
                elif end is None:
                    opacity = 1 - easing(t / 0.66)
                self.bar(canvas, side, i, field, value, opacity)
            for dest, code, side in arrows:
                glyph = self.arrow(code) if code >= 0 else self.base.crop(dest)
                reveal(canvas, dest, glyph, easing((t - 0.48 - side * 0.035) / 0.42), drift=6)
            shown = list(score(previous))
            for j, ms in enumerate(goals):
                side, dest, icon = self.icons[ms]
                shown[side] += 1
                amount = easing((t - 0.25 - 0.68 * j) / 0.40)
                reveal(canvas, dest, icon, amount, drift=-4, vertical=True)
                reveal(canvas, box(685, 3, 915, 113), self.number(*shown), amount, drift=-7, vertical=True)
            return canvas

        return hold, frame


def render(tag):
    out = root()
    plate = Plate(tag)
    name = tag + "_trend"
    file = out / "video" / (name + ".mp4")
    tmp = out / "scratch" / (name + ".partial.mp4")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1440",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-filter_threads",
        "1",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        "-tune",
        "animation",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    cues = []
    total = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:

        def output(im, n=1):
            nonlocal total
            data = im.tobytes()
            for _ in range(n):
                encoder.stdin.write(data)
            total += n

        try:
            _, initial = plate.transition(1)
            output(initial(0), FPS)
            for i, entry in enumerate(plate.states[1:], 1):
                hold, draw = plate.transition(i)
                cues.append(
                    {
                        "batch": i - 1,
                        "minute": entry["minute"],
                        "start_frame": total,
                        "end_frame": total + hold - 1,
                        "seen": entry["seen"],
                        "score": score(entry),
                    }
                )
                # Freeze the settled state briefly at a goal or a phase boundary.
                for j in range(hold):
                    picture = draw(j)
                    output(picture)
                if i % 5 == 0:
                    print(name, i, entry["minute"], total, flush=True)
            # The after-extra-time result appears only on the closing reference plate.
            output(picture, 45)
            for j in range(1, 37):
                output(Image.blend(picture, plate.final, easing(j / 36)))
            output(plate.final, 150)
        finally:
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg failed to encode " + name)
    stream = probe(tmp)
    if (
        (stream["width"], stream["height"]) != SIZE
        or int(stream["nb_frames"]) != total
        or stream["avg_frame_rate"] != "60/1"
    ):
        raise RuntimeError(stream)
    tmp.replace(file)
    dump(name, {"frames": total, "fps": FPS, "cues": cues, "stream": stream, "sha256": checksum(file)})
    print(name, stream, flush=True)


def probe(path):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,codec_name,pix_fmt,avg_frame_rate,duration,nb_frames",
            "-of",
            "json",
            str(path),
        ]
    )
    return json.loads(raw)["streams"][0]


def check_movies():
    """Decode both files and compare every settled batch (plus the end plate) to the ledger."""
    from PIL import ImageChops, ImageStat

    from v2_engine.action_lab import load_json

    out = root()
    report = {}
    for tag in ("semi", "final"):
        movie = out / "video" / (tag + "_trend.mp4")
        expected = load_json(out / "checks" / (tag + "_trend.json"))
        stream = probe(movie)
        assert stream == expected["stream"] and checksum(movie) == expected["sha256"]
        assert stream["codec_name"] == "h264" and stream["pix_fmt"] == "yuv420p"
        assert int(stream["nb_frames"]) == expected["frames"] and stream["avg_frame_rate"] == "60/1"
        assert (stream["width"], stream["height"]) == SIZE
        plate = Plate(tag)
        cues = expected["cues"]
        assert len(cues) == 32
        frames = [c["end_frame"] for c in cues] + [expected["frames"] - 1]
        expression = "+".join(f"eq(n\\,{n})" for n in frames)
        width, height = 800, 600
        args = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "1",
            "-i",
            str(movie),
            "-filter_threads",
            "1",
            "-vf",
            f"select={expression},scale={width}:{height}:in_color_matrix=bt709:in_range=tv:out_range=pc:flags=lanczos+accurate_rnd+full_chroma_int",
            "-fps_mode",
            "vfr",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
        errors = []
        with subprocess.Popen(args, stdout=subprocess.PIPE) as video:
            for index in range(len(frames)):
                raw = video.stdout.read(width * height * 3)
                image = Image.frombytes("RGB", (width, height), raw)
                if index == len(cues):
                    wanted = plate.final
                else:
                    state = plate.states[index + 1]
                    cue = cues[index]
                    assert cue["batch"] == index and cue["seen"] == state["seen"]
                    assert cue["minute"] == state["minute"] and cue["score"] == list(score(state))
                    hold, draw = plate.transition(index + 1)
                    assert hold == cue["end_frame"] - cue["start_frame"] + 1
                    wanted = draw(hold - 1)
                difference = ImageChops.difference(
                    image, wanted.resize(image.size, Image.Resampling.LANCZOS)
                )
                errors.append(float(np.mean(ImageStat.Stat(difference).mean)))
                if index in (4, 11, 25, 27, 28, 32):
                    image.save(out / "scratch" / f"{tag}_encoded_{index}.png")
            extra = video.stdout.read(1)
            status = video.wait()
            if status or extra:
                raise RuntimeError("Unexpected batch count or incomplete video decode")
        assert max(errors) < 3, errors
        report[tag] = {
            "batches": len(cues),
            "checked_frames": len(frames),
            "max_mean_rgb_error": max(errors),
            "sha256": expected["sha256"],
            "stream": stream,
        }
        print("Decoded", tag, len(frames), "states", round(max(errors), 3), flush=True)
    dump("video_check", report)
