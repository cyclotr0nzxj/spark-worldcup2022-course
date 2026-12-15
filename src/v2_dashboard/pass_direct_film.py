"""40-second, equal-panel analysis and original-speed replay. Local footage only."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from v2_dashboard.pass_tactics import STILLS, displace, font
from v2_dashboard.pass_video import broadcast, probe
from v2_engine import pass_direct as data
from v2_engine.action_lab import checksum, root
from v2_engine.pass_replay import FIRST, LAST, SHOT, read_packets
from v2_engine.pass_rolling import roster_numbers
from v2_lakehouse.compact import VISIBLE

W, H, FPS = 1920, 1080, 30
LEFT, RIGHT, TOP = 48, 976, 164
PW, PH = 896, 504
A = 2
PAPER, INK, SUB = "#FDFCF9", "#211B26", "#675F69"
RED, GREEN = "#DF174A", "#006F75"
GRASS, CHALK = "#EDF4F0", "#AEC1B9"
GOLD = "#E69C00"
ROSE = "#E7A0B2"
MINT = "#8FBFC2"
RULE = "#DFDDDC"
HOLD = {
    67900: 31,
    67935: 38,
    67946: 32,
    67965: 34,
    67997: 44,
    68036: 64,
    68141: 55,
    68213: 36,
    68240: 11,
}
MOVIE = "final_attack_40s.mp4"
PREVIEWS = [FIRST, 67900, 67935, 67946, 67965, 67997, 68036, 68072, 68141, 68184, 68213, LAST]


def plan():
    for f in range(FIRST, LAST + 1):
        half = 67906 <= f <= 67978 or 68030 <= f <= 68042 or 68148 <= f <= 68178
        yield f, "hold" if f in HOLD else "analysis", 1 + int(half) + HOLD.get(f, 0)
    for f in range(FIRST, LAST + 1):
        yield f, "original", 1


def word(d, x, y, s, size=28, col=INK, weight=1, anchor="lm", max_width=None):
    face = font(size, weight)
    if max_width is not None:
        assert face.getlength(s) <= max_width, (s, face.getlength(s), max_width)
    d.text((round(x), round(y)), s, font=face, fill=col, anchor=anchor)


def number(d, x, y, s, size=58, col=INK, anchor="lm"):
    word(d, x, y, s, size, col, 3, anchor)


def xy(point):
    return np.array([PW / 2 + 6.90 * point[0], PH / 2 - 6.90 * point[1]])


def px(p):
    return tuple(round(float(x) * A) for x in p)


def circle(d, p, r, color, edge=None, w=1):
    u, v = px(p)
    rr = round(r * A)
    d.ellipse((u - rr, v - rr, u + rr, v + rr), fill=color, outline=edge, width=round(A * w))


def stroke(d, points, color, w):
    if len(points) > 1:
        d.line([px(p) for p in points], fill=color, width=round(A * w), joint="curve")


def dashed(d, points, pen, w, dash=8, space=5):
    for start, end in zip(points, points[1:]):
        u = np.array(start)
        delta = np.array(end) - u
        length = float(np.linalg.norm(delta))
        if length < 0.001:
            continue
        for s in np.arange(0, length, dash + space):
            stroke(d, [u + delta * s / length, u + delta * min(s + dash, length) / length], pen, w)


@lru_cache(1)
def pitch():
    canvas = Image.new("RGB", (PW * A, PH * A), GRASS)
    d = ImageDraw.Draw(canvas)

    def rect(x, y, u, v):
        a, b = px(xy((x, y))), px(xy((u, v)))
        d.rectangle(tuple(map(min, a, b)) + tuple(map(max, a, b)), outline=CHALK, width=3)

    def arc(x, y, r, start=0, end=360):
        d.arc(px(xy((x - r, y + r))) + px(xy((x + r, y - r))), start, end, fill=CHALK, width=3)

    rect(-52.5, -34, 52.5, 34)
    stroke(d, [xy((0, -34)), xy((0, 34))], CHALK, 1.5)
    arc(0, 0, 9.15)
    circle(d, xy((0, 0)), 2.5, CHALK)
    for s in (-1, 1):
        rect(s * 36, -20.16, s * 52.5, 20.16)
        rect(s * 47, -9.16, s * 52.5, 9.16)
        rect(s * 52.5, -3.66, s * 54, 3.66)
        circle(d, xy((s * 41.5, 0)), 2.5, CHALK)
        arc(s * 41.5, 0, 9.15, *((143, 217) if s > 0 else (-37, 37)))
        for t in (-1, 1):
            start = {(-1, 1): 0, (1, 1): 90, (-1, -1): -90, (1, -1): 180}[s, t]
            arc(s * 52.5, t * 34, 1, start, start + 90)
    return canvas


@lru_cache(128)
def chip(shirt, visible):
    radius = 13.2 if visible else 12.2
    size = 32 * A
    image = Image.new("RGBA", (size, size))
    d = ImageDraw.Draw(image)
    side = RED if shirt > 0 else GREEN
    pale = ROSE if shirt > 0 else MINT
    circle(d, (16, 16), radius, side if visible else pale, "#FFFFFF", 1.25)
    face = font((18 if visible else 17) * A, 3)
    label = str(abs(shirt))
    x, y, u, v = d.textbbox((0, 0), label, font=face)
    d.text(
        (round((size - u - x) / 2), round((size - v - y) / 2)),
        label,
        font=face,
        fill="#FFFFFF" if visible else INK,
    )
    return image


def base():
    canvas = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(canvas)
    word(d, 48, 48, "2022 世界杯决赛", 26, SUB)
    word(d, 46, 110, "阿根廷的第二球", 52, INK, 2)
    word(d, 1280, 106, "阿根廷  →", 31, RED, 2, "rm")
    word(d, 1458, 106, "法国", 31, GREEN, 2, "rm")
    word(d, 1873, 106, "浅色为估计位置", 25, SUB, 1, "rm")
    return canvas


def broadcast_still(f, mark):
    source = Image.fromarray(broadcast()[f - FIRST])
    if mark and f in STILLS:
        for actor, (x, y) in STILLS[f].items():
            ring = Image.new("RGBA", (128, 54))
            d = ImageDraw.Draw(ring)
            d.ellipse((9, 10, 119, 44), outline="#1D261CB0", width=10)
            d.ellipse((9, 10, 119, 44), outline="#FFE379" if actor > 0 else "#E7FFFF", width=5)
            ring = ring.resize((64, 27), Image.Resampling.LANCZOS)
            source.paste(ring, (x - 32, y - 13), ring)
    return source.resize((PW, PH), Image.Resampling.LANCZOS)


def words(f):
    if f < 67900:
        return "由守转攻", "莫利纳在右路接应", "阿根廷从后场发起进攻。"
    if f < 67935:
        return "第 1 脚", "26 号会传给谁？", "9 号、7 号和 20 号的接球概率很接近。"
    if f < 67946:
        return "第 1 脚   ·   破线", "从中场防线穿过", "26 号从法国 7 号与 14 号之间送球，越过 3 人。"
    if f < 67965:
        return "第 2 脚", "20 号准备接应", "10 号梅西的接球概率最高。"
    if f < 67997:
        return "第 2 脚   ·   破线", "一脚传给梅西", "球从法国 8 号与 18 号之间穿过，又越过 2 人。"
    if f < 68036:
        return "第 3 脚", "梅西的近侧有接应", "9 号在边路接应，20 号继续沿中路前插。"
    if f < 68043:
        return (
            "第 4 脚   ·   出球前",
            "两人相差不到 1 个百分点",
            "法国 22 号逼近，9 号会选 10 号还是 20 号？",
        )
    if f < 68141:
        return (
            "第 4 脚   ·   向前传球",
            "9 号把球传给了 20 号",
            "实际接球人排第二，11 号在远侧拉开宽度。",
        )
    if f < 68148:
        return "第 5 脚", "20 号有了横传机会", "远侧的 11 号迪马利亚排在第一位。"
    if f < 68213:
        return "第 5 脚   ·   横传", "出球后继续前插", "11 号迎球，20 号无球跑向门前。"
    return "无球跑动   ·   冲入禁区", "20 号高速插上", "麦卡利斯特用 2.07 秒跑了 12.9 米。"


def probability_strip(d, event):
    x = RIGHT
    word(d, x, 742, f"{event['passer']} 号出球前 0.2 秒", 26, SUB)
    word(d, x + PW, 742, "接球与传丢概率", 26, SUB, 1, "rm")
    labels = [f"{k} 号" for k in event["shirts"]] + ["其余 7 人", "传丢"]
    for i, (name, p) in enumerate(zip(labels, event["tenths"], strict=True)):
        left = x + [0, 179, 354, 529, 742][i]
        col = RED if i == 0 else SUB if i == 3 else INK
        word(d, left, 834, name, 31, col, 2 if i != 3 else 1)
        number(d, left, 927, f"{p / 10:.1f}%", 59, col)
        d.line((left, 994, left + 148, 994), fill=RULE, width=4)
        d.line((left, 994, left + round(148 * p / 1000), 994), fill=col, width=5)
    d.line((x + 703, 811, x + 703, 995), fill=RULE, width=2)


def original_strip(d, f):
    word(d, LEFT, 772, "原速回放", 38, INK, 2)
    word(d, LEFT, 852, "5 脚传球，迪马利亚完成射门", 29, SUB)
    numbers = [26, 20, 10, 9, 20, 11]
    marks = [FIRST, 67952, 67978, 68032, 68147, 68200]
    last = max(i for i, k in enumerate(marks) if f >= k)
    for i, n in enumerate(numbers):
        x = RIGHT + 40 + 157 * i
        color = RED if i == last else INK if i < last else "#B8B1B8"
        if i:
            word(d, x - 79, 822, "→", 33, RED if i <= last else "#CFCBCD", 1, "mm")
        number(d, x, 819, str(n), 68, color, "mm")
    d.line((LEFT, 976, W - LEFT, 976), fill=RULE, width=3)
    d.line(
        (LEFT, 976, LEFT + round((W - 2 * LEFT) * (f - FIRST) / (LAST - FIRST)), 976), fill=RED, width=4
    )


class Reel:
    def __init__(self):
        out = data.out()
        roster, packets = read_packets()
        self.packets = {p["frame_num"]: p for p in packets}
        self.names = roster_numbers(roster)
        self.base = base()
        self.options = json.loads((out / "checks/final_five.json").read_text())
        review = json.loads((root() / "checks/reviewed_attack.json").read_text())
        self.crossings = [e["details"][0] for e in review["passes"] if e.get("mode") == "Through"]
        assert [(c["source_frame"], c["group_bypassed"]) for c in self.crossings] == [
            (67935, 3),
            (67965, 2),
        ]
        assert [
            (c["first"], c["last"], c["shirt"]) for c in review["runs"] if c["type"] == "box_crash"
        ] == [(68151, 68213, 20)]
        r = self.options[3]
        assert (
            r["shirts"][:2] == [10, 20] and r["rank"] == 2 and 0 < r["parts"][0] - r["parts"][1] < 0.01
        )
        self.place = {}
        self.raw = {}
        self.ball = {}
        self.seen = {}
        previous = {}
        gaps = []
        offsets = []
        edges = []
        for f, p in self.packets.items():
            people = dict(zip(self.names, map(xy, p["positions"])))
            seen = dict(zip(self.names, [v == VISIBLE for v in p["visibility"]]))
            ball = xy(p["ball_xyz"]) if f <= SHOT else None
            radii = {k: 13.2 if seen[k] else 12.2 for k in self.names}
            labels, previous, check = displace(people, ball, radii, previous)
            gaps.append(check["min_label_gap"])
            offsets.append(check["max_displacement"])
            for n, (x, y) in labels.items():
                edges.append(min(x, y, PW - x, PH - y) - radii[n])
            self.place[f], self.raw[f], self.ball[f], self.seen[f] = labels, people, ball, seen
        self.measure = {
            "min_gap_px": min(gaps),
            "max_displacement_px": max(offsets),
            "min_edge_px": float(min(edges)),
        }
        print(self.measure, flush=True)
        assert min(edges) > 0

    def tick(self, f):
        return next((a for a in reversed(self.options) if f >= a["frame"]), None)

    def field(self, f, plain=False):
        im = pitch().copy()
        d = ImageDraw.Draw(im)
        raw, labels, vis = self.raw[f], self.place[f], self.seen[f]
        if not plain:
            for crossing in self.crossings:
                pos = crossing["source_frame"]
                if pos - 8 <= f <= pos + 10:
                    points = [xy(p) for p in crossing["line_xy"]]
                    dashed(d, points, GREEN, 2.5)
            if f >= 68151:
                path = [self.raw[k][20] for k in range(68151, min(f, 68213) + 1)]
                stroke(d, path, "#FFFFFF", 6)
                stroke(d, path, RED, 3)
            if 68043 <= f < 68141:
                path = [self.raw[k][20] for k in range(max(68043, f - 29), f + 1)]
                stroke(d, path, ROSE, 3)
            rec = self.tick(f)
            if rec and rec["frame"] <= f <= rec["release"]:
                for shirt in rec["shirts"][:2]:
                    circle(d, labels[shirt], 18, None, "#D46882", 1.5)
        if f <= SHOT:
            history = [self.ball[i] for i in range(max(FIRST, f - (13 if plain else 22)), f + 1)]
            stroke(d, history, GOLD, 3)
        for n in self.names:
            if np.linalg.norm(labels[n] - raw[n]) > 14:
                stroke(d, [raw[n], labels[n]], "#907F86", 1.3)
                circle(d, raw[n], 2, INK)
        for n in self.names:
            mark = chip(n, vis[n])
            x, y = px(labels[n])
            im.paste(mark, (x - mark.width // 2, y - mark.height // 2), mark)
        if self.ball[f] is not None:
            circle(d, self.ball[f], 6.6, "#FFB31C", INK, 1.3)
        return im.resize((PW, PH), Image.Resampling.LANCZOS)

    def render(self, f, plain=False):
        image = self.base.copy()
        d = ImageDraw.Draw(image)
        image.paste(self.field(f, plain), (RIGHT, TOP))
        image.paste(broadcast_still(f, f in HOLD and not plain), (LEFT, TOP))
        if plain:
            original_strip(d, f)
        else:
            label, title, detail = words(f)
            word(d, LEFT, 742, label, 27, SUB, 1, max_width=PW)
            word(d, LEFT - 1, 842, title, 50, INK, 2, max_width=PW)
            word(d, LEFT, 941, detail, 30, SUB, 1, max_width=PW)
            event = self.tick(f)
            if event:
                probability_strip(d, event)
            else:
                word(d, RIGHT, 742, "5 脚传球", 27, SUB)
                word(d, RIGHT, 842, "从右路到左路", 50, INK, 2)
                word(d, RIGHT, 941, "出球前 0.2 秒，预测谁会接到球。", 30, SUB)
        return image


def previews(board):
    dest = data.out() / "figures" / "proof"
    dest.mkdir(exist_ok=True)
    for f in PREVIEWS + [68037]:
        original = f == 68037
        name = "original" if original else str(f)
        canvas = board.render(f, original)
        canvas.resize((1152, 648), Image.Resampling.LANCZOS).save(dest / (name + ".jpg"), quality=92)
        if f in (67935, 67965, 68036, 68213):
            canvas.save(data.out() / "figures" / f"moment_{f}.png")
    data.save(data.out() / "checks/placement.json", board.measure)


def movie(board):
    out = data.out()
    location = out / "replay" / MOVIE
    temp = out / "scratch" / MOVIE
    manifest = []
    counter = 0
    args = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        os.environ.get("FILM_THREADS", "2"),
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-color_primaries",
        "bt709",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv",
        str(temp),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as ffmpeg:
        for f, stage, n in plan():
            original = stage == "original"
            canvas = board.render(f, original)
            p = board.tick(f) if not original else None
            key = "" if not p else p["frame"]
            values = canvas.tobytes()
            for _ in range(n):
                ffmpeg.stdin.write(values)
            manifest.append([counter, counter + n - 1, round(counter / FPS, 4), f, stage, key])
            counter += n
            if f % 80 == 0:
                print("frame", counter, flush=True)
        ffmpeg.stdin.close()
        if ffmpeg.wait():
            raise RuntimeError("Encoding failed")
    assert counter == 1200 and manifest[369][:2] == [831, 831]
    info = probe(temp)
    assert (
        int(info["nb_frames"]) == counter
        and float(info["duration"]) == 40
        and info["pix_fmt"] == "yuv420p"
    )
    temp.replace(location)
    with (out / "derived" / "video_timeline.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["first_output", "last_output", "seconds", "source", "mode", "prediction_frame"])
        w.writerows(manifest)
    data.save(
        out / "checks/film.json",
        dict(
            info=info,
            sha256=checksum(location),
            left=[LEFT, TOP, PW, PH],
            left_content="broadcast",
            right_content="pitch",
            right=[RIGHT, TOP, PW, PH],
            holds=HOLD,
            original_begin=831,
            analysis_frames=831,
            original_frames=369,
            placement=board.measure,
        ),
    )
    print(info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    board = Reel()
    assert sum(n for _, _, n in plan()) == 1200
    previews(board)
    if args.render:
        movie(board)
