"""Offline check of the private course add-on. Requires only Python's standard library."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) == 2 else Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "04_结果与核验"
MODELS = ROOT / "05_代码" / "models"


def load(name):
    return json.loads((EVIDENCE / (name + ".json")).read_text(encoding="utf8"))


def rows(name):
    with (EVIDENCE / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def hashes():
    entries = {}
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        signature, name = line.split("  ", 1)
        location = (ROOT / name).resolve()
        assert ROOT in location.parents and location not in entries, name
        assert digest(location) == signature, name
        entries[location] = signature
    assert entries
    print(f"文件校验通过，共 {len(entries)} 份。")


def check_cohorts():
    all_rows = rows("cohorts")
    assert [r["fold"] for r in all_rows] == ["train", "valid", "test", "final", "all"]
    total = {k: int(v) for k, v in all_rows[-1].items() if k != "fold"}
    for k, v in total.items():
        assert sum(int(r[k]) for r in all_rows[:-1]) == v
    for r in all_rows:
        a = {k: int(v) for k, v in r.items() if k != "fold"}
        assert a["input"] == a["observed"] + a["unknown"]
        assert a["observed"] == a["own"] + a["failure"]
        assert a["own"] == a["receiver"] + a["own_not_ranked"]
        assert a["failure"] == a["opponent"] + a["out"] + a["contest"]
    assert [
        total[k] for k in ("games", "input", "observed", "own", "failure", "receiver", "unknown")
    ] == [64, 48096, 46009, 39508, 6501, 39256, 2087]
    assert sum(int(r["n"]) for r in rows("receiver_evidence")) == total["receiver"]
    assert sum(int(r["across"]) for r in rows("receiver_evidence")) == total["stitched_receiver"]
    direct = [r for r in rows("next_recorded_event") if r["fold"] == "all"]
    assert sum(int(r["n"]) for r in direct) == total["unknown"]
    assert sum(int(r["adverse"]) for r in direct) == 768
    assert total["contest_no_team"] + total["short_added"] == 160
    assert load("evidence")["reconciled"] == total["observed"]
    assert [
        int(rows("tactical_routes")[-1][k]) for k in ("n", "inside", "around", "not_classified")
    ] == [39256, 1740, 1599, 35917]
    print("样本核对通过。46,009 脚结果可判，39,256 脚可排接球人，2,087 脚保留未知。")


def check_metrics():
    predictions = rows("predicted_options")
    assert len(predictions) == len({r["sample_id"] for r in predictions}) == 8300
    for r in predictions:
        assert int(r["release"]) - int(r["frame"]) == 6
        top = [float(r[k]) for k in ["p1", "p2", "p3"]]
        assert top == sorted(top, reverse=True)
        assert len({int(r[k]) for k in ["passer", "shirt1", "shirt2", "shirt3"]}) == 4
        p = top + [float(r[k]) for k in ("p_other", "p_loss")]
        assert min(p) >= 0 and abs(sum(p) - 1) < 1e-8
        if r["rank"] and int(float(r["rank"])) <= 3:
            assert int(float(r["receiver"])) == int(r["shirt" + str(int(float(r["rank"])))])
    test = [r for r in predictions if r["fold"] == "test"]
    known = [r for r in test if r["actual"] != "unknown"]
    ranks = [int(float(r["rank"])) for r in test if r["rank"]]
    observed = [int(r["actual"] != "own") for r in known]
    assert (len(test), len(known), sum(observed), len(ranks)) == (7633, 7304, 992, 6288)
    first = ranks.count(1)
    two = first + ranks.count(2)
    s = load("summary")
    assert (first, two) == (s["mlp"]["first"], s["mlp"]["two"]) == (3343, 4667)
    brier = mean((float(r["p_loss"]) - x) ** 2 for r, x in zip(known, observed))
    assert abs(brier - s["mlp"]["failure"]["brier"]) < 1e-9
    for name in ["lr", "mlp"]:
        matches = [r for r in rows("by_match") if r["method"] == name]
        assert len(matches) == len({r["game_id"] for r in matches}) == 10
        for key in ["first", "two", "n"]:
            assert sum(int(r[key]) for r in matches) == s[name][key]
    curve = rows("ablation")
    assert [int(x["features"]) for x in curve] == [3, 6, 10, 11]
    assert round(100 * (float(curve[2]["mlp_top1"]) - float(curve[1]["mlp_top1"])), 2) == 12.01
    deciles = [r for r in rows("risk_deciles") if r["sample"] == "known"]
    assert sum(int(r["failed"]) for r in deciles) == sum(observed)
    assert sum(int(r["n"]) for r in deciles) == len(known)
    print(
        f"测试集首选命中率 {first / len(ranks):.2%}，前二命中率 {two / len(ranks):.2%}，传丢概率 Brier 分数 {brier:.5f}。"
    )


def value(model, row):
    # Spark's column-major weights. Read the two output logits as one difference.
    nin, width, nout = model["layers"]
    assert [nin, width, nout] == [11, 16, 2]
    params = model["weights"]
    x = []
    for j, col in enumerate(model["columns"]):
        z = (float(row[col]) - model["mean"][j]) / model["scale"][j]
        x.append(max(-8, min(8, z)))
    out = params[-1] - params[-2]
    for k in range(width):
        u = params[nin * width + k] + sum(t * params[j * width + k] for j, t in enumerate(x))
        start = (nin + 1) * width + 2 * k
        out += (params[start + 1] - params[start]) / (1 + math.exp(-u))
    return out


def models():
    def model_file(name):
        return json.loads((MODELS / (name + ".json")).read_text(encoding="utf8"))

    info = model_file("run")
    fits = rows("spark_fits")
    assert len(info["completed"]) == len(fits) == 32
    assert sum(r["native_reload"] == "True" for r in fits) == 8
    assert info["application"] == load("colab_verified")["application"]
    for title, path in [
        ("trainer", "v2_pass_direct_fit.py"),
        ("common", "v2_pass_fit.py"),
        ("features", "v2_pass_direct_design.py"),
    ]:
        assert digest(ROOT / "05_代码" / "scripts" / path) == info[title]
    for tag in info["completed"]:
        m = model_file(tag)
        assert m["app"] == info["application"]
        assert info["data"][m["task"]] == m["input_digest"]
        assert m["max_error"] < 1e-6
        if m["native_reload"]:
            assert list((MODELS / "native" / tag / "data").glob("*.parquet"))
    heads = model_file("inference")

    def score(task, row):
        spec = heads[task]
        assert [m["seed"] for m in spec["models"]] == [17, 29, 43]
        return spec["scale"] * mean(value(m, row) for m in spec["models"])

    global_vars = {r["field"]: r["value"] for r in rows("example_global_inputs")}
    q = 1 / (1 + math.exp(-score("failure", global_vars)))
    options = rows("example_option_inputs")
    weights = [math.exp(score("receiver", r)) for r in options]
    probs = [(1 - q) * v / sum(weights) for v in weights]
    fourth = load("final_five")[3]
    assert [int(r["shirt"]) for r in options] == fourth["mates"]
    assert max(abs(u - v) for u, v in zip(probs + [q], fourth["joint"] + [fourth["parts"][-1]])) < 1e-6
    best = sorted(zip(probs, fourth["mates"]), reverse=True)[:3]
    print(
        "32 次拟合通过核验。第 4 脚独立重算为 "
        + "、".join(f"{k} 号 {v:.2%}" for v, k in best)
        + f"，其余 {1 - q - sum(v for v, _ in best):.2%}，传丢 {q:.2%}。"
    )


def playback():
    timing = load("timing")
    frames = rows("latency_frames")
    assert timing["n"] == len(frames) == timing["frames"] * timing["trials"]
    for group, take in [("all", frames), ("scored", [r for r in frames if r["status"] == "scored"])]:
        for k in ["finish_ms", "compute_ms"]:
            samples = sorted(float(r[k]) for r in take)
            ref = timing[group + "_" + k]
            pos = 0.95 * (len(samples) - 1)
            j = int(pos)
            p95 = samples[j] + (pos - j) * (samples[j + 1] - samples[j])
            assert abs(p95 - ref["p95"]) < 1e-8 and min(samples) >= 0
            assert sum(t > timing["frame_ms"] for t in samples) == ref["over_frame"]
    probe = load("microbatch")
    assert sum(probe["rows"]) == probe["n"] == 369 and len(probe["trigger_ms"]) == 13
    assert timing["model_parity"]["n"] == 14906 and timing["max_stream_error"] < 1e-6
    movie = ROOT / "03_动态视频" / "final_attack_40s.mp4"
    receipt, film = load("movie_check"), load("film")
    assert digest(movie) == receipt["sha256"] == film["sha256"]
    assert film["left_content"] == "broadcast" and film["left"][2:] == film["right"][2:] == [896, 504]
    assert film["info"]["duration"] == "40.000000" and receipt["frames_verified"] == 1200
    assert not receipt["analysis_adjacent_closer"] and not receipt["adjacent_closer"]
    assert len(load("final_five")) == 5
    for p in load("final_five"):
        assert sum(p["tenths"]) == 1000 and abs(sum(p["parts"]) - 1) < 1e-10
    original = []
    nxt = 0
    for line in rows("video_timeline"):
        assert int(line["first_output"]) == nxt
        nxt = int(line["last_output"]) + 1
        if line["mode"] == "original":
            assert int(line["first_output"]) == nxt - 1
            original.append(int(line["source"]))
    assert nxt == 1200 and original == list(range(67872, 68241))
    print(
        f"时延核对通过，{len(frames):,} 帧中 {timing['all_finish_ms']['over_frame']} 帧超时。视频 40 秒，左侧转播，27.7 秒开始连续回放。"
    )


def figures():
    def check(folder, count, size):
        files = list((ROOT / folder).glob("*.png"))
        assert len(files) == count
        for p in files:
            with p.open("rb") as stream:
                h = stream.read(24)
            assert h[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", h[16:24]) == size, p

    check("02_静态图", 3, (3200, 1800))
    files = sorted((ROOT / "02_静态图").glob("*.png"))
    assert [x.stem for x in files] == sorted(x.stem for x in (ROOT / "05_代码/矢量图").glob("*.svg"))
    render = load("geometry")
    assert not render["errors"] and len(render["results"]) == 3
    assert all(not r["clashes"] and not r["out"] for r in render["results"])
    for doc in ("Spark机器学习实验报告", "世界杯Spark实验报告_完整版"):
        prefix = ROOT / "01_报告" / doc
        assert prefix.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
        with ZipFile(prefix.with_suffix(".docx")) as z:
            assets = [
                hashlib.sha256(z.read(n)).hexdigest()
                for n in z.namelist()
                if n.startswith("word/media/")
            ]
            assert all(digest(p) in assets for p in files)
            contents = z.read("word/document.xml").decode()
            assert all(text in contents for text in ["53.16%", "74.22%", "29.72%", "57.56%", "第 4 脚"])
            if (ROOT / "01_报告/传球选择实验方案.docx").is_file():
                assert "9.4　决赛第二球" in contents and "9.5　从赛后复盘到逐帧推断" in contents
                assert "模型比较与传丢判定" not in contents and "表 10　按每秒" not in contents
                assert "18%" in contents and "表 9　按每秒" in contents
    plan = ROOT / "01_报告/传球选择实验方案.docx"
    if plan.exists():
        assert plan.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
        with ZipFile(plan) as archive:
            content = archive.read("word/document.xml").decode()
            assert all(word in content for word in ("39,256", "6,288", "18%", "31,727"))
    print("交接包图表、实验报告及配套文件核验通过。")


def check_alerts():
    records = rows("alert_predictions")
    valid = [r for r in records if r["fold"] == "valid"]
    test = [r for r in records if r["fold"] == "test"]
    assert len(valid) == 6335 and len(test) == 7304
    assert not set(r["game_id"] for r in valid) & set(r["game_id"] for r in test)
    for method in ["lr", "mlp"]:
        field = method + "_probability"

        def confusion(part, cutoff):
            predicted = [r for r in part if float(r[field]) >= cutoff]
            return len(predicted), sum(r["actual"] != "own" for r in predicted)

        grid = []
        for k in range(1, 100):
            total, correct = confusion(valid, k / 100)
            grid.append((2 * correct / (907 + total), correct / max(1, total), k / 100))
        cutoff = max(grid)[2]
        expected = load("alerts")[method]["validation_f1"]
        predicted, correct = confusion(test, cutoff)
        assert (cutoff, predicted, correct) == (
            expected["threshold"],
            expected["flagged"],
            expected["tp"],
        )
        assert abs(correct / predicted - expected["precision"]) < 1e-9
        assert abs(correct / 992 - expected["recall"]) < 1e-9
    assert (predicted, correct) == (1921, 571)
    assert (
        sum(
            int(r["improvement"] and float(r["improvement"]) > 0)
            for r in rows("direction_by_match")
            if r["fold"] == "valid" and r["metric"] == "brier"
        )
        == 7
    )
    assert load("route_rebuild")["replayed"] == 39256
    print(f"传丢精确率 {correct / predicted:.2%}，召回率 {correct / 992:.2%}。")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请使用普通模式运行，不要传入 -O")
    hashes()
    check_cohorts()
    check_metrics()
    check_alerts()
    models()
    playback()
    figures()
