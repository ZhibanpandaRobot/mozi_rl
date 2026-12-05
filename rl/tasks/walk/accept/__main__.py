"""Walk acceptance on CPU: native MuJoCo + BAM HD1910M, graded against suite.SPEC.

    python -m rl.tasks.walk.accept rl/runs/walk_inputs/walk.onnx --out rl/runs/accept_walk --workers 8
    python -m rl.tasks.walk.accept --summary rl/runs/accept_walk [other_out ...]

For each ankle gap (rigid, gap3, gap51) it runs the 20 graded cases (plus start / reverse diagnostics) with the
fw1130 measured latency trace and with fixed 12 / 16 / 20 ms, then a standing kick test. Each <profile>_<gap>
directory gets cases.jsonl, report.md and summary.json; the output root gets kick.md and summary.md.
"""

import argparse
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np

from . import suite
from .env import GAPS

SUBDIRS = ("trace_rigid", "trace_gap3", "trace_gap51", "fixed_rigid", "fixed_gap3", "fixed_gap51")


def kick_report(rows, path):
    lines = [
        "# 站立踢击",
        "",
        "站立 2 s 后给机身一个速度冲量，列出之后每 2 s 窗口的俯仰（侧向踢为横滚）峰峰值，单位度。数值逐窗下降说明能稳住。",
        "",
        "| 间隙 | 延迟 | 冲量 m/s | 轴 | 2–4 s | 4–6 s | 6–8 s | 8–10 s | 10–12 s | 摔倒 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        cells = " | ".join("—" if v is None else f"{v:.1f}" for v in r["p2p_deg"])
        fell = f"@{r['fell_at']:.1f}s" if r["fell_at"] is not None else ""
        lines.append(f"| {r['gap']} | {r['lat']} ms | {tuple(r['kick'])} | {r['axis']} | {cells} | {fell} |")
    path.write_text("\n".join(lines) + "\n")


def _load(d):
    path = d / "cases.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else None


def summary(dirs):
    """Pass / fall table over SUBDIRS, then speed tracking per case, for one or more output roots."""
    lines = ["## 通过数 / 摔倒数", "", "| 输出 | " + " | ".join(SUBDIRS) + " |", "|---" * (len(SUBDIRS) + 1) + "|"]
    for d in dirs:
        cells = []
        for s in SUBDIRS:
            rows = _load(d / s)
            graded = [r for r in rows or () if r["kind"] not in suite.DIAG_KINDS]
            if not graded:
                cells.append("—")
                continue
            passed = sum(not r["fails"] for r in graded)
            falls = sum(bool(r["result"].get("fell")) for r in graded)
            cells.append(f"{passed}/{len(graded)} 摔{falls}")
        lines.append(f"| {d.name} | " + " | ".join(cells) + " |")
    for sub in ("trace_rigid", "trace_gap51", "fixed_gap51"):
        table = {}
        for d in dirs:
            groups = {}
            for r in _load(d / sub) or ():
                if r["kind"] not in ("speed", "dir") or r["result"].get("fell"):
                    continue
                c, res = r["cmd"], r["result"]
                i = int(np.argmax(np.abs(c)))
                ratio = (res["vx"], res["vy"], res["wz"])[i] / c[i]
                gait = res.get("gait")
                arm = np.mean([gait[f"arm_{s}"]["actual_p2p_deg"] for s in ("right", "left")]) if gait else np.nan
                groups.setdefault(r["name"], []).append((ratio, res["step_hz"], arm))
            table[d.name] = groups
        names = sorted({n for g in table.values() for n in g})
        if not names:
            continue
        lines += [
            "",
            f"## {sub}：实际 / 指令、步频、肩摆峰峰值（未摔倒的种子均值）",
            "",
            "| 用例 | " + " | ".join(table) + " |",
            "|---" * (len(table) + 1) + "|",
        ]
        for n in names:
            cells = []
            for g in table.values():
                v = np.array(g.get(n, [(np.nan,) * 3])).mean(0)
                arm = "—" if np.isnan(v[2]) else f"{v[2]:.1f}°"
                cells.append(f"{v[0]:.2f} · {v[1]:.2f} Hz · {arm}")
            lines.append(f"| {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("onnx", nargs="?", type=Path, help="Walk ONNX export (63 inputs, 18 outputs)")
    parser.add_argument("--out", type=Path, help="New output directory")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=2, help="Seed 0 is nominal; others randomize the robot")
    parser.add_argument("--lats", default="12,16,20", help="Fixed command latencies in ms")
    parser.add_argument("--profiles", default="trace,fixed", help="Latency profiles: trace (fw1130), fixed")
    parser.add_argument("--gaps", default=",".join(GAPS), help=f"Ankle gaps from {list(GAPS)}")
    parser.add_argument("--kinds", help="Only these case kinds (speed,stand,stop,start,reverse,dir,robust)")
    parser.add_argument("--quick", action="store_true", help="Three speeds, no dir / robust cases")
    parser.add_argument("--no-kick", action="store_true", help="Skip the standing kick test")
    parser.add_argument("--raw", action="store_true", help="Save seed-0 time series of key cases under raw/")
    parser.add_argument("--summary", nargs="+", type=Path, metavar="OUT", help="Only print the table of finished runs")
    args = parser.parse_args()
    if args.summary:
        print(summary(args.summary), end="")
        return
    if not args.onnx or not args.out:
        parser.error("ONNX and --out are required")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty")
    gaps = args.gaps.split(",")
    profiles = args.profiles.split(",")
    if not set(gaps) <= set(GAPS) or not set(profiles) <= {"trace", "fixed"}:
        parser.error("Unknown gap or latency profile")
    onnx = str(args.onnx.resolve())
    kinds = set(args.kinds.split(",")) if args.kinds else None
    fixed = tuple(int(x) for x in args.lats.split(","))
    started = time.time()
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for gap in gaps:
            for profile in profiles:
                lats = ("fw1130",) if profile == "trace" else fixed
                out = args.out / f"{profile}_{gap}"
                out.mkdir(parents=True)
                raw = None
                if args.raw:
                    raw = out / "raw"
                    raw.mkdir()
                todo = suite.cases(lats, args.seeds, args.quick, kinds)
                for case in todo:
                    case["raw"] = case["lat"] == lats[0]
                rows = []
                with (out / "cases.jsonl").open("w") as fh:
                    for row in pool.imap_unordered(suite.run_case, [(onnx, gap, c, raw) for c in todo]):
                        rows.append(row)
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fh.flush()
                passed, total, falls = suite.report(rows, out, onnx, lats, gap)
                print(f"{out.name}: {passed}/{total} passed, {falls} falls ({time.time() - started:.0f} s)", flush=True)
        if not args.no_kick:
            todo = [(onnx, gap, lat, kv) for gap in gaps for lat in fixed for kv in suite.KICKS]
            kick_report(pool.map(suite.kick_case, todo), args.out / "kick.md")
    table = summary([args.out])
    (args.out / "summary.md").write_text(table)
    print(table, end="")



if __name__ == "__main__":
    main()
