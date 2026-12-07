#!/usr/bin/env python3
"""Redraw training_curve.png of finished paper_rl runs from training_curve.csv + results.json (2026-10-11:
step axis fixed to [0, total steps], trailing-mean smoothing that starts at the first episode; v7.1: quality panels
follow the run's objective -- AR / D / AR+D+J -- with ckpt_eval.json's validation points).
    .venv/bin/python src/scripts/replot_curves.py [--since 2026-10-01]
"""
import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))


def one(d: Path):
    from paper_rl.train import algo_label, curve_history, plot_curve
    try:
        r = json.loads((d / "results.json").read_text())
        with open(d / "training_curve.csv") as f:
            rows = [tuple(float(x) for x in row) for row in list(csv.reader(f))[1:]]
        tr, res = r["training"], r.get("resumed")
        start = int(res["at_step"]) if res else 0
        title = (f"{algo_label(r["algo"])} — {r["scenario"].upper()} — " + (f"objective={r["objective"]} — " if r.get("objective") else "") + f"reward={r["reward_mode"]} — {tr['total_steps']:,} steps"
                 + (f" (resumed at {start:,})" if res else ""))
        ck = json.loads((d / "ckpt_eval.json").read_text())["steps"] if (d / "ckpt_eval.json").exists() else None
        plot_curve(rows, r["ilp"]["ar"], d / "training_curve.png", title, history=curve_history(d) if res else None,
                   x_max=tr["total_steps"], objective=r.get("objective"), ckpt=ck)
        return None
    except Exception as e:
        return f"{d}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="")
    ap.add_argument("--under", default="", help="only runs below this results/ subdirectory, e.g. latency_full_25m")
    a = ap.parse_args()
    dirs = []
    for p in (ROOT / "results" / a.under).rglob("training_curve.csv"):
        try:
            r = json.loads((p.parent / "results.json").read_text())
        except (OSError, json.JSONDecodeError):
            continue                                   # still training, or not a paper_rl run
        if "training" in r and "ilp" in r and "reward_mode" in r and r.get("created_at", "") >= a.since:
            dirs.append(p.parent)
    with Pool(16) as pool:
        errs = [e for e in pool.map(one, dirs) if e]
    print(f"replotted {len(dirs) - len(errs)}/{len(dirs)}")
    for e in errs[:20]:
        print("  ", e)


if __name__ == "__main__":
    main()
