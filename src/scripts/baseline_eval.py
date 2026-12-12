#!/usr/bin/env python3
"""Run the Xu et al. (2020) baselines (paper_rl.baselines) on the test set, in the format of latency_rl_eval.

    .venv/bin/python src/scripts/baseline_eval.py [--methods nearest,ffd_pt,bfd_pt,tsp_ar_d,tsp_ar_al]
                                                  [--scen lt,eq,gt] [--n 1000] [--workers 48] [--out results/baselines]

Test instances: ids 0..n-1 of data/testset_v6.0.4/<scen>.json, latency inputs seeded as in latency_ar_study ("test"),
exact optima of all three schemes from results/latency_ar_study/test_<scen>.csv. TSP is seeded per instance
(seed = instance id), so a rerun reproduces it.

Writes <out>/per_instance.csv (one row per method, scenario, instance: completed = every service placed with no
violation; AR, D_km, J of the placement when completed; the exact AR-only / Latency-only / Combined values; wall ms)
and <out>/summary.csv / summary.md (rates over all instances, means over completed instances).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))


def run_chunk(job: tuple) -> list[dict]:
    from paper_rl import latency as LAT
    from paper_rl.baselines import METHODS
    from latency_ar_study import evaluate
    from latency_rl_eval import exact_rows
    scen, methods, ids, w_ar = job
    LAT.set_weight(w_ar)                                   # J and the Combined optimum of this weight
    insts = json.loads((ROOT / "data" / "testset_v6.0.4" / f"{scen}.json").read_text())
    ex = exact_rows(scen, max(ids) + 1, "test")
    ends = LAT.endpoints(scen, "test")
    rows = []
    for i in ids:
        inst = insts[i]
        c, e, conf = inst["ECUs"], inst["SVCs"], [list(s) for s in inst["conflict_sets"]]
        W, _ = LAT.instance_latency(inst, scen, "test", i)
        for meth in methods:
            fn = METHODS[meth]
            t0 = time.perf_counter()
            alloc = fn(c, e, conf, W, seed=i) if meth.startswith("tsp") else fn(c, e, conf, W)
            ms = 1000 * (time.perf_counter() - t0)
            placed = all(n >= 0 for n in alloc)
            ev = evaluate(alloc, c, e, conf, W) if placed else None
            done = bool(ev and ev["feasible"])
            r = {"method": meth, "scenario": scen.upper(), "instance": i, "completed": done, "all_placed": placed,
                 "violated": bool(placed and not ev["feasible"]),
                 "cap_violated": bool(placed and not ev["capacity_ok"]), "priv_violated": bool(placed and not ev["privacy_ok"]),
                 "AR": round(ev["AR"], 8) if done else "", "D_km": round(ev["D_km"], 8) if done else "",
                 "J": round(LAT.j_value(ev["AR"], ev["D_km"], ends[i]), 8) if done else ""}
            for s, tag in (("AR-only", "ar"), ("Latency-only", "lat"), ("Combined", "joint")):
                r[f"exact_{tag}_AR"], r[f"exact_{tag}_D_km"] = ex[(i, s)]["AR"], ex[(i, s)]["D_km"]
            r["exact_joint_J"] = round(LAT.j_value(r["exact_joint_AR"], r["exact_joint_D_km"], ends[i]), 8)
            r["ms"] = round(ms, 3)
            r["alloc"] = json.dumps(alloc)
            rows.append(r)
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    keys = sorted({(r["method"], r["scenario"]) for r in rows}, key=lambda k: (k[0], "LT EQ GT".split().index(k[1])))
    for meth, scen in keys:
        rs = [r for r in rows if r["method"] == meth and r["scenario"] == scen]
        ok = [r for r in rs if r["completed"]]
        f = lambda k: np.array([float(r[k]) for r in ok])
        s = {"method": meth, "scenario": scen, "n": len(rs), "n_completed": len(ok),
             "completion_pct": 100 * len(ok) / len(rs), "violation_pct": 100 * np.mean([r["violated"] for r in rs]),
             "cap_violation_pct": 100 * np.mean([r["cap_violated"] for r in rs]),
             "priv_violation_pct": 100 * np.mean([r["priv_violated"] for r in rs]),
             "unplaced_pct": 100 * np.mean([not r["all_placed"] for r in rs])}
        if ok:
            ar, d = f("AR"), f("D_km")
            s.update({"AR_pct": 100 * ar.mean(), "D_km": d.mean(), "J": f("J").mean(),
                      "ar_gap_pct": 100 * np.mean((f("exact_ar_AR") - ar) / f("exact_ar_AR")),
                      "lat_gap_pct": 100 * np.mean((d - f("exact_lat_D_km")) / f("exact_lat_D_km")),
                      "j_gap": float(np.mean(f("exact_joint_J") - f("J"))),
                      "j_gap_rel_pct": 100 * float(np.mean((f("exact_joint_J") - f("J")) / f("exact_joint_J")))})
        s["ms_mean"] = float(np.mean([r["ms"] for r in rs]))
        out.append(s)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", default="nearest,ffd_pt,bfd_pt,tsp_ar_d,tsp_ar_al")
    ap.add_argument("--scen", default="lt,eq,gt")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--w-ar", type=float, default=0.5, help="weight of AR in J (v8.1 main line: 0.3)")
    ap.add_argument("--out", default="results/baselines")
    a = ap.parse_args()
    methods = a.methods.split(",")
    jobs = [(s, methods, list(range(k, min(k + a.chunk, a.n))), a.w_ar) for s in a.scen.split(",") for k in range(0, a.n, a.chunk)]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for k, rr in enumerate(pool.map(run_chunk, jobs), 1):
            rows += rr
            if k % max(1, len(jobs) // 20) == 0 or k == len(jobs):
                print(f"[{time.time() - t0:7.0f} s] {k}/{len(jobs)} chunks", flush=True)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    summ = summarize(rows)
    for name, rr in (("per_instance.csv", rows), ("summary.csv", summ)):
        with open(out / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rr[0]) if name != "summary.csv" else
                               list(dict.fromkeys(k for s in rr for k in s)))
            w.writeheader()
            w.writerows(rr)
    fmt = lambda s, k, p: f"{s[k]:.{p}f}" if k in s else "-"
    md = ["| 方法 | 场景 | 完整可行 | 违规 | 未放完 | AR % | AR gap % | D km | lat gap % | J | J gap % | ms |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summ:
        md.append(f"| {s['method']} | {s['scenario']} | {s['completion_pct']:.1f}% | {s['violation_pct']:.1f}% | "
                  f"{s['unplaced_pct']:.1f}% | {fmt(s, 'AR_pct', 2)} | {fmt(s, 'ar_gap_pct', 2)} | {fmt(s, 'D_km', 3)} | "
                  f"{fmt(s, 'lat_gap_pct', 2)} | {fmt(s, 'J', 3)} | {fmt(s, 'j_gap_rel_pct', 2)} | {s['ms_mean']:.1f} |")
    md += ["", "gap 都相对各自单目标 ILP：AR gap 对 AR-only 精确解（相对 %），lat gap 对 Latency-only 精确解（相对 %），"
           f"J gap 对 Combined 精确解（相对 %，w_ar = {a.w_ar:g}）；只统计完整可行的实例，比例按全部实例。"]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
