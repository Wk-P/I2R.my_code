#!/usr/bin/env python3
"""Per-instance J endpoints: the AR-only and Latency-only exact (ILP) solutions of every instance of a set.

    .venv/bin/python src/scripts/j_endpoints.py --set train --scen lt [--n 50000] [--workers 28]
    .venv/bin/python src/scripts/j_endpoints.py --set test --scen lt --combined     # Combined exact (max J), needs the endpoints

J spec (frozen 2026-12-09), per instance i with its own endpoints:
    AR_norm = (AR - AR_lat) / (AR_ar - AR_lat)        L_norm = (L - L_lat) / (L_ar - L_lat)     (L = D / v, propagation only)
    J = 0.5 * AR_norm + 0.5 * (1 - L_norm)             (both endpoints: J = 0.5)
_ar = the AR-only solution (max AR, ties -> lowest latency), _lat = the Latency-only solution (min latency, ties -> highest AR).

Output: results/j_endpoints/<set>_<scen>.jsonl (--combined: combined_<set>_<scen>.jsonl: AR, D_km, J, proven, alloc), one line per instance (appended; reruns skip ids already present).
Input seeds follow paper_rl.latency.input_seed(scen, set, position in the file), the same as PlacementEnv(lat_set=set).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))

FILES = {"train": "results/sup_diag/{scen}.json", "test": "data/testset_v6.0.4/{scen}.json",
         "calib": "data/valset_v6.1.0/{scen}.json"}
from paper_rl import latency as _LAT  # noqa: E402
OUT = _LAT.ENDPOINT_DIR   # results/j_endpoints (LAT_DIST=euclid) or results/j_endpoints_l1 (LAT_DIST=manhattan)


def one(job):
    import latency_ar_study as S
    scen, which, idx, inst = job
    r = S.run_instance((scen, which, idx, inst, None, ("AR-only", "Latency-only")))
    a, l = r["schemes"]["AR-only"], r["schemes"]["Latency-only"]
    return {"instance": idx, "input_seed": r["input_seed"],
            "ar_ar": a["AR"], "d_ar": a["D_km"], "ar_lat": l["AR"], "d_lat": l["D_km"],
            "proven": bool(a.get("proven", True) and l.get("proven", True)),
            "feasible": bool(a.get("feasible", True) and l.get("feasible", True)), "seconds": r["seconds"]}


def one_combined(job):
    import latency_ar_study as S
    scen, which, idx, inst, ep = job
    r = S.run_instance((scen, which, idx, inst, ep, ("CombinedJ",)))
    c = r["schemes"]["CombinedJ"]
    return {"instance": idx, "AR": c["AR"], "D_km": c["D_km"], "J": c["J"], "proven": bool(c["proven"]),
            "feasible": bool(c.get("feasible", True)), "alloc": c["alloc"], "seconds": r["seconds"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=list(FILES))
    ap.add_argument("--scen", required=True, choices=["lt", "eq", "gt"])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--combined", action="store_true", help="solve Combined (max J) from the endpoints")
    ap.add_argument("--w", type=float, default=None, help="--combined: weight w_u of AR_norm (default J_W_AR, 0.5)")
    a = ap.parse_args()
    insts = json.loads((ROOT / FILES[a.set].format(scen=a.scen)).read_text())
    n = min(a.n or len(insts), len(insts))
    OUT.mkdir(parents=True, exist_ok=True)
    if a.w is not None:
        _LAT.set_weight(a.w)
    out = _LAT.combined_path(a.set, a.scen) if a.combined else OUT / f"{a.set}_{a.scen}.jsonl"
    done = {json.loads(x)["instance"] for x in out.read_text().splitlines() if x.strip()} if out.exists() else set()
    if a.combined:
        from paper_rl import latency as LAT
        ends = LAT.endpoints(a.scen, a.set)
        jobs = [(a.scen, a.set, i, insts[i], tuple(ends[i])) for i in range(n) if i not in done]
    else:
        jobs = [(a.scen, a.set, i, insts[i]) for i in range(n) if i not in done]
    print(f"[{a.set} {a.scen}{f' w_u={_LAT.J_W_AR:g}' if a.combined else ''} {_LAT.DIST}] {len(done)} done, {len(jobs)} to solve, {a.workers} workers", flush=True)
    t0, k = time.time(), 0
    with Pool(a.workers) as pool, open(out, "a") as fh:
        for rec in pool.imap_unordered(one_combined if a.combined else one, jobs, chunksize=4):
            fh.write(json.dumps(rec) + "\n")
            k += 1
            if k % 1000 == 0:
                fh.flush()
                el = time.time() - t0
                print(f"  {k}/{len(jobs)}  {el:.0f}s  eta {el / k * (len(jobs) - k):.0f}s", flush=True)
    print(f"[{a.set} {a.scen}] finished {k} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
