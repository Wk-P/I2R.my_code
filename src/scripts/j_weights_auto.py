#!/usr/bin/env python3
"""Pick the joint weight sets automatically from the exact trade-off front (professors' feedback 2026-12-10).

    .venv/bin/python src/scripts/j_weights_auto.py [--k 5] [--step 0.05] [--workers 20]

J = w_u AR_norm + (1 - w_u) (1 - L_norm), normalised per instance by its own AR-only / Latency-only exact solutions
(paper_rl.latency.j_value). For every w_u on a grid (step, ..., 1 - step) the Combined (max J) exact solution of every
calibration instance (data/valset_v6.1.0, all three scenarios) is solved with src/scripts/j_endpoints.py --combined
--w (cheap: 500 instances per scenario). Each w_u gives one point of the exact front, the mean over all instances of
(AR_norm, 1 - L_norm); w_u -> 0 is the Latency-only end (0, 1), w_u -> 1 the AR-only end (1, 0). The k weights are
the grid weights nearest to the k interior equal-arc-length points of that front (arc length 1/(k+1), ..., k/(k+1)),
so the trained weight sets spread evenly over the trade-off instead of bunching where the front is flat.

Output: <COMBINED_DIR>/weights_auto.json: the grid front per scenario and pooled, and the chosen weights. RL runs then
use train.py --j-w-ar <w_u>; the test-set Combined solutions per chosen weight: j_endpoints.py --set test --combined --w.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
from paper_rl import latency as LAT  # noqa: E402

SCENS = ("lt", "eq", "gt")


def front_point(scen: str, w: float) -> tuple[float, float, int]:
    """Mean (ar term, lat term) of the Combined solutions of the calibration set at weight w.
    per_instance spec: (AR_norm, 1 - L_norm), degenerate instances left out. raw spec: the same coordinates computed
    from the set's MEAN endpoints (AR_ar, D_ar, AR_lat, D_lat), i.e. the raw (AR, 1 - D / d_ref) front rescaled to
    (0, 1) only to spread the chosen weights evenly; J itself is not normalised."""
    LAT.set_weight(w)
    ends = LAT.endpoints(scen, "calib")
    recs = list(map(json.loads, LAT.combined_path("calib", scen).read_text().splitlines()))
    if LAT.J_SPEC == "raw":
        ar_ar, d_ar, ar_lat, d_lat = np.nanmean(ends[[r["instance"] for r in recs]], axis=0)
        ar, d = np.mean([r["AR"] for r in recs]), np.mean([r["D_km"] for r in recs])
        return float((ar - ar_lat) / (ar_ar - ar_lat)), float(1.0 - (d - d_lat) / (d_ar - d_lat)), len(recs)
    a, l = [], []
    for r in recs:
        ar_ar, d_ar, ar_lat, d_lat = ends[r["instance"]]
        sa, sd = ar_ar - ar_lat, d_ar - d_lat
        if sa <= LAT.TOL_AR or sd <= LAT.TOL_D_KM:           # degenerate instance: no trade-off, not on the front
            continue
        a.append((r["AR"] - ar_lat) / sa)
        l.append(1.0 - (r["D_km"] - d_lat) / sd)
    return float(np.mean(a)), float(np.mean(l)), len(a)


def pick(front: list[tuple[float, float, float]], k: int) -> list[float]:
    """Grid weights nearest to the k interior equal-arc-length points of the front (ends (0, 1) and (1, 0) added)."""
    pts = [(0.0, 0.0, 1.0)] + sorted(front) + [(1.0, 1.0, 0.0)]
    xy = np.array([(p[1], p[2]) for p in pts])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    s /= s[-1]
    ws = [p[0] for p in pts[1:-1]]
    out = []
    for t in np.arange(1, k + 1) / (k + 1):
        i = int(np.argmin(np.abs(s[1:-1] - t)))
        if ws[i] not in out:
            out.append(ws[i])
    return sorted(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=5, help="number of weight sets to pick")
    ap.add_argument("--step", type=float, default=0.05, help="grid step of w_u")
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    grid = [round(float(w), 4) for w in np.arange(a.step, 1.0 - a.step / 2, a.step)]   # plain floats: repr() goes to argv
    for w in grid:
        for scen in SCENS:
            subprocess.run([sys.executable, str(ROOT / "src/scripts/j_endpoints.py"), "--set", "calib", "--scen", scen,
                            "--combined", "--w", repr(w), "--workers", str(a.workers)], check=True)
    per, pooled = {}, []
    for w in grid:
        pts = {s: front_point(s, w) for s in SCENS}
        per[repr(w)] = {s: {"ar_norm": p[0], "lat_term": p[1], "n": p[2]} for s, p in pts.items()}
        n = sum(p[2] for p in pts.values())
        pooled.append((w, sum(p[0] * p[2] for p in pts.values()) / n, sum(p[1] * p[2] for p in pts.values()) / n))
    chosen = pick(pooled, a.k)
    out = {"problem": LAT.PROBLEM_VERSION, "j_spec": LAT.J_SPEC, "d_ref_km": LAT.D_REF_KM, "set": "calib", "grid": grid, "k": a.k, "chosen_w_ar": chosen,
           "front_pooled": [{"w_ar": w, "ar_norm": x, "lat_term": y} for w, x, y in pooled], "front_per_scenario": per,
           "rule": "grid weights nearest to the k interior equal-arc-length points of the pooled exact front"}
    LAT.COMBINED_DIR.mkdir(parents=True, exist_ok=True)
    p = LAT.COMBINED_DIR / "weights_auto.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"chosen w_u: {chosen}  ->  {p}")
    for w, x, y in pooled:
        print(f"  w_u {w:4.2f}  AR_norm {x:.3f}  1 - L_norm {y:.3f}{'   *' if w in chosen else ''}")


if __name__ == "__main__":
    main()
