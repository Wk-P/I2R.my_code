"""Exact solutions of all three objectives on the validation instances (learning-curve / step-budget selection).

Validation instances = the calibration instances of latency_ar_study: ids 0..n-1 of data/valset_v6.1.0/<scen>.json, inputs
seeded with set "calib". The calibration run solved only AR-only and Latency-only there (the J scales come from them);
this adds Combined with the fixed scales of results/latency_ar_study/scales.json, so a policy can be compared with the
exact solution of its own objective without touching the test set.

    .venv/bin/python src/scripts/latency_val_exact.py [--n 200] [--workers 8]

Writes results/latency_ar_study/val_<scen>.csv (same columns as test_<scen>.csv; existing files are not modified).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import latency_ar_study as S  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scen", default="eq,gt,lt")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = ROOT / "results" / "latency_ar_study"
    scales = json.loads((out / "scales.json").read_text())
    with Pool(a.workers) as pool:
        for scen in a.scen.split(","):
            t0 = time.time()
            res = pool.map(S.run_instance, [(scen, "calib", i, x, scales[scen], S.SCHEMES)
                                            for i, x in enumerate(S.load(S.CALIB_FILE, scen, a.n))], chunksize=2)
            rows = S.flat_rows(res, scales[scen], S.SIM["v_km_per_s"], None)
            with open(out / f"val_{scen}.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            bad = sum(not r["proven_optimal"] for r in rows)
            print(f"[{scen}] {len(res)} validation instances, {len(rows)} solutions, {bad} not proven optimal "
                  f"({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
