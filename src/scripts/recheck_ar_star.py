#!/usr/bin/env python3
"""Recheck the stored ILP optimum ar_star of every test instance with an independent exact solver.

    .venv\\Scripts\\python.exe src\\scripts\\recheck_ar_star.py [--workers 16] [--scen eq,gt,lt] [--limit N]

The stored ar_star (data/testset_v6.0.4/<scen>.json) came from Dinkelbach iteration with CBC. Here AR is maximised
per number of active ECUs k (sum y = k, AR = F/k linear; same model as latency_ar_study.Model, constraints C1-C5 plus
"an active ECU hosts a service"), each MILP solved by HiGHS with MIP gap 0; the best over k is the optimum. The
placement found is re-checked by latency_ar_study.evaluate (independent of the MILP), and so is the stored alloc.

Writes results/ar_star_recheck/<scen>.csv (one row per instance) and summary.json; prints every instance whose
exact AR differs from the stored ar_star by more than --tol (default 1e-6, above the 6-decimal rounding of ar_star).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pulp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import latency_ar_study as L  # noqa: E402

ROOT = L.ROOT


def check(job: tuple) -> dict:
    """One instance; a solver error (e.g. HiGHS out of memory under load) is retried once, then recorded as "error"."""
    for attempt in (1, 2):
        try:
            return _check(job)
        except Exception as ex:                                   # noqa: BLE001
            err = f"{type(ex).__name__}: {ex}"
    scen, idx, inst = job
    return {"scenario": scen, "instance": idx, "ar_star_dataset": inst["ar_star"], "error": err}


def _check(job: tuple) -> dict:
    scen, idx, inst = job
    c, e, conf = inst["ECUs"], inst["SVCs"], [list(s) for s in inst["conflict_sets"]]
    W = np.zeros((len(e), len(c)))
    mdl = L.Model(c, e, conf, W)
    t0 = time.time()
    best = None
    for k in mdl.k_range():
        a = mdl.solve(pulp.LpMaximize, mdl.F, k)
        if a is not None:
            r = L.evaluate(a, c, e, conf, W)
            if best is None or r["AR"] > best[0]["AR"]:
                best = (r, a)
    stored = L.evaluate(list(inst["alloc"]), c, e, conf, W)
    r, a = best
    return {"scenario": scen, "instance": idx, "ar_star_dataset": inst["ar_star"], "ar_exact": r["AR"],
            "diff": r["AR"] - inst["ar_star"], "k_exact": r["k"], "proven": L._proven(mdl.statuses),
            "exact_feasible": r["feasible"], "dataset_alloc_ar": stored["AR"], "dataset_alloc_k": stored["k"],
            "dataset_alloc_feasible": stored["feasible"], "n_milp": len(mdl.statuses),
            "seconds": round(time.time() - t0, 3), "alloc_exact": json.dumps(a), "alloc_dataset": json.dumps(list(inst["alloc"])), "error": ""}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--scen", default="lt,eq,gt")
    ap.add_argument("--limit", type=int, default=None, help="first N instances only (default: all)")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--out", default=str(ROOT / "results" / "ar_star_recheck"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"solver": f"HiGHS (scipy), MIP gap 0, per-k MILP; time limit {L.TIME_LIMIT_S} s",
               "tol": a.tol, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "scenarios": {}}
    with Pool(a.workers) as pool:
        for scen in a.scen.split(","):
            data = json.loads(Path(str(L.TEST_FILE).format(scen=scen)).read_text(encoding="utf-8"))
            data = data if isinstance(data, list) else data["instances"]
            data = data[:a.limit] if a.limit else data
            t0 = time.time()
            # written row by row (resumable: instances already in <scen>.csv without an error are skipped)
            path = out / f"{scen}.csv"
            done = {}
            if path.exists():
                with open(path, encoding="utf-8") as fh:
                    for r in csv.DictReader(fh):
                        if not r["error"]:
                            done[int(r["instance"])] = r
            todo = [(scen, i, x) for i, x in enumerate(data) if i not in done]
            fields = ["scenario", "instance", "ar_star_dataset", "ar_exact", "diff", "k_exact", "proven", "exact_feasible",
                      "dataset_alloc_ar", "dataset_alloc_k", "dataset_alloc_feasible", "n_milp", "seconds", "alloc_exact",
                      "alloc_dataset", "error"]
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader()
                w.writerows(done.values())
                for k, r in enumerate(pool.imap_unordered(check, todo, chunksize=4), 1):
                    w.writerow(r)
                    fh.flush()
                    if k % 500 == 0:
                        print(f"  [{scen}] {len(done) + k}/{len(data)} ({time.time() - t0:.0f} s)", flush=True)
            with open(path, encoding="utf-8") as fh:
                rows = [r for r in csv.DictReader(fh)]
            errors = [r for r in rows if r["error"]]
            rows = [r for r in rows if not r["error"]]
            for r in rows:
                for k in ("ar_star_dataset", "ar_exact", "diff", "dataset_alloc_ar"):
                    r[k] = float(r[k])
                for k in ("proven", "exact_feasible", "dataset_alloc_feasible"):
                    r[k] = r[k] == "True"
                for k in ("instance", "k_exact", "dataset_alloc_k"):
                    r[k] = int(r[k])
            d = np.array([r["diff"] for r in rows])
            higher = [r for r in rows if r["diff"] > a.tol]
            lower = [r for r in rows if r["diff"] < -a.tol]
            s = {"instances": len(rows), "errors": [{"instance": r["instance"], "error": r["error"]} for r in errors],
                 "proven": sum(r["proven"] for r in rows),
                 "exact_feasible": sum(r["exact_feasible"] for r in rows),
                 "dataset_alloc_feasible": sum(r["dataset_alloc_feasible"] for r in rows),
                 "dataset_alloc_matches_ar_star": sum(abs(r["dataset_alloc_ar"] - r["ar_star_dataset"]) <= a.tol for r in rows),
                 "exact_higher": len(higher), "exact_lower": len(lower),
                 "max_diff": float(d.max()), "min_diff": float(d.min()),
                 "mean_ar_star_dataset": float(np.mean([r["ar_star_dataset"] for r in rows])),
                 "mean_ar_exact": float(np.mean([r["ar_exact"] for r in rows])),
                 "seconds": round(time.time() - t0, 1),
                 "differing": [{k: r[k] for k in ("instance", "ar_star_dataset", "ar_exact", "diff", "k_exact",
                                                  "dataset_alloc_k", "proven")} for r in higher + lower]}
            summary["scenarios"][scen] = s
            print(f"[{scen}] {len(rows)} instances ({len(errors)} errors), {s['seconds']} s: proven {s['proven']}, exact higher {len(higher)}, "
                  f"lower {len(lower)}, max diff {s['max_diff']:.2e}, mean AR* {s['mean_ar_star_dataset']:.6f} -> "
                  f"{s['mean_ar_exact']:.6f}", flush=True)
            for r in s["differing"]:
                print("   ", r, flush=True)
    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("done:", out)


if __name__ == "__main__":
    main()
