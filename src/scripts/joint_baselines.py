#!/usr/bin/env python3
"""Non-learning baselines for the joint objective, scored exactly like a trained policy (latency_ckpt_eval.eval_one):
same instances, same PlacementEnv (services in the same order, J from latency.j_value), same Combined exact J*, same gaps.

    launched by bin/exp (configs/v8.1/baselines.yaml): joint_baselines.py --scen lt [--set test] [--n 5000] [--workers 12]

Heuristics (each picks, for the next service, among the ECUs where it is feasible; none feasible -> the episode fails):
  random    uniform among the feasible ECUs (seeded per instance)
  nearest   smallest request-weighted distance W[m, n]              (latency-greedy)
  bestfit   largest e_m / c_n, best-fit                             (AR-greedy, the AR repair rule)
  greedy_j  largest J of the legal partial placement after placing m (the joint repair rule of Repair PPO)
Exact references, scored under each weight: ar_only / lat_only = the instance's AR-only / Latency-only exact solution.

Per (weight, method), as ckpt_eval: completion, gap = mean over completed of (J* - J) / J*, gap_median / gap_p90,
gap_all (failures ranked below completions), pass_rate (completed and gap <= 5%, over all n), ar / d_km,
ar_gap vs AR-only, lat_gap vs Latency-only. Output: <combined_dir>/../baselines/<set>_<scen>.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))

HEURISTICS = ("random", "nearest", "bestfit", "greedy_j")
EXACT_REFS = ("ar_only", "lat_only")
TARGET = 0.05


def _pick(env, method: str, rng: np.random.Generator) -> int | None:
    from paper_rl import latency as LAT
    m = env.t
    cand = np.flatnonzero(env._feasible(m))
    if not len(cand):
        return None
    if method == "random":
        return int(rng.choice(cand))
    if method == "nearest":
        return int(cand[np.argmin(env.W[m, cand])])
    if method == "bestfit":
        return int(cand[np.argmax(env.e[m] / env.c[cand])])
    k = len(env.legal_ecus)
    ar = [(env.legal_ru + env.e[m] / env.c[n]) / (k + (n not in env.legal_ecus)) for n in cand]
    j = [LAT.j_value(x, env.d_legal + env.W[m, n], env.jend) for x, n in zip(ar, cand)]
    return int(cand[int(np.argmax(j))])


def _stats(rows: list, fails: list, n: int) -> dict:
    """rows: (ar, d, J, J*, AR_ar, D_lat) of completed instances; fails: 1 - placed / M of the others."""
    a = np.array(rows, dtype=float) if rows else np.zeros((0, 6))
    ar, d, j, jx, ar_ar, d_lat = a.T
    g = (jx - j) / jx
    mean = lambda x: round(float(np.mean(x)), 6) if len(x) else None
    q = lambda x, p: round(float(np.percentile(x, p)), 6) if len(x) else None
    return {"n": n, "n_completed": len(a), "completion": round(len(a) / n, 6),
            "gap": mean(g), "gap_median": q(g, 50), "gap_p90": q(g, 90),
            "gap_all": round((float(np.minimum(g, 1.0).sum()) + sum(1.0 + f for f in fails)) / n, 6),
            "pass_rate": round(float((g <= TARGET).sum()) / n, 6),
            "ar": mean(ar), "d_km": mean(d), "j": mean(j), "exact_j": mean(jx),
            "ar_gap": mean((ar_ar - ar) / ar_ar), "lat_gap": mean((d - d_lat) / d_lat)}


def run_weight(job: dict) -> dict:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import latency_rl_eval as E
    from paper_rl import latency as LAT
    from paper_rl.env import PlacementEnv

    scen, split, w, n = job["scen"], job["set"], job["w"], job["n"]
    LAT.set_weight(w)
    t0 = time.time()
    insts = json.loads((ROOT / "data" / E.SETS[split][0] / f"{scen}.json").read_text())[:n]
    ex = E.exact_rows(scen, n, split)
    n = min(n, len(insts), len({i for i, _ in ex}))
    ends = LAT.endpoints(scen, E.SETS[split][1])
    missing = [i for i in range(n) if (i, "Combined") not in ex]
    if missing:
        raise RuntimeError(f"{scen} w{w:g}: no Combined exact solution for {len(missing)} instances (first {missing[0]})")
    env = PlacementEnv(insts[:n], "none", "ar_pen", obs_mode="raw", full_episode=True, objective="joint",
                       lat_scen=scen, lat_set=E.SETS[split][1])
    out = {}
    for method in HEURISTICS:
        rows, fails = [], []
        for i in range(n):
            rng = np.random.default_rng(i)
            env.use_instance(i)
            env.reset()
            failed = False
            while env.t < env.M:
                a = _pick(env, method, rng)
                if a is None:
                    failed = True
                    break
                env.step(a)
            ep = ends[i]
            if failed or env.valid_placed != env.M:
                fails.append(1.0 - env.valid_placed / env.M)
            else:
                rows.append((env.ar, env.d_legal, LAT.j_value(env.ar, env.d_legal, ep), ex[(i, "Combined")]["J"], ep[0], ep[3]))
        out[method] = _stats(rows, fails, n)
    for ref, (ia, idd) in zip(EXACT_REFS, ((0, 1), (2, 3))):
        rows = [(ends[i][ia], ends[i][idd], LAT.j_value(ends[i][ia], ends[i][idd], ends[i]), ex[(i, "Combined")]["J"],
                 ends[i][0], ends[i][3]) for i in range(n)]
        out[ref] = _stats(rows, [], n)
    return {"w": w, "methods": out, "seconds": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scen", required=True, choices=["lt", "eq", "gt"])
    ap.add_argument("--set", default="test", choices=["test", "val"])
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    from paper_rl import latency as LAT
    wa = json.loads((LAT.COMBINED_DIR / "weights_auto.json").read_text())
    weights = [float(x) for x in wa["chosen_w_ar"]]
    jobs = [{"scen": a.scen, "set": a.set, "w": w, "n": a.n} for w in weights]
    with ProcessPoolExecutor(min(a.workers, len(jobs))) as ex:
        res = list(ex.map(run_weight, jobs))
    out_dir = LAT.COMBINED_DIR.parent / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {"schema": 1, "problem": LAT.PROBLEM_VERSION, "j_spec": LAT.J_SPEC, "d_ref_km": LAT.D_REF_KM,
           "set": a.set, "scenario": a.scen, "n": a.n, "target": TARGET, "weights": res}
    p = out_dir / f"{a.set}_{a.scen}.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(p)
    for r in res:
        for m, s in r["methods"].items():
            print(f"{a.scen} w{r['w']:<5g} {m:9s} J gap {s['gap'] * 100:6.2f}%  completion {s['completion'] * 100:5.1f}%  "
                  f"AR {s['ar']:.3f}  D {s['d_km']:.2f} km", flush=True)
    print(f"wrote {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
