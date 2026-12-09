#!/usr/bin/env python3
"""Test-set evaluation of trained latency-study models (every algorithm): greedy decoding and best-of-N sampling (inference only).

    .venv/bin/python src/scripts/latency_test_sample.py --runs results/speed_15m/lt/mask_ppo/79c16daf ... \
        [--n 1000] [--samples 16,64] [--workers 24] [--out results/test_sample/lt.json]

Per instance of data/testset_v6.0.4 (exact solutions of every objective, all proven optimal): one greedy rollout
(deterministic=True, as latency_ckpt_eval.py) and max(--samples) sampled rollouts (deterministic=False, fixed seed per
instance). best-of-N keeps, among the first N samples, the complete placements (every service placed, no violation,
no EXIT) and takes the one with the best value of the run's objective (ar: AR; lat: lowest D; joint: J). Gaps as in
latency_ckpt_eval.py: over the instances completed, relative to the exact solution of the same objective.

The greedy result is also stored next to the run as test_eval.json (docs/data_spec.md §3.2), one entry per evaluated
model (final model: "final", a checkpoint: its step), which the panel shows as the run's test result.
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

_M = {}


def _init(model_path: str, algo: str, scen: str, obj: str, n: int):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    torch.set_num_threads(1)
    import latency_rl_eval as E
    from paper_rl import latency as LAT
    insts = json.loads((ROOT / "data" / E.SETS["test"][0] / f"{scen}.json").read_text())[:n]
    ends = LAT.endpoints(scen, E.SETS["test"][1])
    model = E.load_model(model_path, "cpu", algo)
    env = E.policy_env(insts, algo, model_path, objective=obj, lat_scen=scen, lat_set=E.SETS["test"][1])
    _M.update(model=model, env=env, torch=torch, LAT=LAT, ends=ends, obj=obj,      # every algorithm, as latency_rl_eval
              masked=env.mechanism == "mask" and type(model).__name__ == "MaskablePPO")


def _roll(idx: int, det: bool) -> tuple | None:
    env, model = _M["env"], _M["model"]
    env.use_instance(idx)
    obs, _ = env.reset()
    done = False
    while not done:
        kw = {"action_masks": env.action_masks()} if _M["masked"] else {}
        a, _ = model.predict(obs, deterministic=det, **kw)
        obs, _, done, _, info = env.step(int(a))
    ok = (info["valid_placed"] == env.M and not info["exited"] and info["capacity_violations"] == 0
          and info["conflict_violations"] == 0)
    return (info["ar"], info["d_km"]) if ok else None


def _value(r, idx):
    ar, d = r
    o = _M["obj"]
    return ar if o == "ar" else (-d if o == "lat" else _M["LAT"].j_value(ar, d, _M["ends"][idx]))


def _instance(args) -> dict:
    idx, kmax, ks = args
    _M["torch"].manual_seed(1_000_003 * idx + 7)
    g = _roll(idx, True)
    samples = [_roll(idx, False) for _ in range(kmax)]
    out = {"greedy": g}
    for k in ks:
        ok = [s for s in samples[:k] if s is not None]
        out[f"best{k}"] = max(ok, key=lambda r: _value(r, idx)) if ok else None
    out["sample_ok_rate"] = sum(s is not None for s in samples) / kmax
    return out


def summarize(res: list, ex: dict, obj: str, LAT, ends) -> dict:
    scheme = LAT.SCHEME[obj]
    out = {}
    for key in [k for k in res[0] if k != "sample_ok_rate"]:
        rows = [(r[key], ex[(i, scheme)], ex[(i, "AR-only")], ex[(i, "Latency-only")], i) for i, r in enumerate(res) if r[key] is not None]
        a = np.array([(x[0], x[1], e["AR"], e["D_km"], b["AR"], q["D_km"]) for x, e, b, q, _ in rows]) if rows else np.zeros((0, 6))
        J = lambda ar, d: np.array([LAT.j_value(x, y, ends[i]) for x, y, (*_, i) in zip(ar, d, rows)])
        m = lambda v: round(float(v.mean()), 4) if len(v) else None
        out[key] = {"completion": round(len(rows) / len(res), 4), "ar_gap": m((a[:, 2] - a[:, 0]) / a[:, 2]),
                    "lat_gap": m((a[:, 1] - a[:, 3]) / a[:, 3]), "ar_gap_best": m((a[:, 4] - a[:, 0]) / a[:, 4]),
                    "lat_gap_best": m((a[:, 1] - a[:, 5]) / a[:, 5]),
                    "j_gap": m(J(a[:, 2], a[:, 3]) - J(a[:, 0], a[:, 1])),
                    "ar_gap_le5": round(float(((a[:, 2] - a[:, 0]) / a[:, 2] <= 0.05).mean()), 4) if len(a) else None}
    out["sample_ok_rate"] = round(float(np.mean([r["sample_ok_rate"] for r in res])), 4)
    return out


def store(rdir: Path, step: str, s: dict, ks: list) -> None:
    """Greedy result of one model into <run>/test_eval.json: {"schema": 1, "set", "n", "objective", "scenario",
    "evals": {"final" | "<step>": {completion, ar_gap, lat_gap, j_gap, ar_gap_best, lat_gap_best, ar_gap_le5,
    model, seconds, evaluated_at}}}. Gaps against the exact solution of the run's objective (joint: Combined)."""
    import latency_rl_eval as E
    p = rdir / "test_eval.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    d.update(schema=1, set=E.SETS["test"][0], n=s["n"], objective=s["objective"], scenario=s["scenario"])
    d.setdefault("evals", {})[step] = {**s["greedy"], "model": s["model"], "seconds": s["seconds"],
                                       "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if any(k != 1 for k in ks):
        d["evals"][step]["best_of"] = {f"best{k}": s[f"best{k}"] for k in ks}    # diagnostic only, not the result
    p.write_text(json.dumps(d, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True,
                    help="run directories (results/<space>/<scen>/<algo>/<exp_id>), optionally DIR@ckpt_<step> for a checkpoint")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--samples", default="16,64")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", default="results/test_sample/lt.json")
    a = ap.parse_args()
    import latency_rl_eval as E
    from paper_rl import latency as LAT
    ks = [int(x) for x in a.samples.split(",")]
    out_p = ROOT / a.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    allres = json.loads(out_p.read_text()) if out_p.exists() else {}
    for rd in a.runs:
        rdir = ROOT / rd.split("@")[0]                  # DIR@ckpt_5000000: that checkpoint instead of the final model
        res = json.loads((rdir / "results.json").read_text())
        scen, obj, algo = rdir.parts[-3], res["objective"], res["algo"]
        model = next(iter(sorted(rdir.glob((rd.split("@")[1] + "_*") if "@" in rd else "model_*"))))
        ex = E.exact_rows(scen, a.n, "test")
        ends = LAT.endpoints(scen, E.SETS["test"][1])
        t0 = time.time()
        with ProcessPoolExecutor(a.workers, initializer=_init,
                                 initargs=(str(model.relative_to(ROOT)), algo, scen, obj, a.n)) as pool:
            per = list(pool.map(_instance, [(i, max(ks), ks) for i in range(a.n)], chunksize=4))
        s = summarize(per, ex, obj, LAT, ends)
        s.update(model=str(model.relative_to(ROOT)), objective=obj, scenario=scen, n=a.n, seconds=round(time.time() - t0))
        allres[rd] = s
        store(rdir, rd.split("@")[1].removeprefix("ckpt_") if "@" in rd else "final", s, ks)
        out_p.write_text(json.dumps(allres, indent=1))
        print(f"{rd} ({obj}) {s['seconds']} s", flush=True)
        for k in ["greedy", *[f"best{k}" for k in ks]]:
            print(f"  {k:7s} {s[k]}", flush=True)


if __name__ == "__main__":
    main()
