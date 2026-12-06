#!/usr/bin/env python3
"""Per-step regret of a joint (Combined) Masking + PPO policy, measured with the exact solver (no training).

V*(t) = best J reachable when the policy's first t placements are pinned and the rest is completed optimally
(latency_ar_study.solve_combined with x[m][n] = 1 for the pinned services); None if no feasible completion exists.
Regret_t = V*(t) - V*(t+1); along a completed trajectory the regrets telescope to J_exact - J_policy.
Each V*(t) also gives the AR and D of its best completion, so every step's loss splits into
AR part (AR*(t) - AR*(t+1)) / s_AR and latency part (D*(t+1) - D*(t)) / s_D.

    .venv/bin/python src/scripts/diag_joint_regret.py --n 200 [--workers 30] [--runs lt=<model>,eq=...,gt=...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))

RUNS = {"lt": "results/latency_full_15m/lt/mask_ppo/02afaa19/model_02afaa19_v7.0.0-ar_pen",
        "eq": "results/latency_full_15m/eq/mask_ppo/868972bb/model_868972bb_v7.0.0-ar_pen",
        "gt": "results/latency_full_15m/gt/mask_ppo/e72cd7d7/model_e72cd7d7_v7.0.0-ar_pen"}
OUT = ROOT / "results" / "diag_joint_regret"


def rollout_job(args):
    import torch
    torch.set_num_threads(1)
    import latency_rl_eval as E
    from paper_rl import latency as LAT
    scen, path, ks = args
    sc = LAT.load_scales(scen)
    insts = json.loads((ROOT / "data" / "testset_v6.0.4" / f"{scen}.json").read_text())[:max(ks) + 1]
    model = E.load_model(path, "cpu")
    env = E.policy_env(insts, "mask_ppo", path, objective="joint", lat_scen=scen, lat_set="test", lat_scale=sc)
    out = []
    for k in ks:
        env.use_instance(k)
        obs, _ = env.reset()
        steps, done = [], False
        while not done:
            a, _ = model.predict(obs, deterministic=True, action_masks=env.action_masks())
            a = int(a)
            if a < env.N:
                steps.append((int(env.order[env.t]), a))
            obs, _, done, _, info = env.step(a)
        ok = info["valid_placed"] == env.M and not info["exited"]
        out.append({"scen": scen, "k": k, "steps": steps, "completed": bool(ok),
                    "ar": float(info["ar"]), "d": float(info["d_km"])})
    return out


def value_job(args):
    """V*(t) for one prefix: (AR, D, J) of the best completion, or None."""
    import latency_ar_study as S
    from paper_rl import latency as LAT
    scen, k, t, prefix = args
    inst = json.loads((ROOT / "data" / "testset_v6.0.4" / f"{scen}.json").read_text())[k] if scen not in _C else _C[scen][k]
    sc = LAT.load_scales(scen)
    c, e, conf = inst["ECUs"], inst["SVCs"], [list(s) for s in inst["conflict_sets"]]
    sim = S.simulate_inputs(len(c), len(e), S.input_seed(scen, "test", k))
    W, _ = S.latency_coeffs(sim["d"], sim["q"])
    ev = lambda a: S.evaluate(a, c, e, conf, W)
    mdl = S.Model(c, e, conf, W)
    extra = [lambda x, m=m, n=n: x[m][n] == 1 for m, n in prefix]
    cands = []
    for kk in mdl.k_range():
        a = mdl.solve(S.pulp.LpMaximize,
                      lambda x, kk=kk: mdl.F(x) * (1.0 / (kk * sc["s_ar"])) - mdl.D(x) * (1.0 / sc["s_d"]), kk, extra)
        if a is not None:
            r = ev(a)
            if r["feasible"]:
                cands.append(r)
    if not cands:
        return scen, k, t, None
    r = max(cands, key=lambda s: (LAT.score(s["AR"], s["D_km"], sc), s["AR"]))
    return scen, k, t, (r["AR"], r["D_km"], LAT.score(r["AR"], r["D_km"], sc))


_C: dict = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--runs", default=None, help="lt=<model>,eq=<model>,gt=<model> (default: latency_full_15m s1)")
    ap.add_argument("--tag", default="full15m")
    a = ap.parse_args()
    runs = dict(RUNS)
    if a.runs:
        runs = dict(kv.split("=", 1) for kv in a.runs.split(","))
    for s in runs:
        _C[s] = json.loads((ROOT / "data" / "testset_v6.0.4" / f"{s}.json").read_text())[:a.n]
    t0 = time.time()
    chunks = [(s, p, list(range(c, min(c + 20, a.n)))) for s, p in runs.items() for c in range(0, a.n, 20)]
    with Pool(a.workers) as pool:
        traj = {(e["scen"], e["k"]): e for out in pool.map(rollout_job, chunks) for e in out}
        tasks = [(s, k, t, e["steps"][:t]) for (s, k), e in traj.items() for t in range(len(e["steps"]) + 1)]
        print(f"{len(traj)} trajectories, {len(tasks)} prefixes to solve", flush=True)
        every = max(1, len(tasks) // 40)
        for m, (s, k, t, v) in enumerate(pool.imap_unordered(value_job, tasks, chunksize=2), 1):
            traj[(s, k)].setdefault("V", {})[t] = v
            if m % every == 0:
                el = time.time() - t0
                print(f"[regret] {m}/{len(tasks)} | {el / 60:.1f} min | eta {el / m * (len(tasks) - m) / 60:.1f} min", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / f"{a.tag}_raw.json"
    raw.write_text(json.dumps([dict(e, V=[e["V"][t] for t in range(len(e["steps"]) + 1)])
                               for e in traj.values()]))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {raw}", flush=True)


if __name__ == "__main__":
    main()
