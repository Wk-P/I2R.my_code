#!/usr/bin/env python3
"""Does the policy rank the legal actions right? Offline diagnostic (exact solver used only here, no training).

States: every intermediate state of the 15M model's greedy trajectory (results/diag_joint_regret/full15m_raw.json).
For each legal ECU a: Q*(s, a) = best J reachable after placing the current service on a (diag_joint_regret.value_job).
For each checkpoint: the masked policy probabilities pi(a | s) on the same states.

    .venv/bin/python src/scripts/diag_action_rank.py --n 300 [--workers 30]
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
import diag_joint_regret as DJ  # noqa: E402

CKPTS = {s: {"5M": str(Path(p).parent / f"ckpt_5000000_{Path(p).parent.name}.zip"), "15M": p} for s, p in DJ.RUNS.items()}
OUT = ROOT / "results" / "diag_joint_regret"


def probs_job(args):
    """Policy probabilities over legal ECUs at every state of the given trajectories, for one checkpoint."""
    import torch
    torch.set_num_threads(1)
    import latency_rl_eval as E
    from paper_rl import latency as LAT
    scen, tag, path, trajs = args
    sc = LAT.load_scales(scen)
    insts = json.loads((ROOT / "data" / "testset_v6.0.4" / f"{scen}.json").read_text())[:max(k for k, _ in trajs) + 1]
    model = E.load_model(path, "cpu")
    env = E.policy_env(insts, "mask_ppo", path, objective="joint", lat_scen=scen, lat_set="test", lat_scale=sc)
    out = []
    for k, steps in trajs:
        env.use_instance(k)
        obs, _ = env.reset()
        for t, (svc, a) in enumerate(steps):
            assert int(env.order[env.t]) == svc
            mask = env.action_masks()
            with torch.no_grad():
                o, _ = model.policy.obs_to_tensor(obs)
                p = model.policy.get_distribution(o, action_masks=mask).distribution.probs[0].numpy()
            legal = [int(n) for n in np.flatnonzero(mask[:env.N])]
            out.append({"scen": scen, "ckpt": tag, "k": k, "t": t, "legal": legal,
                        "p": {n: float(p[n]) for n in legal}, "p_exit": float(p[env.N]) if len(p) > env.N else 0.0})
            obs, _, _, _, _ = env.step(a)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--workers", type=int, default=30)
    a = ap.parse_args()
    for s in DJ.RUNS:
        DJ._C[s] = json.loads((ROOT / "data" / "testset_v6.0.4" / f"{s}.json").read_text())[:a.n]
    raw = [e for e in json.loads((OUT / "full15m_raw.json").read_text()) if e["k"] < a.n]
    t0 = time.time()
    with Pool(a.workers) as pool:
        jobs = []
        for s in DJ.RUNS:
            tr = [(e["k"], [tuple(x) for x in e["steps"]]) for e in raw if e["scen"] == s]
            for tag, path in CKPTS[s].items():
                jobs += [(s, tag, path, tr[i:i + 20]) for i in range(0, len(tr), 20)]
        P = [r for out in pool.map(probs_job, jobs) for r in out]
        legal = {(r["scen"], r["k"], r["t"]): r["legal"] for r in P}
        steps = {(e["scen"], e["k"]): e["steps"] for e in raw}
        tasks = [(s, k, (t, n), [tuple(x) for x in steps[(s, k)][:t]] + [(steps[(s, k)][t][0], n)])
                 for (s, k, t), ls in legal.items() for n in ls]
        print(f"{len(P)} policy states, {len(tasks)} (state, action) values to solve", flush=True)
        Q, every = {}, max(1, len(tasks) // 40)
        for m, (s, k, (t, n), v) in enumerate(pool.imap_unordered(DJ.value_job, tasks, chunksize=2), 1):
            Q[f"{s}|{k}|{t}|{n}"] = None if v is None else v[2]
            if m % every == 0:
                el = time.time() - t0
                print(f"[rank] {m}/{len(tasks)} | {el / 60:.1f} min | eta {el / m * (len(tasks) - m) / 60:.1f} min", flush=True)
    (OUT / "action_rank_raw.json").write_text(json.dumps({"probs": P, "q": Q}))
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
