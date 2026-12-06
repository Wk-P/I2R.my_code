#!/usr/bin/env python3
"""Does the learning signal tell the near-optimal action from the policy's choice? Offline, 15M joint models.

States: the 15M model's greedy trajectory states (results/diag_joint_regret/full15m_raw.json), first --n instances.
For every legal ECU a at a state s:
  Vc(s')   critic value of the next state (terminal: the env reward of the last step), gamma = 1, no step reward
  Qpi(s,a) Monte Carlo: take a, then sample the policy (as in training) --k times; mean and std of the return
Q*(s,a) comes from results/diag_joint_regret/action_rank_raw.json (exact, diagnostic only).

    .venv/bin/python src/scripts/diag_critic.py --n 200 --k 8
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

OUT = ROOT / "results" / "diag_joint_regret"
K = 8


def job(args):
    import torch
    torch.set_num_threads(1)
    import latency_rl_eval as E
    from paper_rl import latency as LAT
    scen, path, trajs, k_mc, seed = args
    torch.manual_seed(seed)
    sc = LAT.load_scales(scen)
    insts = json.loads((ROOT / "data" / "testset_v6.0.4" / f"{scen}.json").read_text())[:max(i for i, _ in trajs) + 1]
    model = E.load_model(path, "cpu")
    env = E.policy_env(insts, "mask_ppo", path, objective="joint", lat_scen=scen, lat_set="test", lat_scale=sc)

    def critic(obs):
        with torch.no_grad():
            o, _ = model.policy.obs_to_tensor(obs)
            return float(model.policy.predict_values(o)[0, 0])

    def goto(i, prefix):
        env.use_instance(i)
        obs, _ = env.reset()
        for _, a in prefix:
            obs, _, _, _, _ = env.step(a)
        return obs

    out = []
    for i, steps in trajs:
        for t in range(len(steps)):
            obs = goto(i, steps[:t])
            mask = env.action_masks()
            legal = [int(n) for n in np.flatnonzero(mask[:env.N])]
            rec = {"scen": scen, "k": i, "t": t, "vc_s": critic(obs), "a_greedy": steps[t][1], "act": {}}
            for a in legal:
                obs = goto(i, steps[:t])
                obs1, r1, done, _, _ = env.step(a)
                vc1 = r1 if done else r1 + critic(obs1)
                rets = []
                for _ in range(k_mc):
                    obs = goto(i, steps[:t])
                    obs, R, done, _, _ = env.step(a)
                    while not done:
                        b, _ = model.predict(obs, deterministic=False, action_masks=env.action_masks())
                        obs, r, done, _, _ = env.step(int(b))
                        R += r
                    rets.append(R)
                rec["act"][a] = {"vc": vc1, "q_mean": float(np.mean(rets)), "q_std": float(np.std(rets, ddof=1))}
            out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--workers", type=int, default=30)
    a = ap.parse_args()
    raw = [e for e in json.loads((OUT / "full15m_raw.json").read_text()) if e["k"] < a.n]
    jobs = []
    for s, p in DJ.RUNS.items():
        tr = sorted((e["k"], [tuple(x) for x in e["steps"]]) for e in raw if e["scen"] == s)
        jobs += [(s, p, tr[j:j + 2], a.k, 1000 + j) for j in range(0, len(tr), 2)]
    t0 = time.time()
    res = []
    with Pool(a.workers) as pool:
        for m, out in enumerate(pool.imap_unordered(job, jobs), 1):
            res += out
            if m % 10 == 0:
                el = time.time() - t0
                print(f"[critic] {m}/{len(jobs)} | {el / 60:.1f} min | eta {el / m * (len(jobs) - m) / 60:.1f} min", flush=True)
    (OUT / "critic_raw.json").write_text(json.dumps(res))
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
