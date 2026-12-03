#!/usr/bin/env python3
"""Checks of the latency-aware RL environment and network (v7) before any training.

    .venv\\Scripts\\python.exe src\\scripts\\latency_rl_check.py

1. hand example (2 ECUs, 2 services, 1 region): AR, D, L_prop, J and the three success rewards by hand;
2. env vs. the exact solver's evaluation on the stored exact placements of results/latency_ar_study/test_<scen>.csv
   (every scheme, first 200 instances per scenario): AR, D identical, every service once, capacity / privacy kept;
3. rewards: every success reward in [0, 1], every failure (EXIT) < 0, on random masked rollouts;
4. observation: same shape for the three objectives; the policy network runs on it (forward pass).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))

from paper_rl import latency as LAT  # noqa: E402
from paper_rl.env import PlacementEnv  # noqa: E402
import latency_ar_study as S  # noqa: E402


def env_for(insts, scen, which, obj, scale):
    return PlacementEnv(insts, "mask", "ar_pen", obs_mode="raw", full_episode=True, exit_action=True,
                        objective=obj, lat_scen=scen, lat_set=which, lat_scale=scale)


def play(env, idx, alloc_orig):
    """Run the env on instance idx with the placement alloc_orig (original service index -> ECU)."""
    env.use_instance(idx)
    env.reset()
    r, info = 0.0, None
    for k in range(env.M):
        _, r, done, _, info = env.step(alloc_orig[env.order[k]])
    return r, info


def hand() -> None:
    inst = {"ECUs": [100, 50], "SVCs": [40, 30], "conflict_sets": [],
            "latency_inputs": {"d": [[0.0, 10.0]], "q": [[300, 100]]}}
    scale = {"s_ar": 0.2, "s_d": 2.0, "ar_lo": 0.6, "d_lo": 1.0}
    for alloc, ar, d in (([0, 1], 0.5, 2.5), ([0, 0], 0.7, 0.0)):
        for obj, want in (("ar", ar), ("lat", 1 - d / LAT.D_CAP_KM)):
            r, info = play(env_for([inst], "eq", "test", obj, scale), 0, alloc)
            assert abs(r - want) < 1e-6 and abs(info["d_km"] - d) < 1e-9 and abs(info["ar"] - ar) < 1e-6, (alloc, obj, r, info)
        J = (ar - 0.6) / 0.2 - (d - 1.0) / 2.0
        lo, hi = (0 - 0.6) / 0.2 - (LAT.D_CAP_KM - 1.0) / 2.0, (1 - 0.6) / 0.2 + 1.0 / 2.0
        r, _ = play(env_for([inst], "eq", "test", "joint", scale), 0, alloc)
        assert abs(r - (J - lo) / (hi - lo)) < 1e-6, (r, J)
    assert abs(2.5 / LAT.SIM["v_km_per_s"] * 1e6 - 12.5) < 1e-9          # 2.5 km = 12.5 us
    print("1. hand example: AR 0.5 / 0.7, D 2.5 / 0 km (12.5 us), rewards ar / lat / joint  OK")


def vs_exact(n: int = 200) -> None:
    scales = json.loads(LAT.SCALES_FILE.read_text())
    worst = 0.0
    for scen in ("lt", "eq", "gt"):
        test = json.loads((ROOT / "data" / "testset_v6.0.4" / f"{scen}.json").read_text())[:n]
        with open(ROOT / "results" / "latency_ar_study" / f"test_{scen}.csv", encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh) if int(r["instance"]) < n]
        envs = {o: env_for(test, scen, "test", o, scales[scen]) for o in LAT.OBJECTIVES}
        for r in rows:
            i, alloc = int(r["instance"]), json.loads(r["alloc"])
            for o, env in envs.items():
                rew, info = play(env, i, alloc)
                assert info["valid_placed"] == env.M and info["capacity_violations"] == 0 and info["conflict_violations"] == 0
                d_err, ar_err = abs(info["d_km"] - float(r["D_km"])), abs(info["ar"] - float(r["AR"]))
                worst = max(worst, d_err, ar_err)
                assert d_err < 1e-4 and ar_err < 1e-5, (scen, i, o, info, r)
                want = LAT.success_reward(o, float(r["AR"]), float(r["D_km"]), scales[scen])
                assert abs(rew - want) < 1e-5, (rew, want)
    print(f"2. env = exact evaluation on {n} x 3 scenarios x 3 schemes x 3 objectives, max |diff| {worst:.1e}  OK")


def rewards_and_obs() -> None:
    import torch
    from paper_rl.graph_net import GraphPolicyNet, decode_raw, raw_latency
    scales = json.loads(LAT.SCALES_FILE.read_text())
    rng = np.random.default_rng(0)
    for scen in ("lt", "eq", "gt"):
        pool = json.loads((ROOT / "results" / "sup_diag" / f"{scen}.json").read_text())[:300]
        shapes, succ, fail = set(), [], []
        for o in LAT.OBJECTIVES:
            env = env_for(pool, scen, "train", o, scales[scen])
            obs_all = []
            for i in range(len(pool)):
                env.use_instance(i)
                obs, _ = env.reset()
                done = False
                while not done:
                    obs_all.append(obs)
                    m = env.action_masks()
                    obs, r, done, _, info = env.step(int(rng.choice(np.flatnonzero(m))))
                (succ if info["valid_placed"] == env.M else fail).append(r)
            shapes.add(obs.shape)
            net = GraphPolicyNet(lat_in=True)
            ob = torch.as_tensor(np.array(obs_all[:64]))
            out = net(*decode_raw(ob, env.N, env.M), None, raw_latency(ob, env.N, env.M))
            assert torch.isfinite(out[1]).all()
        assert len(shapes) == 1, shapes
        assert succ and min(succ) >= 0 and max(succ) <= 1 and (not fail or max(fail) < 0), (min(succ), max(fail))
        print(f"3-4. {scen}: obs {shapes.pop()} for all objectives; random masked rollouts {len(succ)} success "
              f"(reward {min(succ):.3f}..{max(succ):.3f}), {len(fail)} EXIT (max {max(fail) if fail else 'n/a'}); forward OK")


if __name__ == "__main__":
    hand()
    vs_exact()
    rewards_and_obs()
