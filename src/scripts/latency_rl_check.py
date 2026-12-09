#!/usr/bin/env python3
"""Checks of the latency-aware RL environment and network (v7) before any training.

    .venv\\Scripts\\python.exe src\\scripts\\latency_rl_check.py

1. hand example (2 ECUs, 2 services, 1 region): AR, D, J (per-instance endpoints) and the three success rewards by hand;
2. ILP = env = evaluation: the Combined exact placements (results/j_endpoints/combined_test_<scen>.jsonl, first 200
   per scenario) replayed in the env give the ILP's AR, D and J; rewards = latency.success_reward; J* >= 0.5;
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


def env_for(insts, scen, which, obj):
    return PlacementEnv(insts, "mask", "ar_pen", obs_mode="raw", full_episode=True, exit_action=True,
                        objective=obj, lat_scen=scen, lat_set=which)


def play(env, idx, alloc_orig):
    """Run the env on instance idx with the placement alloc_orig (original service index -> ECU)."""
    env.use_instance(idx)
    env.reset()
    r, info = 0.0, None
    for k in range(env.M):
        _, r, done, _, info = env.step(alloc_orig[env.order[k]])
    return r, info


def hand() -> None:
    """2 ECUs, 2 services, 1 region, hypothetical endpoints ep: AR, D, the ar / lat / joint rewards and J by hand;
    J = 0.5 at both endpoints; the degenerate rule (both spans 0: J = 1 at the optimum, else 0)."""
    base = {"ECUs": [100, 50], "SVCs": [40, 30], "conflict_sets": [],
            "latency_inputs": {"d": [[0.0, 10.0]], "q": [[300, 100]]}}
    ep = (0.7, 3.0, 0.4, 0.0)                                          # AR_ar, D_ar, AR_lat, D_lat (hypothetical)
    inst = dict(base, j_endpoints=ep)
    for alloc, ar, d in (([0, 1], 0.5, 2.5), ([0, 0], 0.7, 0.0)):
        for obj, want in (("ar", ar), ("lat", 1 - d / LAT.D_CAP_KM)):
            r, info = play(env_for([inst], "eq", "test", obj), 0, alloc)
            assert abs(r - want) < 1e-6 and abs(info["d_km"] - d) < 1e-9 and abs(info["ar"] - ar) < 1e-6, (alloc, obj, r, info)
        J = 0.5 * (ar - 0.4) / 0.3 + 0.5 * (1 - (d - 0.0) / 3.0)
        r, _ = play(env_for([inst], "eq", "test", "joint"), 0, alloc)
        assert abs(r - (max(J, 0) + LAT.REWARD_EPS)) < 1e-6 and abs(LAT.j_value(ar, d, ep) - J) < 1e-12, (r, J)   # env AR is float32
    assert LAT.j_value(0.7, 3.0, ep) == 0.5 and LAT.j_value(0.4, 0.0, ep) == 0.5        # both endpoints: J = 0.5
    dg = (0.7, 0.0, 0.7, 0.0)
    assert LAT.j_value(0.7, 0.0, dg) == 1.0 and LAT.j_value(0.5, 2.5, dg) == 0.0 and LAT.degenerate(dg)
    assert abs(2.5 / LAT.SIM["v_km_per_s"] * 1e6 - 12.5) < 1e-9          # 2.5 km = 12.5 us
    print("1. hand example: AR / latency / J (per-instance endpoints, J = 0.5 at both, degenerate rule), rewards  OK")


def vs_exact(n: int = 200, which: str = "test") -> None:
    """ILP = env = evaluation: the stored Combined exact placements replayed in the env give the ILP's AR, D and J,
    the env's joint reward is max(J, 0) + eps, and J* >= 0.5 (both endpoints are feasible with J = 0.5)."""
    worst, worst_j, below = 0.0, 0.0, 0
    for scen in ("lt", "eq", "gt"):
        test = json.loads((ROOT / "data" / "testset_v6.0.4" / f"{scen}.json").read_text())[:n]
        ends = LAT.endpoints(scen, which)
        comb = [json.loads(x) for x in (LAT.ENDPOINT_DIR / f"combined_{which}_{scen}.jsonl").read_text().splitlines()]
        comb = [r for r in comb if r["instance"] < n]
        assert len(comb) == n, (scen, len(comb))
        envs = {o: env_for(test, scen, which, o) for o in LAT.OBJECTIVES}
        for r in comb:
            i = r["instance"]
            assert r["J"] >= 0.5 - 1e-9, (scen, i, r["J"])
            below += r["J"] < 0.5 + 1e-9 and not LAT.degenerate(ends[i])
            for o, env in envs.items():
                rew, info = play(env, i, r["alloc"])
                assert info["valid_placed"] == env.M and info["capacity_violations"] == 0 and info["conflict_violations"] == 0
                d_err, ar_err = abs(info["d_km"] - r["D_km"]), abs(info["ar"] - r["AR"])
                worst = max(worst, d_err, ar_err)
                assert d_err < 1e-4 and ar_err < 1e-5, (scen, i, o, info, r)
                want = LAT.success_reward(o, r["AR"], r["D_km"], ends[i])
                assert abs(rew - want) < 1e-6, (rew, want)
            worst_j = max(worst_j, abs(LAT.j_value(r["AR"], r["D_km"], ends[i]) - r["J"]))
    print(f"2. ILP = env = J on {n} x 3 scenarios (Combined replayed, 3 objectives): max |AR/D diff| {worst:.1e}, "
          f"max |J diff| {worst_j:.1e}, J* >= 0.5 everywhere, {below} instances with J* = 0.5 (no interior trade-off)  OK")


def rewards_and_obs() -> None:
    import torch
    from paper_rl.graph_net import GraphPolicyNet, decode_raw, raw_latency
    rng = np.random.default_rng(0)
    for scen in ("lt", "eq", "gt"):
        pool = json.loads((ROOT / "results" / "sup_diag" / f"{scen}.json").read_text())[:300]
        shapes, succ, fail = set(), [], []
        for o in LAT.OBJECTIVES:
            env = env_for(pool, scen, "train", o)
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
        assert succ and min(succ) > 0 and max(succ) <= 1 + LAT.REWARD_EPS and (not fail or max(fail) < 0), (min(succ), max(fail))
        print(f"3-4. {scen}: obs {shapes.pop()} for all objectives; random masked rollouts {len(succ)} success "
              f"(reward {min(succ):.3f}..{max(succ):.3f}), {len(fail)} EXIT (max {max(fail) if fail else 'n/a'}); forward OK")


if __name__ == "__main__":
    hand()
    vs_exact()
    rewards_and_obs()
