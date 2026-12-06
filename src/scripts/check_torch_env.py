#!/usr/bin/env python3
"""TorchPlacementBatch == PlacementEnv: same random (legal, sometimes illegal) actions on both, every step compares
observation, action mask, reward and done; at the end AR, D and the EXIT flag. Exits non-zero on the first mismatch.

    .venv/bin/python src/scripts/check_torch_env.py [--episodes 2000] [--device cuda]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch as th

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
from paper_rl import latency as LAT  # noqa: E402
from paper_rl.env import PlacementEnv  # noqa: E402
from paper_rl.torch_env import TorchPlacementBatch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--pool", type=int, default=3000)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    for scen in ("lt", "eq", "gt"):
        insts = json.loads((ROOT / "results" / "sup_diag" / f"{scen}.json").read_text())[:a.pool]
        for obj in ("ar", "lat", "joint"):
            env = PlacementEnv(insts, "mask", "ar_pen", obs_mode="raw", full_episode=True, exit_action=True,
                               objective=obj, lat_scen=scen, lat_set="train", lat_scale=LAT.load_scales(scen))
            tb = TorchPlacementBatch(env, a.device)
            R = a.episodes
            ks = rng.integers(len(insts), size=R)
            s = tb.reset(th.as_tensor(ks))
            envs = []
            for k in ks:
                e = PlacementEnv(insts, "mask", "ar_pen", obs_mode="raw", full_episode=True, exit_action=True,
                                 objective=obj, lat_scen=scen, lat_set="train", lat_scale=env.lat_scale)
                e._static = env._static                    # share the per-instance cache
                e.use_instance(int(k))
                envs.append([e, e.reset()[0], False])
            steps = 0
            while not all(x[2] for x in envs):
                O, Mk = tb.obs(s).cpu().numpy(), tb.masks(s).cpu().numpy()
                acts = np.zeros(R, dtype=int)
                for j, (e, o, done) in enumerate(envs):
                    if done:
                        continue
                    m = e.action_masks()
                    assert np.array_equal(O[j], o), (scen, obj, j, "obs")
                    assert np.array_equal(Mk[j], m), (scen, obj, j, "mask")
                    legal = np.flatnonzero(m)
                    acts[j] = rng.choice(legal) if rng.random() < 0.95 else rng.integers(e.N)   # some illegal moves too
                r, now = tb.step(s, th.as_tensor(acts, device=tb.dev))
                r, now = r.cpu().numpy(), now.cpu().numpy()
                for j, x in enumerate(envs):
                    if x[2]:
                        continue
                    o, rr, done, _, info = x[0].step(int(acts[j]))
                    steps += 1
                    assert rr == r[j] and done == now[j], (scen, obj, j, "reward/done", rr, r[j], done, now[j])
                    x[1], x[2] = o, done
            ar = tb._ar(s).cpu().numpy()
            d, ex = s["d_legal"].cpu().numpy(), s["exited"].cpu().numpy()
            for j, (e, _, _) in enumerate(envs):
                assert ar[j] == e.ar and d[j] == e.d_legal and ex[j] == e.exited, (scen, obj, j, "final")
            print(f"{scen} {obj:5s}: identical over {R} episodes, {steps} steps", flush=True)


if __name__ == "__main__":
    main()
