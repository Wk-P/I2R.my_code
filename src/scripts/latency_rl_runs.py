#!/usr/bin/env python3
"""Train the three latency-study policies (Masking + PPO, objective ar / lat / joint) with paired settings.

    .venv\\Scripts\\python.exe src\\scripts\\latency_rl_runs.py --steps 200000 --seeds 1 --space latency_rl_short
    .venv\\Scripts\\python.exe src\\scripts\\latency_rl_runs.py --steps 5000000 --seeds 1,2,3 --space latency_rl --checkpoints 1000000,2000000

Per scenario and seed the three runs differ only in --objective: same training pool (results/sup_diag/<scen>.json,
inputs seeded per pool index), seed, network, hyperparameters (the thesis' Mask-PPO: --n-epochs 6, gamma 1, full
episode, EXIT) and number of steps. Runs go to results/<space>/<scen>/mask_ppo/<exp_id>/; the log of each run to
results/<space>/logs/; results/<space>/runs_seed<s>.json maps scenario -> objective -> final model, for
src/scripts/latency_rl_eval.py. --parallel runs at once (GPU).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PY = sys.executable
BASE = ["--algo", "mask_ppo", "--net", "graph", "--reward", "ar_pen", "--gamma", "1.0", "--full-episode", "--exit-action",
        "--n-epochs", "6", "--train-pool", "results/sup_diag/{scen}.json", "--test-set", "data/testset_v6.0.4/{scen}.json"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--scen", default="lt,eq,gt")
    ap.add_argument("--objectives", default="ar,lat,joint")
    ap.add_argument("--space", required=True, help="RESULTS_SPACE, e.g. latency_rl_short (short) or latency_rl (formal)")
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--checkpoints", default=None)
    a = ap.parse_args()
    space = ROOT / "results" / a.space
    (space / "logs").mkdir(parents=True, exist_ok=True)
    jobs = [(int(s), sc, o) for s in a.seeds.split(",") for sc in a.scen.split(",") for o in a.objectives.split(",")]
    env = dict(os.environ, RESULTS_SPACE=a.space, NOTIFY_EMAIL_TO="", PYTHONUNBUFFERED="1")
    running, done = [], []
    t0 = time.time()
    while jobs or running:
        while jobs and len(running) < a.parallel:
            seed, scen, obj = jobs.pop(0)
            log = space / "logs" / f"{scen}_{obj}_s{seed}.log"
            cmd = [PY, "-m", "paper_rl.train", "--scen", scen, *[x.format(scen=scen) for x in BASE], "--objective", obj,
                   "--steps", str(a.steps), "--seed", str(seed), "--device", a.device]
            if a.checkpoints:
                cmd += ["--checkpoints", a.checkpoints]
            fh = open(log, "w", encoding="utf-8")
            running.append((subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT), fh, seed, scen, obj, log))
            print(f"[{time.time() - t0:7.0f} s] start {scen} {obj} seed {seed}", flush=True)
        time.sleep(5)
        for r in list(running):
            if r[0].poll() is not None:
                r[1].close()
                running.remove(r)
                done.append(r)
                print(f"[{time.time() - t0:7.0f} s] end   {r[3]} {r[4]} seed {r[2]}: exit {r[0].returncode}", flush=True)
    failed = [r for r in done if r[0].returncode != 0]
    for seed in sorted({r[2] for r in done}):
        runs = {}
        for _, _, s, scen, obj, log in done:
            if s != seed:
                continue
            text = log.read_text(encoding="utf-8", errors="replace")
            line = [x for x in text.splitlines() if "saved -> " in x]
            if not line:
                continue
            d = Path(line[-1].split("saved -> ")[1].strip())
            model = next(d.glob("model_*"))
            runs.setdefault(scen, {})[obj] = str(model.relative_to(ROOT)).replace("\\", "/")
        (space / f"runs_seed{seed}.json").write_text(json.dumps(runs, indent=2), encoding="utf-8")
        print(f"runs_seed{seed}.json:", json.dumps(runs))
    print(f"done in {time.time() - t0:.0f} s, {len(failed)} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
