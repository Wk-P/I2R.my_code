#!/usr/bin/env python3
"""Does annealing sharpen a trained PPO policy's greedy decisions? Continue trained models for --steps more with
the learning rate / entropy coefficient annealed linearly to 0 (train.py --resume ... --anneal), against the same
continuation without annealing (const), so the effect of annealing is not confused with the extra steps.

    .venv/bin/python src/scripts/anneal_ft.py --steps 2000000 --batch anneal_ft_2m \
        --models lt:ar:results/latency_full_15m/lt/mask_ppo/771036bb ... [--parallel 16]

Each --models item is SCEN:OBJECTIVE:RUN_DIR (its model_* is resumed). Variants: const / ent / lr / lr,ent.
Panel: logs/<batch>/manifest.json through shared.batch_manifest.TrainingBatch.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))
from latency_rl_runs import BASE, NAME, PY, VERSION, algo_args, mps_start, split   # noqa: E402
from shared.batch_manifest import TrainingBatch                                    # noqa: E402
from shared.paths import new_exp_id                                                 # noqa: E402

VARIANTS = {"const": [], "ent": ["--anneal", "ent"], "lr": ["--anneal", "lr"], "both": ["--anneal", "lr,ent"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="SCEN:OBJECTIVE:RUN_DIR")
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--batch", required=True)
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--checkpoints", default="500000,1000000,1500000")
    ap.add_argument("--variants", default=",".join(VARIANTS), help="subset of " + ",".join(VARIANTS))
    a = ap.parse_args()
    algo = "mask_ppo"
    mech, learner = split(algo)
    tb = TrainingBatch(a.batch)
    cells = [m.split(":", 2) for m in a.models]
    tb.start("main", __file__, version=f"{VERSION}-{a.batch}", results_space=a.batch,
             title={"zh": f"退火续训：已训练模型再训 {a.steps / 1e6:g}M 步，学习率 / 熵系数线性退火到 0 与不退火对照",
                    "en": f"Annealed continuation: trained models + {a.steps / 1e6:g}M steps, lr / entropy annealed to 0 vs constant"},
             label=f"退火续训 {a.steps / 1e6:g}M", RL_algorithm=[learner.upper()], strategies=[NAME[mech]], seeds=[1],
             scenarios=sorted({c[0] for c in cells}),
             groups={f"{s}_{o}": {"algo": algo, "objective": o} for s, o, _ in cells},
             params={"steps": a.steps, "algos": [algo], "objectives": sorted({c[1] for c in cells}),
                     "variants": VARIANTS, "resumed_from": {f"{s}_{o}": d for s, o, d in cells},
                     "checkpoints": [int(x) for x in a.checkpoints.split(",")], "parallel": a.parallel})
    env = dict(os.environ, RESULTS_SPACE=a.batch, NOTIFY_EMAIL_TO="", PYTHONUNBUFFERED="1", PAPER_VERSION=VERSION,
               RUN_BATCH=a.batch, RUN_ROLE="main", **mps_start())
    logs = ROOT / "results" / a.batch / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    jobs = []
    for scen, obj, rdir in cells:
        model = next(iter(sorted((ROOT / rdir).glob("model_*"))))
        for v in a.variants.split(","):
            extra = VARIANTS[v]
            eid = new_exp_id()
            run = {"key": f"{learner}_{NAME[mech]}_{obj}_{v}", "role": "main", "group": f"{scen}_{obj}", "depends_on": [],
                   "RL_algorithm": learner.upper(), "strategy": NAME[mech], "seed": 1, "scenario": scen, "dir": algo,
                   "exp_id": eid, "status": "queued", "variant": v,
                   "params": {"objective": obj, "variant": v, "train_args": extra, "resume": str(model.relative_to(ROOT))}}
            tb.put_run(run)
            # a resumed --branch-k run counts samples (train.py: --budget env cannot resume / anneal)
            aa = ["samples" if x == "env" else x for x in algo_args(algo, branch=True)]
            cmd = [PY, "-m", "paper_rl.train", "--scen", scen, *aa, *[x.format(scen=scen) for x in BASE],
                   "--objective", obj, "--steps", str(a.steps), "--seed", "1", "--device", "cuda",
                   "--resume", str(model), "--checkpoints", a.checkpoints, *extra]
            jobs.append((eid, cmd, logs / f"{scen}_{obj}_{v}.log",
                         dict(env, EXP_ID=eid, TRAIN_SEED="1", RUN_KEY=run["key"], RUN_GROUP=run["group"],
                              RUN_PARAMS=json.dumps(run["params"]))))
    running, t0, failed = [], time.time(), 0
    while jobs or running:
        while jobs and len(running) < a.parallel:
            eid, cmd, log, e = jobs.pop(0)
            fh = open(log, "w", encoding="utf-8")
            running.append((subprocess.Popen(cmd, cwd=ROOT, env=e, stdout=fh, stderr=subprocess.STDOUT), fh, eid, log))
            tb.update_run(eid, "running", log)
        time.sleep(5)
        for r in list(running):
            p, fh, eid, log = r
            if p.poll() is None:
                continue
            fh.close()
            running.remove(r)
            ok = p.returncode == 0 and "saved -> " in log.read_text(errors="replace")
            failed += not ok
            tb.update_run(eid, "done" if ok else "failed")
            print(f"[{time.time() - t0:6.0f} s] {log.stem}: exit {p.returncode}", flush=True)
    print(f"done in {time.time() - t0:.0f} s, {failed} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
