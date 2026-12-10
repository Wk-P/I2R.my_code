#!/usr/bin/env python3
"""v8 series (problem v8.0.0: Manhattan distance, latency = distance only, independent of requests; professors'
feedback 2026-12-10), end to end, as one non-training batch (docs/data_spec.md §6, purpose "data") that launches the
training batches when their inputs are ready.

    setsid nohup .venv/bin/python src/scripts/joint_weights_pipeline.py > logs/v8_exact/pipeline.out 2>&1 &

1. Exact endpoints (AR-only / Latency-only ILP) -> results/v8/exact: test, calib and the
   training pool of every scenario (j_endpoints.py; resumable, solved instances are skipped).
2. As soon as the calibration endpoints are complete: j_weights_auto.py picks the weight sets w_u from the exact front.
3. Test-set Combined (max J) exact solutions of every chosen weight, per scenario once its test endpoints are complete.
4. Latency-only (no training-pool endpoints needed: reward 1 - D / D_cap), per scenario once calib and its test
   endpoints are complete: the driver batch v8_lat_ppo_5m (PPO, Masking, Lagrangian, Repair PPO, big_batch, 5M, seed 1).
5. Per scenario, once its training-pool endpoints are complete: the driver batch v8_joint_w_ppo_5m (PPO, big_batch
   2048 / 1024, lr 3e-4, 5M env steps, one run per weight, seed 1); the driver evaluates val while training and test
   5000 after it.
Every step's output is a log under logs/v8_exact/ (shown by the panel).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
from paper_rl import latency as LAT  # noqa: E402
from shared.batch_manifest import nontrain_batch  # noqa: E402

BATCH, TRAIN_BATCH, LAT_BATCH = "v8_exact", "v8_joint_w_ppo_5m", "v8_lat_ppo_5m"
SPACE = {TRAIN_BATCH: "v8/joint_w_ppo_5m", LAT_BATCH: "v8/lat_ppo_5m"}      # results/<space>/
LOG = ROOT / "logs" / BATCH
E = LAT.ENDPOINT_DIR
SCENS = ("lt", "eq", "gt")
SIZE = {"test": 5000, "calib": 500, "train": 50000}
PY = str(ROOT / ".venv" / "bin" / "python")
HP = {"n_steps": 2048, "batch_size": 1024, "learning_rate": 3e-4}
STEPS = 5_000_000


def log(msg: str) -> None:
    with open(LOG / "pipeline.log", "a") as fh:
        fh.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def lines(p: Path) -> int:
    return sum(1 for x in p.read_text().splitlines() if x.strip()) if p.exists() else 0


def complete(which: str, scen: str) -> bool:
    return lines(E / f"{which}_{scen}.jsonl") >= SIZE[which]


def run(args: list[str], name: str) -> None:
    """A step as a subprocess with its own log; raises on failure."""
    log(f"start {name}")
    with open(LOG / f"{name}.log", "a") as fh:
        rc = subprocess.run([PY, *args], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc:
        raise RuntimeError(f"{name}: exit {rc} (logs/{BATCH}/{name}.log)")
    log(f"done  {name}")


def endpoints(jobs: list[tuple[str, str]], workers: int) -> None:
    for which, scen in jobs:
        if not complete(which, scen):
            run(["src/scripts/j_endpoints.py", "--set", which, "--scen", scen, "--workers", str(workers)],
                f"endpoints_{which}_{scen}")


def wait(cond, every: int = 30) -> None:
    while not cond():
        if FAILED:
            raise RuntimeError(f"a step failed: {FAILED[0]}")
        time.sleep(every)


FAILED: list[str] = []


def thread(fn, *a) -> threading.Thread:
    def body():
        try:
            fn(*a)
        except Exception as e:                          # noqa: BLE001  (reported through FAILED to the main thread)
            FAILED.append(f"{e.__class__.__name__}: {e}")
            log(f"FAILED {e}")
    t = threading.Thread(target=body, daemon=True)
    t.start()
    return t


def main() -> None:
    LOG.mkdir(parents=True, exist_ok=True)
    title = {"zh": "v8 精确解 + 流水线（曼哈顿距离，时延只看距离）：端点（calib / test / 训练池）→ latency-only 批次 "
                   "v8_lat_ppo_5m；自动选权重 → 各权重 Combined → joint PPO 批次 v8_joint_w_ppo_5m",
             "en": "v8 exact solutions + pipeline (Manhattan, distance-only latency): endpoints -> latency-only batch "
                   "v8_lat_ppo_5m; automatic weights -> Combined per weight -> joint PPO batch v8_joint_w_ppo_5m"}
    with nontrain_batch(BATCH, "data", __file__, title, outputs=["results/v8/exact/"], links=[],
                        version=LAT.PROBLEM_VERSION):
        log(f"pipeline start (problem {LAT.PROBLEM_VERSION})")
        ts = [thread(endpoints, [("calib", s) for s in SCENS] + [("test", s) for s in SCENS]
                     + [("train", "lt"), ("train", "gt")], 20),
              thread(endpoints, [("train", "eq")], 10)]
        wait(lambda: all(complete("calib", s) for s in SCENS))

        def lat_only():
            for s in SCENS:
                wait(lambda: complete("test", s))
                run(["src/scripts/latency_rl_runs.py", "--steps", str(STEPS), "--seeds", "1", "--scen", s,
                     "--objectives", "lat", "--algos", "ppo,mask_ppo,lagrange_ppo,repair_ppo", "--space", SPACE[LAT_BATCH],
                     "--batch", LAT_BATCH, "--parallel", "4", "--checkpoints", "2500000",
                     "--variants", json.dumps({"big": ["--hp", json.dumps(HP)]}), "--skip-done",
                     "--label", "v8 latency-only · PPO 系 5M",
                     "--title", "v8 latency-only（曼哈顿距离，只看距离）：PPO / Masking / Lagrangian / Repair PPO，big_batch（2048 / 1024，"
                                "lr 3e-4），5M 环境步，seed 1"], f"driver_lat_{s}")
        ts.append(thread(lat_only))
        if not (E / "weights_auto.json").exists():
            run(["src/scripts/j_weights_auto.py", "--k", "5", "--step", "0.05", "--workers", "12"], "weights_auto")
        W = json.loads((E / "weights_auto.json").read_text())["chosen_w_ar"]
        log(f"weights w_u = {W}")

        def combined():
            for s in SCENS:
                wait(lambda: complete("test", s))
                for w in W:
                    LAT.set_weight(w)
                    if lines(LAT.combined_path("test", s)) < SIZE["test"]:
                        run(["src/scripts/j_endpoints.py", "--set", "test", "--scen", s, "--combined", "--w", repr(w),
                             "--workers", "12"], f"combined_test_{s}_w{w:g}")
        ts.append(thread(combined))

        variants = {f"w{w:g}": ["--j-w-ar", repr(w), "--hp", json.dumps(HP)] for w in W}
        left = list(SCENS)
        while left:
            ready = [s for s in left if complete("train", s)]
            if not ready:
                wait(lambda: any(complete("train", s) for s in left), 60)
                continue
            s = ready[0]
            run(["src/scripts/latency_rl_runs.py", "--steps", str(STEPS), "--seeds", "1", "--scen", s,
                 "--objectives", "joint", "--algos", "ppo", "--space", SPACE[TRAIN_BATCH], "--batch", TRAIN_BATCH,
                 "--parallel", "5", "--checkpoints", "2500000", "--variants", json.dumps(variants), "--skip-done",
                 "--label", "v8 joint 权重 · PPO 5M",
                 "--title", f"v8 joint 多组权重（曼哈顿距离，只看距离）：PPO，big_batch（2048 / 1024，lr 3e-4），5M 环境步，seed 1；"
                            f"w_u = {', '.join(f'{w:g}' for w in W)}（按精确前沿自动选取）"], f"driver_{s}")
            left.remove(s)
        for t in ts:
            t.join()
        if FAILED:
            raise RuntimeError(FAILED[0])
        log("ALL_DONE")


if __name__ == "__main__":
    main()
