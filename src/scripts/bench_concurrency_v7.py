"""v7.0.0: how many final-configuration runs share the single GPU best?

Starts N training runs at once (the final flags of run_campaign.py, short budget), waits for them, and reports per-run
training speed (steps / train_seconds from results.json) and the GPU peak (utilisation, memory) sampled every 2 s.
Levels: alone (PPO, DQN, DDQN one after the other), 9 (one group: 3 scenarios x 3 learners), 18 (two groups).
Results go to results/bench_v7/ (RESULTS_SPACE) and logs/bench_v7/; nothing touches the real results.

    .venv/bin/python src/scripts/bench_concurrency_v7.py [--steps 200000] [--levels 1,9,18]
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "scripts")]
import run_campaign as RC  # noqa: E402

SPACE, LOG = "bench_v7", ROOT / "logs" / "bench_v7"


def cfg(steps):
    ns = argparse.Namespace(smoke=False, batch="bench_v7", version="v7.0.0-bench", groups="G1,G2", per_gpu=99, no_mps=True,
                            label=None, test_set=None, learners="ppo,dqn,ddqn", ppo_params="",
                            ppo_params_by="maskable:n_epochs=6", sweep="", lag_reward="ar_obj", lag_target=0.001, gpus=1,
                            gpu_limit=RC.GPU_LIMIT, mem_budget=None, device_by="", cpu_slots=0, fill=False)
    C = RC.Cfg(ns)
    C.steps, C.ckpts = steps, []
    return C


def gpu_sampler(stop, peak):
    while not stop.is_set():
        st = RC.gpu_stats() or {}
        for s in st.values():
            peak["util"].append(s["util"])
            peak["mem"] = max(peak["mem"], s["mem_used"])
        stop.wait(2)


def launch(C, runs):
    from shared.paths import new_exp_id
    procs = []
    for r in runs:
        exp_id = new_exp_id()
        cmd = [c for c in RC.train_cmd(C, r) if c != "--checkpoints"]
        if "" in cmd:                                     # empty checkpoint list left behind
            cmd.remove("")
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "EXP_ID": exp_id, "TRAIN_SEED": str(r["seed"]), "PAPER_VERSION": C.version,
               "DATA_VERSION": RC.DATA, "RESULTS_SPACE": SPACE, "CUDA_VISIBLE_DEVICES": "0"}
        fh = open(LOG / f"{r['label'].replace(' ', '_')}_{exp_id}.log", "w")
        procs.append((r, exp_id, subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT), fh))
    return procs


def level(C, runs, name):
    stop, peak = threading.Event(), {"util": [], "mem": 0.0}
    th = threading.Thread(target=gpu_sampler, args=(stop, peak), daemon=True)
    th.start()
    t0 = time.time()
    procs = launch(C, runs)
    out = []
    for r, exp_id, p, fh in procs:
        rc = p.wait()
        fh.close()
        d = ROOT / "results" / SPACE / r["scenario"] / r["algo"] / exp_id / "results.json"
        sec = json.loads(d.read_text())["training"]["train_seconds"] if rc == 0 and d.exists() else None
        out.append({"label": r["label"], "learner": r["learner"], "rc": rc, "train_s": sec,
                    "steps_per_s": round(C.steps / sec) if sec else None})
    stop.set()
    th.join()
    u = peak["util"]
    res = {"level": name, "n": len(runs), "wall_s": round(time.time() - t0), "gpu_util_mean": round(sum(u) / len(u)) if u else None,
           "gpu_mem_peak_mb": peak["mem"], "runs": out}
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--levels", default="1,9,18")
    a = ap.parse_args()
    LOG.mkdir(parents=True, exist_ok=True)
    C = cfg(a.steps)
    RC.GPU_OF.update({s: 0 for s in RC.SCENARIOS})
    g1, g2 = RC.plan_runs(C, "G1"), RC.plan_runs(C, "G2")
    allres = []
    for lv in a.levels.split(","):
        n = int(lv)
        if n == 1:
            for l in ("ppo", "dqn", "ddqn"):
                allres.append(level(C, [next(r for r in g1 if r["learner"] == l and r["scenario"] == "lt")], f"alone-{l}"))
        else:
            allres.append(level(C, (g1 + g2)[:n], f"concurrent-{n}"))
    (LOG / "summary.json").write_text(json.dumps(allres, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
