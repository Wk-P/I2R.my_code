#!/usr/bin/env python3
"""Optuna hyper-parameter search for one latency-study setting (scenario x objective x algorithm), single GPU.

The successor of tune_v6_1_0.py for the latency study: that script scores the AR gap only (no --objective) and maps
the three scenarios to three GPUs. Here a study is one --scen / --objective / --algo; every trial trains that run with
the settings of latency_rl_runs.py (algo_args + BASE: graph net, ar_pen, gamma 1, full episode, EXIT with Masking,
--objective) plus the sampled constructor arguments (train.py --hp), saving a checkpoint every --eval-every steps.
Each checkpoint is scored on the validation set (data/valset_v6.1.0, first --n instances, never the test set) by
latency_ckpt_eval.eval_one, against the exact solution of the same objective:

    value = FAIL_WEIGHT * (1 - completion) + gap          lower is better
    gap   = ar_gap (ar) | lat_gap (lat) | j_gap (joint, absolute J difference), over completely placed instances

completion counts an instance only if it is placed completely with no capacity / privacy violation and no EXIT; any
other instance is a failure. The requirement is 100 % such instances, so the score is lexicographic: one failure out of
--n = 200 costs FAIL_WEIGHT / 200 = 5, more than any gap, so a setting with fewer failures always ranks first and the
gap only decides between equal failure counts. "feasible" (completion == 1) is kept per checkpoint.

Goal: reach the result of the original 15M-step run in fewer steps / less time. --target COMPL,GAP (default: LT
Mask-PPO joint at 15M of latency_full_15m, completion 0.98, J gap 0.731) marks every checkpoint "hit" when completion
>= COMPL and gap <= GAP; a trial records the first step and wall time it hits ("hit_step", "hit_s").

The value is reported to Optuna at every checkpoint (TPE sampler, median pruner); the trial's value is the one at --steps.
Every trial's per-checkpoint records are kept as trial user attributes ("evals") and in its run directory's
ckpt_eval.json (the latency_ckpt_eval.py format).

Panel: the study is a batch, logs/<study name>/manifest.json (schema 3, as latency_rl_runs.py writes it), one run per
trial: key trial<NNN>, params = objective + sampled hyper-parameters (+ score, hit_step, pruned_at as they come), status
running / done / stopped (pruned) / failed; the trial's log is logs/<study name>/t<NNN>_<exp_id>.log.

    setsid nohup .venv/bin/python src/scripts/tune_latency.py --scen lt --objective joint --algo mask_ppo \\
        --trials 24 --steps 5000000 --eval-every 1000000 --parallel 4 > results/tune_latency_lt_joint_mask_ppo.log 2>&1 &
    .venv/bin/python src/scripts/tune_latency.py --smoke                   # 2 trials, tiny budget, space tune_smoke
    .venv/bin/optuna-dashboard sqlite:///results/tune/latency.db
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import optuna

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))
from latency_rl_runs import BASE, NAME, PY, VERSION, algo_args, git_branch, git_commit, mps_start, now, split, write_json   # noqa: E402
from shared.paths import new_exp_id                                         # noqa: E402

GAP = {"ar": "ar_gap", "lat": "lat_gap", "joint": "j_gap"}
FAIL_WEIGHT = 1000.0   # per unit failure rate: one failure in 200 = 5 > any gap (j_gap < ~3, relative gaps < 1)
NO_GAP = 10.0          # gap of a checkpoint that placed no instance completely


def sample(trial: optuna.Trial, learner: str) -> dict:
    """Constructor arguments for train.py --hp (the search space of tune_v6_1_0.py)."""
    if learner == "ppo":
        return {"learning_rate": trial.suggest_float("learning_rate", 3e-5, 1e-3, log=True),
                "n_epochs": trial.suggest_int("n_epochs", 2, 10),
                "clip_range": trial.suggest_float("clip_range", 0.05, 0.3),
                "ent_coef": trial.suggest_float("ent_coef", 1e-4, 2e-2, log=True),
                "gae_lambda": trial.suggest_float("gae_lambda", 0.8, 1.0),
                "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512, 1024]),
                "n_steps": trial.suggest_categorical("n_steps", [256, 512, 1024])}
    return {"learning_rate": trial.suggest_float("learning_rate", 1e-5, 3e-3, log=True),
            "buffer_size": trial.suggest_categorical("buffer_size", [100_000, 300_000, 1_000_000]),
            "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
            "target_update_interval": trial.suggest_categorical("target_update_interval", [250, 500, 1000, 2000, 5000]),
            "train_freq": trial.suggest_categorical("train_freq", [1, 4, 8]),
            "gradient_steps": trial.suggest_categorical("gradient_steps", [1, 2])}


def score(rec: dict, obj: str) -> float:
    g = rec.get(GAP[obj])
    return FAIL_WEIGHT * (1.0 - rec["completion"]) + (NO_GAP if g is None else g)


def _eval(job: dict) -> dict:
    import latency_ckpt_eval as CE                     # imported in the worker: it pins the worker to the CPU
    rec = CE.eval_one(job)["rec"]
    CE.store(job["rdir"], rec, {"objective": job["objective"], "algo": job["algo"], "scenario": job["scenario"]})
    return rec


class Manifest:
    """logs/<batch>/manifest.json for the panel: one run per trial, updated from the trial threads."""

    def __init__(self, a, name: str, log_dir: Path):
        self.path, self.lock = log_dir / "manifest.json", threading.Lock()
        mech, learner = split(a.algo)
        old = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        title = {"zh": f"Optuna 调参 · {a.scen.upper()} {a.algo} {a.objective}（每次试验 {a.steps / 1e6:g}M 步）",
                 "en": f"Optuna tuning · {a.scen.upper()} {a.algo} {a.objective} ({a.steps / 1e6:g}M steps per trial)"}
        self.m = {**old, "schema": 3, "batch": name, "version": old.get("version") or f"{VERSION}-{name}", "purpose": "tune",
                  "commit": git_commit(), "branch": git_branch(), "results_space": a.space, "driver_pid": os.getpid(),
                  "driver_script": "src/scripts/tune_latency.py", "created_at": old.get("created_at") or now(),
                  "updated_at": now(), "title": old.get("title") or title,
                  "label": old.get("label") or f"Optuna · {a.scen.upper()} {a.algo} {a.objective}",
                  "RL_algorithm": [learner.upper()], "strategies": [NAME[mech]], "seeds": [a.seed], "scenarios": [a.scen],
                  "params": {"steps": a.steps, "eval_every": a.eval_every, "objectives": [a.objective], "algos": [a.algo],
                             "trials": a.trials, "n_val": a.n, "target": {"completion": a.t_compl, "gap": a.t_gap},
                             "value": f"{FAIL_WEIGHT:g} * (1 - completion) + {GAP[a.objective]}", "net": "graph",
                             "reward": "ar_pen", "gamma": 1.0, "full_episode": True, "parallel": a.parallel, "device": "cuda"},
                  "groups": old.get("groups", {}), "references": old.get("references", []), "runs": old.get("runs", [])}
        self.base = {"role": "main", "depends_on": [], "RL_algorithm": learner.upper(), "strategy": NAME[mech],
                     "seed": a.seed, "scenario": a.scen, "dir": a.algo}
        self.objective, self.dir = a.objective, log_dir
        with self.lock:
            write_json(self.path, self.m)

    def set(self, number: int, exp_id: str, status: str, log: Path | None = None, **params) -> None:
        with self.lock:
            runs = self.m["runs"]
            r = next((x for x in runs if x.get("exp_id") == exp_id), None)
            if r is None:
                r = {"key": f"trial{number:03d}", "group": f"trial{number:03d}", **self.base,
                     "params": {"objective": self.objective, "trial": number}, "exp_id": exp_id}
                runs.append(r)
                self.m["groups"][r["group"]] = {"algo": self.base["dir"], "objective": self.objective}
            r["status"] = status
            r["params"].update(params)
            self.m["updated_at"] = now()
            write_json(self.path, self.m)


def make_objective(a, env_base: dict, pool: ProcessPoolExecutor, log_dir: Path, man: Manifest):
    mech, learner = split(a.algo)
    points = list(range(a.eval_every, a.steps, a.eval_every))
    lock = threading.Lock()

    def objective(trial: optuna.Trial) -> float:
        hp = sample(trial, learner)
        eid = new_exp_id()
        rdir = ROOT / "results" / a.space / a.scen / a.algo / eid
        cmd = [PY, "-u", "-m", "paper_rl.train", "--scen", a.scen, *algo_args(a.algo), *[x.format(scen=a.scen) for x in BASE],
               "--objective", a.objective, "--steps", str(a.steps), "--seed", str(a.seed), "--device", "cuda",
               "--hp", json.dumps(hp)]
        if points:
            cmd += ["--checkpoints", ",".join(map(str, points))]
        env = {**env_base, "EXP_ID": eid, "RUN_KEY": f"{learner}_{a.objective}", "RUN_GROUP": f"trial{trial.number}",
               "RUN_PARAMS": json.dumps({"trial": trial.number, "objective": a.objective, **hp})}
        log = log_dir / f"t{trial.number:03d}_{eid}.log"
        trial.set_user_attr("exp_id", eid)
        trial.set_user_attr("hp", hp)
        with lock:
            print(f"[{time.strftime('%H:%M:%S')}] trial {trial.number} start {eid} {hp}", flush=True)
        t0 = time.time()
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)
        man.set(trial.number, eid, "running", **hp)
        evals = []

        def check(step: int, f: Path) -> float:
            rec = pool.submit(_eval, {"scenario": a.scen, "objective": a.objective, "algo": a.algo, "n": a.n,
                                      "model": str(f), "rdir": str(rdir), "step": step, "sig": "", "lam": None}).result()
            rec["score"] = round(score(rec, a.objective), 6)
            rec["feasible"] = rec["completion"] == 1.0
            g = rec.get(GAP[a.objective])
            rec["hit"] = rec["completion"] >= a.t_compl and g is not None and g <= a.t_gap
            if rec["hit"] and "hit_step" not in trial.user_attrs:
                trial.set_user_attr("hit_step", step)
                trial.set_user_attr("hit_s", rec["wall_s"])
                man.set(trial.number, eid, "running", hit_step=step, hit_s=rec["wall_s"])
            man.set(trial.number, eid, "running", score=rec["score"], score_step=step, completion=rec["completion"],
                    gap=rec.get(GAP[a.objective]))
            rec["wall_s"] = round(time.time() - t0)
            evals.append(rec)
            trial.set_user_attr("evals", evals)
            with lock:
                print(f"[{time.strftime('%H:%M:%S')}] trial {trial.number} {step:>10,} | compl {rec['completion']:.3f} "
                      f"{GAP[a.objective]} {rec.get(GAP[a.objective])} | score {rec['score']:.4f}", flush=True)
            return rec["score"]

        try:
            todo = list(points)
            while todo or p.poll() is None:
                f = rdir / f"ckpt_{todo[0]}_{eid}.zip" if todo else None
                if f is not None and f.exists() and time.time() - f.stat().st_mtime > 5:   # written completely
                    s = check(todo.pop(0), f)
                    trial.report(s, evals[-1]["step"])
                    if trial.should_prune():
                        trial.set_user_attr("pruned_at", evals[-1]["step"])
                        man.set(trial.number, eid, "stopped", pruned_at=evals[-1]["step"])
                        raise optuna.TrialPruned()
                    continue
                if p.poll() is not None:
                    break
                time.sleep(a.poll)
            final = next(iter(sorted(rdir.glob(f"model_{eid}_*"))), None) if p.wait() == 0 else None
            if final is None:
                man.set(trial.number, eid, "failed")
                raise RuntimeError(f"trial {trial.number}: train.py exit {p.returncode} / no final model (log {log})")
            trial.set_user_attr("train_s", round(time.time() - t0))
            v = check(a.steps, final)
            man.set(trial.number, eid, "done", train_s=round(time.time() - t0))
            return v
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()

    return objective


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scen", default="lt")
    ap.add_argument("--objective", default="joint", choices=list(GAP))
    ap.add_argument("--algo", default="mask_ppo", help="a train.py algorithm without Lagrange (mask_ppo, ppo, repair_dqn, ...)")
    ap.add_argument("--trials", type=int, default=24, help="finished trials the study should have")
    ap.add_argument("--steps", type=int, default=5_000_000)
    ap.add_argument("--target", default="0.98,0.731", help="COMPL,GAP of the run to match (default LT mask_ppo joint 15M)")
    ap.add_argument("--eval-every", type=int, default=1_000_000)
    ap.add_argument("--parallel", type=int, default=4, help="concurrent trials (one GPU, CUDA MPS)")
    ap.add_argument("--n", type=int, default=200, help="validation instances")
    ap.add_argument("--seed", type=int, default=1, help="training seed of every trial and seed of the sampler")
    ap.add_argument("--startup", type=int, default=6, help="random trials before TPE, and trials before the pruner acts")
    ap.add_argument("--enqueue", default=None, metavar="JSON",
                    help="list of full parameter dicts to run first (e.g. the defaults and known good settings)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.t_compl, a.t_gap = map(float, a.target.split(","))
    if split(a.algo)[0] == "lagrange":
        sys.exit("Lagrange algorithms are not supported (the checkpoint score would need the multiplier)")
    if a.smoke:
        a.trials, a.steps, a.eval_every, a.parallel, a.n, a.startup = 2, 61_440, 20_480, 2, 20, 1
    a.space, a.poll = ("tune_smoke" if a.smoke else "tune_latency"), (2 if a.smoke else 20)
    name = f"latency-{a.scen}-{a.objective}-{a.algo}" + ("-smoke" if a.smoke else "")
    log_dir = ROOT / "logs" / name                      # the panel's batch directory
    log_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "tune").mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    env.update(mps_start(), RESULTS_SPACE=a.space, PAPER_VERSION=VERSION, PYTHONUNBUFFERED="1", NOTIFY_EMAIL_TO="",
               RUN_BATCH=name, RUN_ROLE="tune", TRAIN_SEED=str(a.seed))
    storage = f"sqlite:///{ROOT / 'results' / 'tune' / ('latency_smoke.db' if a.smoke else 'latency.db')}"
    study = optuna.create_study(study_name=name, storage=storage, load_if_exists=True, direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=a.seed, multivariate=True, n_startup_trials=a.startup),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=a.startup, n_warmup_steps=0))
    study.set_user_attr("search", {"scen": a.scen, "objective": a.objective, "algo": a.algo, "steps": a.steps,
                                   "eval_every": a.eval_every, "n_val": a.n, "seed": a.seed,
                                   "target": [a.t_compl, a.t_gap], "value": f"{FAIL_WEIGHT:g} * (1 - completion) + {GAP[a.objective]} on valset_v6.1.0[:{a.n}]"})
    for params in json.loads(a.enqueue) if a.enqueue else []:
        study.enqueue_trial(params, skip_if_exists=True)
    left = a.trials - len([t for t in study.trials if t.state.is_finished()])
    print(f"=== {name}: {left} trials to run, {a.parallel} at once, {a.steps:,} steps, eval every {a.eval_every:,} ===", flush=True)
    with ProcessPoolExecutor(max(2, a.parallel), mp_context=mp.get_context("spawn")) as pool:
        if left > 0:
            study.optimize(make_objective(a, env, pool, log_dir, Manifest(a, name, log_dir)), n_trials=left, n_jobs=a.parallel,
                           catch=(RuntimeError,), gc_after_trial=True)
    done = sorted((t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE), key=lambda t: t.value)
    for t in done[:5]:
        fin = (t.user_attrs.get("evals") or [{}])[-1]
        print(f"  trial {t.number:3d} value {t.value:.4f} compl {fin.get('completion')} feasible {fin.get('feasible')} train {t.user_attrs.get('train_s')}s {t.user_attrs.get('hp')}", flush=True)
        print(f"      hit target at {t.user_attrs.get('hit_step')} steps / {t.user_attrs.get('hit_s')} s", flush=True)


if __name__ == "__main__":
    main()
