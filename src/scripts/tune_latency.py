#!/usr/bin/env python3
"""Optuna hyper-parameter search for one latency-study setting (scenario x objective x algorithm), single GPU.

The successor of tune_v6_1_0.py for the latency study: that script scores the AR gap only (no --objective) and maps
the three scenarios to three GPUs. Here a study is one --scen / --objective / --algo; every trial trains that run with
the settings of latency_rl_runs.py (algo_args + BASE: graph net, ar_pen, gamma 1, full episode, EXIT with Masking,
--objective) plus the sampled constructor arguments (train.py --hp), saving a checkpoint every --eval-every steps.
Each checkpoint is scored on the validation set (data/valset_v6.1.0, first --n instances, never the test set) by
latency_ckpt_eval.eval_one, against the exact solution of the same objective, by the relative gap over ALL instances:

    g     = gap_all of latency_ckpt_eval: the relative gap over ALL instances, ordered as the reward orders them --
            a completed instance counts min(gap, 1) (joint: (J* - max(J, 0)) / J*, J clipped at 0 as the reward
            max(J, 0) + eps), a failure 1 + (1 - placed / M), so every failure ranks below every completion
    gap   = ar_gap (ar) | lat_gap (lat) | j_gap_rel (joint, (J* - J) / J*): the unclipped mean over completely placed
            instances, kept per checkpoint for the report

completion counts an instance only if it is placed completely with no capacity / privacy violation and no EXIT; any
other instance is a failure (the constraints stay hard). "feasible" (completion == 1) is kept per checkpoint.

Goal (2026-12-10): screen hyper-parameters fast on short runs (default 5M steps): the best setting is the one whose
relative gap falls fastest, falls most and ends lowest. The trial's value combines the curve and its end:

    value = 0.5 * mean(g over the checkpoints) + 0.5 * g(final)                 lower is better

The mean over the checkpoints is the area under the curve (fast descent = small area); with a common starting point the
largest drop is the lowest end. At every checkpoint the running mean of g so far is reported to Optuna (TPE sampler,
median pruner), so a trial that falls slower than the median by then is pruned. --target G marks a checkpoint "hit"
when g <= G (default 0.05, the 5 % target); a trial records the first step and wall time it hits ("hit_step", "hit_s").
Every trial's per-checkpoint records are kept as trial user attributes ("evals") and in its run directory's
ckpt_eval.json (the latency_ckpt_eval.py format).

Panel: the study is a batch, logs/<study name>/manifest.json (schema 3, as latency_rl_runs.py writes it), one run per
trial: key trial<NNN>, params = objective + sampled hyper-parameters (+ score, auc, value, hit_step, pruned_at as they
come), status running / done / stopped (pruned) / failed; the trial's log is logs/<study name>/t<NNN>_<exp_id>.log.

    setsid nohup .venv/bin/python src/scripts/tune_latency.py --scen eq --objective joint --algo ppo \\
        --trials 30 --steps 5000000 --eval-every 1000000 --parallel 6 > results/tune-eq-joint-ppo-5m.log 2>&1 &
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
from latency_rl_runs import BASE, NAME, PY, VERSION, algo_args, mps_start, split   # noqa: E402
from shared.batch_manifest import TrainingBatch                              # noqa: E402
from shared.paths import new_exp_id                                         # noqa: E402

GAP = {"ar": "ar_gap", "lat": "lat_gap", "joint": "j_gap_rel"}   # relative gap of every objective
VALUE = "0.5 * mean(g over checkpoints) + 0.5 * g(final), g = gap_all (completed min(gap, 1), failure 1 + unplaced share)"


def sample(trial: optuna.Trial, learner: str) -> dict:
    """Constructor arguments for train.py --hp (the search space of tune_v6_1_0.py)."""
    if learner == "ppo":
        return {"learning_rate": trial.suggest_float("learning_rate", 3e-5, 1e-3, log=True),
                "n_epochs": trial.suggest_int("n_epochs", 2, 10),
                "clip_range": trial.suggest_float("clip_range", 0.05, 0.3),
                "ent_coef": trial.suggest_float("ent_coef", 1e-4, 2e-2, log=True),
                "gae_lambda": trial.suggest_float("gae_lambda", 0.8, 1.0),
                "batch_size": trial.suggest_categorical("batch_size", [256, 512, 1024, 2048, 4096]),
                "n_steps": trial.suggest_categorical("n_steps", [512, 1024, 2048, 4096])}   # x 40 envs per update
    return {"learning_rate": trial.suggest_float("learning_rate", 1e-5, 3e-3, log=True),
            "buffer_size": trial.suggest_categorical("buffer_size", [100_000, 300_000, 1_000_000]),
            "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
            "target_update_interval": trial.suggest_categorical("target_update_interval", [250, 500, 1000, 2000, 5000]),
            "train_freq": trial.suggest_categorical("train_freq", [1, 4, 8]),
            "gradient_steps": trial.suggest_categorical("gradient_steps", [1, 2])}


def score(rec: dict, obj: str) -> float:
    """g: the relative gap over all instances (latency_ckpt_eval gap_all)."""
    return rec["gap_all"]


def _eval(job: dict) -> dict:
    import latency_ckpt_eval as CE                     # imported in the worker: it pins the worker to the CPU
    rec = CE.eval_one(job)["rec"]
    CE.store(job["rdir"], rec, {"objective": job["objective"], "algo": job["algo"], "scenario": job["scenario"]})
    return rec


class Manifest:
    """logs/<batch>/manifest.json for the panel (docs/data_spec.md §2, purpose tune): one run per trial, updated from the
    trial threads; written and checked by shared.batch_manifest.TrainingBatch."""

    def __init__(self, a, name: str, log_dir: Path):
        mech, learner = split(a.algo)
        self.tb = TrainingBatch(name)
        old = self.tb.old
        title = {"zh": f"Optuna 调参 · {a.scen.upper()} {a.algo} {a.objective}（每次试验 {a.steps / 1e6:g}M 步）",
                 "en": f"Optuna tuning · {a.scen.upper()} {a.algo} {a.objective} ({a.steps / 1e6:g}M steps per trial)"}
        self.tb.start("tune", __file__, version=old.get("version") or f"{VERSION}-{name}", results_space=a.space,
                      title=old.get("title") or title,
                      label=old.get("label") or f"Optuna · {a.scen.upper()} {a.algo} {a.objective}",
                      RL_algorithm=[learner.upper()], strategies=[NAME[mech]], seeds=[a.seed], scenarios=[a.scen],
                      params={"steps": a.steps, "eval_every": a.eval_every, "objectives": [a.objective], "algos": [a.algo],
                              "trials": a.trials, "n_val": a.n, "target": {"gap": a.target},
                              "value": VALUE, "gap": GAP[a.objective], "net": "graph",
                              "reward": "ar_pen", "gamma": 1.0, "full_episode": True, "parallel": a.parallel, "device": "cuda"})
        self.base = {"role": "main", "depends_on": [], "RL_algorithm": learner.upper(), "strategy": NAME[mech],
                     "seed": a.seed, "scenario": a.scen, "dir": a.algo}
        self.objective = a.objective

    def set(self, number: int, exp_id: str, status: str, log: Path | None = None, **params) -> None:
        with self.tb.lock:
            known = any(x.get("exp_id") == exp_id for x in self.tb.m["runs"])
        if known:
            self.tb.update_run(exp_id, status, log, **params)
            return
        group = f"trial{number:03d}"
        self.tb.m["groups"][group] = {"algo": self.base["dir"], "objective": self.objective}
        self.tb.put_run({"key": group, "group": group, **self.base, "exp_id": exp_id, "status": status,
                         "params": {"objective": self.objective, "trial": number, **params}}, log=log)


STUDY_KEYS = ("step", "score", "auc", "completion", "j_gap_rel", "ar_gap", "lat_gap", "pass_rate", "wall_s")
_study_lock = threading.Lock()


def write_study(study: optuna.Study, a, name: str, log_dir: Path, importance: bool = False) -> None:
    """logs/<batch>/study.json for the panel's tuning page (docs/data_spec.md §2.3): every trial with its parameters,
    its curve of g per checkpoint and its value; the parameter importances when asked (after a trial ends)."""
    with _study_lock:
        trials = []
        for t in study.get_trials(deepcopy=False):
            ua = t.user_attrs
            trials.append({"number": t.number, "state": t.state.name.lower(), "exp_id": ua.get("exp_id"),
                           "params": t.params, "value": t.value, "parts": ua.get("value_parts"),
                           "pruned_at": ua.get("pruned_at"), "hit_step": ua.get("hit_step"), "train_s": ua.get("train_s"),
                           "start": t.datetime_start.isoformat(timespec="seconds") if t.datetime_start else None,
                           "end": t.datetime_complete.isoformat(timespec="seconds") if t.datetime_complete else None,
                           "curve": [{k: e.get(k) for k in STUDY_KEYS} for e in ua.get("evals") or []]})
        out = log_dir / "study.json"
        old = D_read(out)
        imp = old.get("importance")
        if importance and sum(t["state"] == "complete" for t in trials) >= 3:
            try:
                imp = {k: round(v, 4) for k, v in optuna.importance.get_param_importances(study).items()}
            except Exception as e:                                # noqa: BLE001 -- importance is optional
                print(f"importance: {e}", flush=True)
        done = [t for t in trials if t["state"] == "complete"]
        best = min(done, key=lambda t: t["value"])["number"] if done else None
        doc = {"schema": 1, "study": name, "space": a.space, "scenario": a.scen, "objective": a.objective, "algo": a.algo, "steps": a.steps,
               "eval_every": a.eval_every, "n_val": a.n, "trials_planned": a.trials, "target": a.target, "value": VALUE,
               "gap": GAP[a.objective], "direction": "minimize", "best": best, "importance": imp,
               "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "trials": trials}
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1))
        tmp.replace(out)


def D_read(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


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
            rec["hit"] = rec["score"] <= a.target
            if rec["hit"] and "hit_step" not in trial.user_attrs:
                trial.set_user_attr("hit_step", step)
                trial.set_user_attr("hit_s", rec["wall_s"])
                man.set(trial.number, eid, "running", hit_step=step, hit_s=rec["wall_s"])
            evals_g = [e["score"] for e in evals] + [rec["score"]]
            rec["auc"] = round(sum(evals_g) / len(evals_g), 6)         # running mean of g: the curve so far
            man.set(trial.number, eid, "running", score=rec["score"], auc=rec["auc"], score_step=step,
                    completion=rec["completion"], gap=rec.get(GAP[a.objective]))
            rec["wall_s"] = round(time.time() - t0)
            evals.append(rec)
            trial.set_user_attr("evals", evals)
            write_study(trial.study, a, log_dir.name, log_dir)
            with lock:
                print(f"[{time.strftime('%H:%M:%S')}] trial {trial.number} {step:>10,} | compl {rec['completion']:.3f} "
                      f"{GAP[a.objective]} {rec.get(GAP[a.objective])} | g {rec['score']:.4f} auc {rec['auc']:.4f}", flush=True)
            return rec["auc"]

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
            auc = check(a.steps, final)
            v = round(0.5 * auc + 0.5 * evals[-1]["score"], 6)
            trial.set_user_attr("value_parts", {"auc": auc, "final": evals[-1]["score"]})
            man.set(trial.number, eid, "done", train_s=round(time.time() - t0), value=v)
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
    ap.add_argument("--target", type=float, default=0.05, help="relative gap g that counts as a hit (5 %% target)")
    ap.add_argument("--name", default=None, help="study / panel batch name (default tune-<scen>-<objective>-<algo>-<steps>m)")
    ap.add_argument("--eval-every", type=int, default=1_000_000)
    ap.add_argument("--parallel", type=int, default=4, help="concurrent trials (one GPU, CUDA MPS)")
    ap.add_argument("--n", type=int, default=200, help="validation instances")
    ap.add_argument("--seed", type=int, default=1, help="training seed of every trial and seed of the sampler")
    ap.add_argument("--startup", type=int, default=6, help="random trials before TPE, and trials before the pruner acts")
    ap.add_argument("--enqueue", default=None, metavar="JSON",
                    help="list of full parameter dicts to run first (e.g. the defaults and known good settings)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if split(a.algo)[0] == "lagrange":
        sys.exit("Lagrange algorithms are not supported (the checkpoint score would need the multiplier)")
    if a.smoke:
        a.trials, a.steps, a.eval_every, a.parallel, a.n, a.startup = 2, 61_440, 20_480, 2, 20, 1
    a.space, a.poll = ("tune_smoke" if a.smoke else "tune_latency"), (2 if a.smoke else 20)
    name = (a.name or f"tune-{a.scen}-{a.objective}-{a.algo}-{a.steps / 1e6:g}m") + ("-smoke" if a.smoke else "")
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
                                   "target": a.target, "value": f"{VALUE}, gap = {GAP[a.objective]} on valset_v6.1.0[:{a.n}]"})
    for params in json.loads(a.enqueue) if a.enqueue else []:
        study.enqueue_trial(params, skip_if_exists=True)
    left = a.trials - len([t for t in study.trials if t.state.is_finished()])
    print(f"=== {name}: {left} trials to run, {a.parallel} at once, {a.steps:,} steps, eval every {a.eval_every:,} ===", flush=True)
    with ProcessPoolExecutor(max(2, a.parallel), mp_context=mp.get_context("spawn")) as pool:
        if left > 0:
            study.optimize(make_objective(a, env, pool, log_dir, Manifest(a, name, log_dir)), n_trials=left, n_jobs=a.parallel,
                           catch=(RuntimeError,), gc_after_trial=True,
                           callbacks=[lambda st, _t: write_study(st, a, name, log_dir, importance=True)])
    write_study(study, a, name, log_dir, importance=True)
    done = sorted((t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE), key=lambda t: t.value)
    for t in done[:5]:
        fin = (t.user_attrs.get("evals") or [{}])[-1]
        print(f"  trial {t.number:3d} value {t.value:.4f} compl {fin.get('completion')} feasible {fin.get('feasible')} train {t.user_attrs.get('train_s')}s {t.user_attrs.get('hp')}", flush=True)
        print(f"      curve {t.user_attrs.get('value_parts')}, hit target at {t.user_attrs.get('hit_step')} steps / {t.user_attrs.get('hit_s')} s", flush=True)


if __name__ == "__main__":
    main()
