#!/usr/bin/env python3
"""Train the latency-study policies (--algos, default Masking + PPO; objective ar / lat / joint) with paired settings.

--algos takes any train.py algorithm ({, mask_, lagrange_, repair_} x {ppo, dqn, ddqn}); per algorithm the settings of
the original 12-group experiment (algo_args): EXIT with Masking only, lambda_max per learner, PPO 6 epochs, DQN / DDQN
epsilon over 2M steps. Runs go to results/<space>/<scen>/<algo>/; mask_ppo models are listed in runs_seed<s>.json as
before, every other algorithm in runs_<algo>_seed<s>.json.

    .venv/bin/python src/scripts/latency_rl_runs.py --steps 200000 --seeds 1 --space latency_rl_short
    .venv/bin/python src/scripts/latency_rl_runs.py --steps 10000000 --seeds 1,2,3 --space latency_rl --parallel 9 \\
        --label "时延 · 正式" --title "..." --checkpoints 1000000,2000000

Per scenario and seed the three runs differ only in --objective: same training pool (results/sup_diag/<scen>.json,
inputs seeded per pool index), seed, network, hyperparameters (the thesis' Mask-PPO: --n-epochs 6, gamma 1, full
episode, EXIT) and number of steps. Runs go to results/<space>/<scen>/mask_ppo/<exp_id>/; the log of each run to
results/<space>/logs/; results/<space>/runs_seed<s>.json maps scenario -> objective -> final model, for
src/scripts/latency_rl_eval.py. It is updated as each run ends and merged with what is there, so a later call for
other scenarios or an interrupted call keeps the finished runs. --parallel runs at once (GPU).

CUDA MPS (on with --device cuda unless --no-mps): the daemon is started if it does not run yet, with the project's
pipe directory logs/mps/pipe, and every run gets that directory in its environment. It is left running at the end.

Continue training (--resume-from SPACE): every run loads the final model of the same seed, scenario and objective
from results/SPACE/runs_seed<s>.json (weights, optimiser state, step count; train.py --resume) and trains --steps MORE
steps; --checkpoints are total step counts (the step count goes on from the loaded model). Example, 10M -> 100M:

    .venv/bin/python src/scripts/latency_rl_runs.py --resume-from latency_rl_probe10m --steps 90000000 --seeds 1,2,3 \
        --space latency_rl_100m --parallel 9 --checkpoints 20000000,40000000,70000000

Evaluation (unless --no-eval): the batch = training + evaluation. While training, latency_ckpt_eval.py watches the
batch and evaluates every finished run's checkpoints on the validation set (ckpt_eval.json, --val-n instances); after
the last run it evaluates them on the test set (ckpt_eval_test.json, --test-n instances, default all 5000). Both are
planned in the manifest ("evaluation") and report their progress in logs/<batch>/eval/<stage>.json, logs in
logs/<batch>/eval_<stage>.log (docs/data_spec.md §2.1). A batch whose training is done but whose evaluation is not:
relaunch with the same arguments and --skip-done -- nothing trains, the evaluation stages run.

Panel: each run gets EXP_ID / RUN_* in its environment and logs/<batch>/manifest.json (batch = --batch, default the
space) lists every run with its status. A later call with the same batch adds its runs to the manifest; a run with
the same seed, scenario and objective replaces the earlier entry.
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
sys.path.insert(0, str(ROOT / "src"))
from shared.batch_manifest import TrainingBatch  # noqa: E402
from paper_rl import latency as LAT  # noqa: E402
from shared.paths import new_exp_id  # noqa: E402

PY = sys.executable
BASE = ["--net", "graph", "--reward", "ar_pen", "--gamma", "1.0", "--full-episode", "--train-pool", "results/sup_diag/{scen}.json", "--test-set", "data/testset_v6.0.4/{scen}.json"]
VERSION = LAT.PROBLEM_VERSION.removeprefix("v")      # 8.0.0: the problem version (paper_rl.latency)
# Per-algorithm settings of the original 12-group experiment (v5.0.3 / v5.3.x): lambda_max per learner from the v5.0.3
# sweep, DQN / DDQN epsilon 1.0 -> 0 over a fixed 2M steps, PPO 6 epochs per update, EXIT only with Masking.
LAMBDA_MAX = {"ppo": "2", "dqn": "1", "ddqn": "5"}
EPS_STEPS = "2000000"
# Mask PPO is plain MaskablePPO (every environment step is one training sample), the method of the earlier good results
# and of the main table. --branch trains same-state branching instead (paper_rl/branch_ppo.py, K = 4; supplementary only):
# --steps then counts environment steps, branch rollouts included (train.py --budget env), ~1/5 of the training samples.
BRANCH_K = "4"
NAME = {"none": "unconstrained", "mask": "maskable", "lagrange": "lagrangian", "repair": "repair"}


def split(algo: str) -> tuple[str, str]:
    """'mask_ddqn' -> ('mask', 'ddqn'); 'ppo' -> ('none', 'ppo')"""
    mech, _, learner = algo.rpartition("_")
    return mech or "none", learner


def algo_args(algo: str, branch: bool = False) -> list[str]:
    mech, learner = split(algo)
    x = ["--algo", algo]
    if mech == "mask":
        x += ["--exit-action"]
    if algo == "mask_ppo" and branch:
        x += ["--branch-k", BRANCH_K, "--budget", "env"]
    if mech == "lagrange":
        x += ["--lambda-max", LAMBDA_MAX[learner]]
    x += ["--n-epochs", "6"] if learner == "ppo" else ["--eps-steps", EPS_STEPS]
    return x


def runs_file(space: Path, algo: str, seed: int) -> Path:
    """mask_ppo keeps the name runs_seed<s>.json of the earlier batches; every other algorithm runs_<algo>_seed<s>.json."""
    return space / (f"runs_seed{seed}.json" if algo == "mask_ppo" else f"runs_{algo}_seed{seed}.json")


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def mps_env() -> dict:
    d = ROOT / "logs" / "mps"
    return {"CUDA_MPS_PIPE_DIRECTORY": str(d / "pipe"), "CUDA_MPS_LOG_DIRECTORY": str(d / "log")}


def mps_start() -> dict:
    """Start the MPS daemon unless it runs already; return the environment that makes a CUDA process use it."""
    env = mps_env()
    for v in env.values():
        Path(v).mkdir(parents=True, exist_ok=True)
    running = subprocess.run(["pgrep", "-u", str(os.getuid()), "-x", "nvidia-cuda-mps"], capture_output=True).returncode == 0
    if (Path(env["CUDA_MPS_PIPE_DIRECTORY"]) / "control").exists() and running:
        print(f"mps: daemon already running (pipe {env['CUDA_MPS_PIPE_DIRECTORY']})", flush=True)
    else:
        subprocess.run(["nvidia-cuda-mps-control", "-d"], env={**os.environ, **env}, check=True)
        print(f"mps: daemon started (pipe {env['CUDA_MPS_PIPE_DIRECTORY']})", flush=True)
    return env


def git_commit() -> str | None:
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() or None


def git_branch() -> str | None:
    """The checked-out branch (None when detached): the panel groups batches by it."""
    r = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    b = r.stdout.strip()
    return None if b in ("", "HEAD") else b


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


class Manifest:
    """logs/<batch>/manifest.json (docs/data_spec.md §2), written and checked by shared.batch_manifest.TrainingBatch."""

    def __init__(self, a, mps: bool):
        self.tb = TrainingBatch(a.batch)
        old = self.tb.old
        seeds = sorted({*old.get("seeds", []), *(int(s) for s in a.seeds.split(","))})
        scens = list(dict.fromkeys([*old.get("scenarios", []), *a.scen.split(",")]))
        objs = list(dict.fromkeys([*(old.get("params") or {}).get("objectives", []), *a.objectives.split(",")]))
        algos = list(dict.fromkeys([*(old.get("params") or {}).get("algos", ["mask_ppo"] if old else []), *a.algos.split(",")]))
        params = {**(old.get("params") or {}), "steps": a.steps, "objectives": objs, "algos": algos, "net": "graph",
                  "reward": "ar_pen", "gamma": 1.0, "n_epochs_ppo": 6, "eps_steps_dqn": int(EPS_STEPS),
                  "lambda_max": {split(x)[1].upper(): float(LAMBDA_MAX[split(x)[1]]) for x in algos if split(x)[0] == "lagrange"},
                  "full_episode": True, "exit_action": "maskable",
                  "train_pool": "results/sup_diag/{scen}.json", "parallel": a.parallel, "device": a.device, "mps": mps,
                  "mask_ppo_branch_k": int(BRANCH_K) if a.branch and not a.no_branch else 0, "budget": "env_steps",
                  "problem": LAT.PROBLEM_VERSION}   # v8: Manhattan distance, latency independent of requests
        if a.checkpoints:
            params["checkpoints"] = [int(x) for x in a.checkpoints.split(",")]
        # the batch's evaluation stages (docs/data_spec.md §2.1); each stage reports itself in logs/<batch>/eval/
        evaluation = [] if a.no_eval else [
            {"stage": "val", "set": "val", "n": a.val_n, "when": "while training", "script": "src/scripts/latency_ckpt_eval.py"},
            {"stage": "test", "set": "test", "n": a.test_n, "when": "after training", "script": "src/scripts/latency_ckpt_eval.py"}]
        title = old.get("title") or {"zh": a.space, "en": a.space}
        if a.title:
            title = {"zh": a.title, "en": a.title_en or a.title}
        exp_fields = {k: v for k, v in (("parent", a.parent), ("config_path", a.config), ("desc", a.desc),
                                        ("launched_by", "exp" if os.environ.get("EXP_UNIT") else None),
                                        ("unit", os.environ.get("EXP_UNIT"))) if v}
        self.tb.start(old.get("purpose", "main"), __file__, **exp_fields,
                      version=old.get("version") or f"{VERSION}-{a.batch}",
                      results_space=a.space, title=title, label=a.label or old.get("label") or a.space,
                      RL_algorithm=list(dict.fromkeys(split(x)[1].upper() for x in algos)),
                      strategies=list(dict.fromkeys(NAME[split(x)[0]] for x in algos)), seeds=seeds, scenarios=scens,
                      groups={f"{x}_{o}": {"algo": x, "objective": o} for x in algos for o in objs}, params=params,
                      evaluation=evaluation)
        self.m = self.tb.m

    def set_run(self, algo: str, seed: int, scen: str, obj: str, exp_id: str, status: str, log: Path,
                variant: str | None = None, train_args: list[str] | None = None) -> None:
        mech, learner = split(algo)
        vs = f"_{variant}" if variant else ""
        params = {"objective": obj, **({"variant": variant, "train_args": train_args} if variant else {})}
        same = lambda r: (r.get("seed") == seed and r.get("scenario") == scen and r.get("dir", "mask_ppo") == algo
                          and (r.get("params") or {}).get("objective") == obj and r.get("variant") == variant)
        self.tb.put_run({"key": f"{learner}_{NAME[mech]}_{obj}{vs}", "role": "main", "group": f"{algo}_{obj}{vs}",
                         "depends_on": [], "RL_algorithm": learner.upper(), "strategy": NAME[mech], "seed": seed,
                         "scenario": scen, "params": params, "dir": algo, "exp_id": exp_id, "status": status,
                         **({"variant": variant} if variant else {})}, same, log)   # log linked once it exists


def final_model(log: Path) -> str | None:
    line = [x for x in log.read_text(encoding="utf-8", errors="replace").splitlines() if "saved -> " in x]
    if not line:
        return None
    model = next(Path(line[-1].split("saved -> ")[1].strip()).glob("model_*"), None)
    return str(model.resolve().relative_to(ROOT)).replace("\\", "/") if model else None


def record_model(space: Path, algo: str, seed: int, scen: str, obj: str, model: str) -> None:
    """Merge one finished run into results/<space>/runs_file(algo, seed)."""
    path = runs_file(space, algo, seed)
    runs = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    runs.setdefault(scen, {})[obj] = model
    write_json(path, runs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--scen", default="lt,eq,gt")
    ap.add_argument("--objectives", default="ar,lat,joint")
    ap.add_argument("--algos", default="mask_ppo", help="comma list of train.py algorithms, e.g. ppo,mask_ppo,lagrange_dqn")
    ap.add_argument("--space", required=True, help="RESULTS_SPACE, e.g. latency_rl_short (short) or latency_rl (formal)")
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--checkpoints", default=None)
    ap.add_argument("--resume-from", default=None, metavar="SPACE",
                    help="continue the final models listed in results/SPACE/runs_seed<s>.json; --steps = steps to add")
    ap.add_argument("--variants", default=None, metavar="JSON",
                    help='hyperparameter variants, e.g. {"base": [], "lr_half": ["--lr", "1.5e-4"]}: every job runs once '
                         'per variant with these train.py arguments appended (they override algo_args); not with --resume-from')
    ap.add_argument("--no-mps", action="store_true", help="do not use CUDA MPS")
    ap.add_argument("--branch", action="store_true",
                    help="Mask PPO with same-state branching (--branch-k 4 --budget env); supplementary, not the main table")
    ap.add_argument("--no-branch", action="store_true", help="plain Mask PPO; the default now, kept for older configs")
    ap.add_argument("--skip-done", action="store_true",
                    help="skip jobs whose final model is already in results/<space>/runs_seed<s>.json (relaunch after a crash)")
    ap.add_argument("--exclude", default="", metavar="ALGO:SCEN:OBJ,...",
                    help="skip these jobs, e.g. ones still running under an earlier driver")
    ap.add_argument("--adopt", default="", metavar="PID:ALGO:SCEN:OBJ:EXP_ID,...",
                    help="runs still going under a dead earlier driver (seed = first of --seeds): counted in --parallel, "
                         "their model recorded from the log when the process exits; also skipped as jobs")
    ap.add_argument("--batch", default=None, help="panel batch name (logs/<batch>/manifest.json); default the space")
    ap.add_argument("--parent", default=None, help="batch that launched this one (exp pipeline); shown in the panel")
    ap.add_argument("--config", default=None, help="config file this batch was launched from (configs/...yaml, by exp)")
    ap.add_argument("--desc", default=None, help="descriptive string (zh) of this batch, from its config")
    ap.add_argument("--label", default=None, help="short panel label; kept from the manifest when omitted")
    ap.add_argument("--title", default=None, help="panel title (zh); kept from the manifest when omitted")
    ap.add_argument("--title-en", default=None)
    ap.add_argument("--no-eval", action="store_true",
                    help="skip the evaluation stage (default: latency_ckpt_eval.py on val while training, on test after)")
    ap.add_argument("--val-n", type=int, default=200, help="validation instances per checkpoint (eval stage)")
    ap.add_argument("--test-n", type=int, default=5000, help="test instances per checkpoint (eval stage, after training)")
    ap.add_argument("--eval-workers", type=int, default=4, help="val watcher workers while training; test uses 4x")
    a = ap.parse_args()
    a.batch = a.batch or a.space
    space = ROOT / "results" / a.space
    (space / "logs").mkdir(parents=True, exist_ok=True)
    use_mps = a.device.startswith("cuda") and not a.no_mps
    env = dict(os.environ, RESULTS_SPACE=a.space, NOTIFY_EMAIL_TO="", PYTHONUNBUFFERED="1", PAPER_VERSION=VERSION,
               RUN_BATCH=a.batch, RUN_ROLE="main")
    if use_mps:
        env.update(mps_start())
    else:
        for k in mps_env():
            env.pop(k, None)
    variants = json.loads(a.variants) if a.variants else {None: []}
    if a.variants and a.resume_from:
        sys.exit("--variants cannot be combined with --resume-from")
    jobs = [(al, int(s), sc, o, v) for al in a.algos.split(",") for s in a.seeds.split(",") for sc in a.scen.split(",")
            for o in a.objectives.split(",") for v in variants]
    adopt = [x.split(":") for x in a.adopt.split(",") if x]
    excl = {tuple(x.split(":")) for x in a.exclude.split(",") if x} | {(al, sc, o) for _, al, sc, o, _ in adopt}
    def done(algo, seed, scen, obj, v):
        path = runs_file(space, algo if not v else f"{algo}_{v}", seed)
        return bool(path.exists() and json.loads(path.read_text(encoding="utf-8")).get(scen, {}).get(obj))
    skipped = [j for j in jobs if (j[0], j[2], j[3]) in excl or (a.skip_done and done(*j))]
    jobs = [j for j in jobs if j not in skipped]
    print(f"skipped {len(skipped)} jobs (done / excluded), {len(jobs)} to run", flush=True)
    resume = {}
    if a.resume_from:
        missing = []
        for algo, seed, scen, obj, _ in jobs:
            path = runs_file(ROOT / "results" / a.resume_from, algo, seed)
            model = (json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}).get(scen, {}).get(obj)
            if model and any((ROOT / f"{model}{ext}").exists() for ext in ("", ".zip")):
                resume[(algo, seed, scen, obj, None)] = model
            else:
                missing.append(f"{algo} seed {seed} {scen} {obj}")
        if missing:
            sys.exit(f"--resume-from {a.resume_from}: no final model for " + ", ".join(missing))
        if a.resume_from == a.space:
            sys.exit("--resume-from must name another space than --space (runs_seed<s>.json would be overwritten)")
    man = Manifest(a, use_mps)
    if resume:
        man.m["params"].update(resume_from=a.resume_from, steps_added=a.steps,
                               resumed_models={f"{k[0]}_s{k[1]}_{k[2]}_{k[3]}": v for k, v in resume.items()})

    plan = {j: new_exp_id() for j in jobs}
    logname = lambda algo, seed, scen, obj, v: space / "logs" / f"{scen}_{algo}_{obj}{f'_{v}' if v else ''}_s{seed}.log"
    for (algo, seed, scen, obj, v), exp_id in plan.items():
        man.set_run(algo, seed, scen, obj, exp_id, "queued", logname(algo, seed, scen, obj, v), v, variants[v] if v else None)
    running, failed = [], []
    for pid, algo, scen, obj, exp_id in adopt:              # a stand-in for Popen: poll() by pid, return code unknown
        class Adopted:
            def __init__(self, pid): self.pid, self.returncode = int(pid), None
            def poll(self):
                if self.returncode is None and not Path(f"/proc/{self.pid}").exists():
                    self.returncode = 0
                return self.returncode
        seed = int(a.seeds.split(",")[0])
        log = logname(algo, seed, scen, obj, None)
        running.append((Adopted(pid), open(os.devnull), algo, seed, scen, obj, None, log, exp_id))
        print(f"adopted pid {pid}: {algo} {scen} {obj} seed {seed} exp_id {exp_id}", flush=True)
    t0 = time.time()
    ckpt_eval = [PY, str(ROOT / "src" / "scripts" / "latency_ckpt_eval.py"), "--batch", a.batch]
    val_watch = None
    if not a.no_eval:   # panel reads ckpt_eval.json (val) / ckpt_eval_test.json (test) next to every run
        val_watch = subprocess.Popen([*ckpt_eval, "--split", "val", "--n", str(a.val_n), "--workers", str(a.eval_workers),
                                      "--watch", "600"], cwd=ROOT, env=env,
                                     stdout=open(ROOT / "logs" / a.batch / "eval_val.log", "a"), stderr=subprocess.STDOUT)
        print(f"eval stage: val watcher pid {val_watch.pid} (logs/{a.batch}/eval_val.log)", flush=True)
    while jobs or running:
        while jobs and len(running) < a.parallel:
            algo, seed, scen, obj, v = job = jobs.pop(0)
            exp_id = plan[job]
            log = logname(algo, seed, scen, obj, v)
            mech, learner = split(algo)
            cmd = [PY, "-m", "paper_rl.train", "--scen", scen, *algo_args(algo, a.branch and not a.no_branch), *[x.format(scen=scen) for x in BASE],
                   "--objective", obj,
                   "--steps", str(a.steps), "--seed", str(seed), "--device", a.device, *variants[v]]
            if a.checkpoints:
                cmd += ["--checkpoints", a.checkpoints]
            if job in resume:
                cmd += ["--resume", resume[job]]
            run_env = dict(env, EXP_ID=exp_id, TRAIN_SEED=str(seed), RUN_KEY=f"{learner}_{NAME[mech]}_{obj}", RUN_GROUP=f"{algo}_{obj}{f'_{v}' if v else ''}",
                           RUN_PARAMS=json.dumps({"objective": obj, **({"variant": v} if v else {})}))
            fh = open(log, "w", encoding="utf-8")
            running.append((subprocess.Popen(cmd, cwd=ROOT, env=run_env, stdout=fh, stderr=subprocess.STDOUT), fh,
                            algo, seed, scen, obj, v, log, exp_id))
            man.set_run(algo, seed, scen, obj, exp_id, "running", log, v, variants[v] if v else None)
            print(f"[{time.time() - t0:7.0f} s] start {algo} {scen} {obj} {v or ''} seed {seed} exp_id {exp_id}", flush=True)
        time.sleep(5)
        for r in list(running):
            p, fh, algo, seed, scen, obj, v, log, exp_id = r
            if p.poll() is None:
                continue
            fh.close()
            running.remove(r)
            model = final_model(log) if p.returncode == 0 else None
            if model:
                record_model(space, algo if not v else f"{algo}_{v}", seed, scen, obj, model)
            else:
                failed.append(r)
            man.set_run(algo, seed, scen, obj, exp_id, "done" if model else "failed", log, v, variants[v] if v else None)
            print(f"[{time.time() - t0:7.0f} s] end   {algo} {scen} {obj} {v or ''} seed {seed}: exit {p.returncode}"
                  f"{'' if model else ' (no model)'}", flush=True)
    for path in sorted({runs_file(space, al, int(s)) for al in a.algos.split(",") for s in a.seeds.split(",")}):
        if path.exists():
            print(f"{path.name}:", json.dumps(json.loads(path.read_text(encoding="utf-8"))))
    print(f"done in {time.time() - t0:.0f} s, {len(failed)} failed", flush=True)
    eval_rc = 0
    if not a.no_eval:
        print(f"[{time.time() - t0:7.0f} s] eval stage: test, {a.test_n} instances per checkpoint "
              f"(logs/{a.batch}/eval_test.log)", flush=True)
        # the val watcher sleeps between scans: stop it and evaluate the last models on val now, next to test
        val_watch.terminate()
        val_watch.wait()
        val_last = subprocess.Popen([*ckpt_eval, "--split", "val", "--n", str(a.val_n), "--workers", str(a.eval_workers)],
                                    cwd=ROOT, env=env, stdout=open(ROOT / "logs" / a.batch / "eval_val.log", "a"),
                                    stderr=subprocess.STDOUT)
        with open(ROOT / "logs" / a.batch / "eval_test.log", "a") as fh:
            eval_rc = subprocess.run([*ckpt_eval, "--split", "test", "--n", str(a.test_n),
                                      "--workers", str(4 * a.eval_workers)], cwd=ROOT, env=env,
                                     stdout=fh, stderr=subprocess.STDOUT).returncode
        val_rc = val_last.wait()
        eval_rc = eval_rc or val_rc
        print(f"[{time.time() - t0:7.0f} s] eval stage done: test exit {eval_rc}, val exit {val_rc}", flush=True)
    sys.exit(1 if failed or eval_rc else 0)


if __name__ == "__main__":
    main()
