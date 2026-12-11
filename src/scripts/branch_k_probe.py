"""Single Mask PPO run with a different --branch-k (K=8) on EQ Latency-only, 25M env steps, against the K=4 run 77d84dda
of latency_full_25m: does a lower-variance leave-one-out baseline lower the lat gap? Panel: logs/branch_k8_eq_lat."""
import json, os, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT/"src"), str(ROOT/"src/scripts")]
from latency_rl_runs import BASE, PY, VERSION, algo_args, mps_start
from shared.batch_manifest import TrainingBatch
from shared.paths import new_exp_id
B, scen, obj = "branch_k8_eq_lat", "eq", "lat"
tb = TrainingBatch(B)
tb.start("main", __file__, version=f"{VERSION}-{B}", results_space=B,
         title={"zh": "Branch K=8 对照：EQ Latency-only 25M env 步（K=4 基线 77d84dda）", "en": "Branch K=8 vs K=4: EQ lat, 25M env steps"},
         label="K=8 EQ lat", RL_algorithm=["PPO"], strategies=["Masking"], seeds=[1], scenarios=[scen],
         groups={f"{scen}_{obj}": {"algo": "mask_ppo", "objective": obj}}, params={"steps": 25_000_000, "branch_k": 8, "baseline": "77d84dda"})
eid = new_exp_id()
run = {"key": "ppo_maskable_lat_k8", "role": "main", "group": f"{scen}_{obj}", "depends_on": [], "RL_algorithm": "PPO",
       "strategy": "Masking", "seed": 1, "scenario": scen, "dir": "mask_ppo", "exp_id": eid, "status": "queued",
       "params": {"objective": obj, "branch_k": 8}}
tb.put_run(run)
aa = algo_args("mask_ppo", branch=True); aa[aa.index("--branch-k") + 1] = "8"
cmd = [PY, "-m", "paper_rl.train", "--scen", scen, *aa, *[x.format(scen=scen) for x in BASE], "--objective", obj,
       "--steps", "25000000", "--seed", "1", "--device", "cuda", "--checkpoints", "5000000,10000000,15000000,20000000"]
env = dict(os.environ, RESULTS_SPACE=B, NOTIFY_EMAIL_TO="", PYTHONUNBUFFERED="1", PAPER_VERSION=VERSION, RUN_BATCH=B,
           RUN_ROLE="main", EXP_ID=eid, TRAIN_SEED="1", RUN_KEY=run["key"], RUN_GROUP=run["group"],
           RUN_PARAMS=json.dumps(run["params"]), **mps_start())
log = ROOT/"results"/B/"logs"/f"{scen}_{obj}_k8.log"; log.parent.mkdir(parents=True, exist_ok=True)
print(" ".join(cmd), flush=True)
with open(log, "w") as fh:
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT); tb.update_run(eid, "running", log); rc = p.wait()
ok = rc == 0 and "saved -> " in log.read_text(errors="replace"); tb.update_run(eid, "done" if ok else "failed"); print("exit", rc, flush=True)
