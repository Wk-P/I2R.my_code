#!/usr/bin/env python3
"""Evaluate every checkpoint (and the final model) of a latency batch on the validation set, against the exact
solution of the same objective, and write the result next to the run as ckpt_eval.json.

    .venv/bin/python src/scripts/latency_ckpt_eval.py --batch latency_full_15m [--workers 4] [--n 200] [--watch 600]

Runs whose manifest status is "done" are evaluated; a (run, step) already in ckpt_eval.json for the same model file
(size + mtime) is skipped, so the script can be rerun or left watching (--watch SECONDS) while the batch trains.

J spec 2 (2026-12-09, paper_rl.latency.j_value): J normalised per instance by its own AR-only / Latency-only exact
solutions, J = 0.5 AR_norm + 0.5 (1 - L_norm); latency = propagation only (L = D / v, ratios identical in D).
Per step:
  completion = completed instances / n                (all instances; no violation, no EXIT)
  gap        = mean over COMPLETED instances of the per-instance primary gap, against the exact solution of the run's
               objective: ar (AR* - AR) / AR*, lat (L - L*) / L*, joint (J* - J) / J* (relative, J* = Combined; 2026-12-10)
               + gap_median, gap_p90
  pass_rate  = instances completed with gap <= 5% / n (ALL instances: a failure never passes)
  ar_gap / lat_gap (joint: vs the instance's AR-only / Latency-only solution), ar_gap_best / lat_gap_best (vs the
  endpoints, every objective), j / exact_j / j_gap (points) / j_gap_rel (= gap for joint), n_degenerate.
  gap_kind: "rel" -- every primary gap relative (records without it: joint gap / pass_rate in J points).
A file written under an older J spec is renamed <name>.jspec<k>.json and every step is evaluated again.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))


SPLIT = os.environ.get("CKPT_SPLIT", "val")   # val | test (set by --split)
OUT = "ckpt_eval.json" if SPLIT == "val" else f"ckpt_eval_{SPLIT}.json"


def _j_spec() -> int:
    """1 = scenario scales; 2 = per-instance endpoints (2026-12-09); 3 = raw J = w AR + (1 - w)(1 - D / d_ref_km)
    (v8.1, 2026-12-11), from the problem config (PROBLEM_CONFIG, as paper_rl.latency reads it)."""
    import yaml
    from pathlib import Path as _P
    cfg = _P(os.environ.get("PROBLEM_CONFIG") or _P(__file__).resolve().parents[2] / "configs" / "v8" / "problem.yaml")
    return 3 if ((yaml.safe_load(cfg.read_text()) or {}).get("joint") or {}).get("spec") == "raw" else 2


LAT_J_SPEC = _j_spec()
TARGET = 0.05           # pass: primary gap <= 5%, relative for every objective (joint (J* - J) / J*, 2026-12-10)


def model_files(rdir: Path, exp_id: str, total_steps: int) -> list[tuple[int, Path]]:
    out = []
    for f in rdir.glob(f"ckpt_*_{exp_id}.zip"):
        s = f.name.split("_")[1]
        if s.isdigit():
            out.append((int(s), f))
    final = next(iter(sorted(rdir.glob(f"model_{exp_id}_*"))), None)
    if final is not None:
        out.append((int(total_steps), final))
    return sorted(out)


def file_sig(p: Path) -> str:
    st = p.stat()
    return f"{st.st_size}:{int(st.st_mtime)}"


def eval_one(job: dict) -> dict:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import torch
    torch.set_num_threads(1)
    import latency_rl_eval as E
    from paper_rl import latency as LAT
    from paper_rl.env import PlacementEnv
    from paper_rl.train import split_algo

    scen, obj, algo, n = job["scenario"], job["objective"], job["algo"], job["n"]
    if job.get("problem") != LAT.PROBLEM_VERSION:           # never score a run against another problem definition
        raise RuntimeError(f"run trained for problem {job.get('problem')}, evaluator has {LAT.PROBLEM_VERSION}")
    LAT.set_weight(job.get("j_w_ar") or 0.5)                # J and J* of the run's own weight
    t0 = time.time()
    insts = json.loads((ROOT / "data" / E.SETS[SPLIT][0] / f"{scen}.json").read_text())[:n]
    ex = E.exact_rows(scen, n, SPLIT)
    n = min(n, len(insts), len({i for i, _ in ex}))
    ends = LAT.endpoints(scen, E.SETS[SPLIT][1])
    mech, _ = split_algo(algo)
    kw = {}
    if mech == "lagrange":
        lam = job.get("lam")
        kw = {"lam": float(lam), "lam_max": float("inf") if job.get("lam_max") in (None, "none") else float(job["lam_max"])}
    path = Path(job["model"])
    model = E.load_model(str(path.relative_to(ROOT)), "cpu", algo)
    env = PlacementEnv(insts[:n], mech, "ar_pen", obs_mode="raw", full_episode=True, exit_action=mech == "mask",
                       objective=obj, lat_scen=scen, lat_set=E.SETS[SPLIT][1], **kw)
    E.rollout(model, env, 0)
    ok, viol, exits, cap, priv, fails = [], 0, 0, 0, 0, []
    for i in range(n):
        info, _, _ = E.rollout(model, env, i)
        c, p = info["capacity_violations"] > 0, info["conflict_violations"] > 0
        viol += c or p
        cap += c
        priv += p
        exits += bool(info["exited"])
        if info["valid_placed"] == env.M and not info["exited"]:
            ar, d, ep = info["ar"], info["d_km"], ends[i]
            jx = ex[(i, "Combined")]["J"] if obj == "joint" else float("nan")
            ok.append((ar, d, ep[0], ep[1], ep[2], ep[3], LAT.j_value(ar, d, ep), jx,
                       ex[(i, LAT.SCHEME[obj])]["AR"], ex[(i, LAT.SCHEME[obj])]["D_km"], LAT.degenerate(ep)))
        else:
            fails.append(1.0 - info["valid_placed"] / env.M)
    a = np.array(ok, dtype=float) if ok else np.zeros((0, 11))
    mean = lambda x: round(float(np.mean(x)), 6) if len(x) else None
    q = lambda x, p: round(float(np.percentile(x, p)), 6) if len(x) else None
    ar, d, ar_ar, d_ar, ar_lat, d_lat, j, jx, xar, xd, dg = a.T if len(a) else [np.zeros(0)] * 11
    # primary gap per instance (completed instances), each against the exact solution of the run's objective:
    #   ar: (AR* - AR) / AR*   lat: (L - L*) / L*   joint: (J* - J) / J* (relative; J* = Combined, per-instance J)
    g = (xar - ar) / xar if obj == "ar" else (d - xd) / xd if obj == "lat" else (jx - j) / jx
    # gap_all: over ALL instances, ordered as the reward orders them (tuning score, tune_latency.py): a completed
    # instance counts min(gap, 1) (joint: J clipped at 0, as the reward max(J, 0) + eps), a failure 1 + (1 - placed / M),
    # so every failure ranks below every completion and a failure that placed more ranks above one that placed less
    g_all = (float(np.minimum(g, 1.0).sum()) + sum(1.0 + f for f in fails)) / n if n else None
    rec = {"step": job["step"], "file": path.name, "sig": job["sig"], "j_spec": LAT_J_SPEC, "n": n,
           "n_completed": len(a), "completion": round(len(a) / n, 6), "viol": round(viol / n, 6),
           "cap_viol": round(cap / n, 6), "priv_viol": round(priv / n, 6), "exit": round(exits / n, 6),
           # primary: conditional gap on completed instances, and the pass rate over ALL instances
           "gap": mean(g), "gap_median": q(g, 50), "gap_p90": q(g, 90),
           "pass_rate": round(float((g <= TARGET).sum()) / n, 6), "target": TARGET, "gap_kind": "rel",
           "gap_all": None if g_all is None else round(g_all, 6),
           "ar": mean(ar), "d_km": mean(d), "exact_ar": mean(xar), "exact_d_km": mean(xd),
           "ar_gap": mean((xar - ar) / xar) if obj != "joint" else mean((ar_ar - ar) / ar_ar),
           "lat_gap": mean((d - xd) / xd) if obj != "joint" else mean((d - d_lat) / d_lat),
           "ar_gap_best": mean((ar_ar - ar) / ar_ar), "lat_gap_best": mean((d - d_lat) / d_lat),
           "j": mean(j), "exact_j": mean(jx) if obj == "joint" else None,
           "j_gap": mean(jx - j) if obj == "joint" else None,
           "j_gap_rel": mean((jx - j) / jx) if obj == "joint" else None,       # per instance; = gap for joint
           "n_degenerate": int(dg.sum()),
           "lam": job.get("lam"), "eval_seconds": round(time.time() - t0, 1)}
    return {"rdir": job["rdir"], "rec": rec}


STATS: dict = {}       # progress of the last jobs_for call, for logs/<batch>/eval/<split>.json


def jobs_for(batch: str, n: int) -> list[dict]:
    man = json.loads((ROOT / "logs" / batch / "manifest.json").read_text())
    space, out = man["results_space"], []
    STATS.update(runs_total=len(man["runs"]), runs_trained=0, runs_done=0, ckpts_total=0, ckpts_done=0)
    for r in man["runs"]:
        if r.get("status") != "done":
            continue
        rdir = ROOT / "results" / space / r["scenario"] / r["dir"] / r["exp_id"]
        res = json.loads((rdir / "results.json").read_text()) if (rdir / "results.json").exists() else None
        if res is None:
            continue
        done = {x["step"]: x.get("sig") for x in (json.loads((rdir / OUT).read_text())["steps"]
                                                     if (rdir / OUT).exists() else []) if x.get("j_spec") == LAT_J_SPEC}
        lam_ck = json.loads((rdir / "ckpt_lambda.json").read_text()) if (rdir / "ckpt_lambda.json").exists() else {}
        tr = res.get("training") or {}
        STATS["runs_trained"] += 1
        files = model_files(rdir, r["exp_id"], tr.get("total_steps") or man["params"]["steps"])
        STATS["ckpts_total"] += len(files)
        STATS["runs_done"] += any(f.name.startswith("model_") and done.get(s) == file_sig(f) for s, f in files)   # final model evaluated
        for step, f in files:
            sig = file_sig(f)
            if done.get(step) == sig:
                STATS["ckpts_done"] += 1
                continue
            final = f.name.startswith("model_")
            out.append({"rdir": str(rdir), "scenario": r["scenario"], "objective": res["objective"], "algo": res["algo"],
                        "step": step, "model": str(f), "sig": sig, "n": n, "final": final,
                        "lam": tr.get("final_lambda") if final else lam_ck.get(str(step)),
                        "lam_max": tr.get("lambda_max", lam_ck.get("lambda_max")),
                        "problem": res.get("problem"), "j_w_ar": res.get("j_w_ar")})
    return out


def store(rdir: str, rec: dict, meta: dict) -> None:
    p = Path(rdir) / OUT
    if p.exists() and json.loads(p.read_text()).get("j_spec") != LAT_J_SPEC:     # older J spec: keep it aside, start over
        p.rename(p.with_name(p.stem + f".jspec{json.loads(p.read_text()).get('j_spec', 1)}.json"))
    d = json.loads(p.read_text()) if p.exists() else {"schema": 1, "set": SPLIT, "j_spec": LAT_J_SPEC, **meta, "steps": []}
    d["steps"] = sorted([x for x in d["steps"] if x["step"] != rec["step"]] + [rec], key=lambda x: x["step"])
    d["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1))
    tmp.replace(p)


def report(batch: str, n: int, **fields) -> None:
    """This evaluation's stage file logs/<batch>/eval/<split>.json (docs/data_spec.md §2.1): what the panel shows as
    the batch's evaluation stage."""
    from shared.batch_manifest import eval_stage
    log = ROOT / "logs" / batch / f"eval_{SPLIT}.log"
    eval_stage(batch, SPLIT, set=SPLIT, n=n, script="src/scripts/latency_ckpt_eval.py", pid=os.getpid(),
               log=log.name if log.exists() else None, **STATS, **fields)


def run_once(batch: str, workers: int, n: int) -> int:
    jobs = jobs_for(batch, n)
    print(f"[{time.strftime('%H:%M:%S')}] {batch}: {len(jobs)} checkpoint(s) to evaluate", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        futs = {pool.submit(eval_one, j): j for j in jobs}
        for k, fu in enumerate(as_completed(futs), 1):
            j = futs[fu]
            try:
                o = fu.result()
            except Exception as ex:                                   # one broken checkpoint must not stop the rest
                print(f"  FAIL {j['model']}: {ex!r}", flush=True)
                continue
            store(o["rdir"], o["rec"], {"objective": j["objective"], "algo": j["algo"], "scenario": j["scenario"]})
            STATS["ckpts_done"] = STATS.get("ckpts_done", 0) + 1
            if j["final"]:
                STATS["runs_done"] = STATS.get("runs_done", 0) + 1
            report(batch, n)
            r = o["rec"]
            f = lambda x: "  -  " if x is None else f"{x:.3f}"
            print(f"  [{k}/{len(jobs)}] {j['scenario']} {j['algo']:14s} {j['objective']:5s} {r['step']:>9,} | "
                  f"compl {r['completion']:.3f} viol {r['viol']:.3f} | AR gap {f(r['ar_gap'])} lat gap {f(r['lat_gap'])} "
                  f"J gap {f(r['j_gap'])} | {r['eval_seconds']}s", flush=True)
    return len(jobs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--split", choices=["val", "test"], default="val", help="test writes ckpt_eval_test.json")
    ap.add_argument("--n", type=int, default=200, help="validation instances (valset_v6.1.0 has exact solutions for 200)")
    ap.add_argument("--watch", type=int, default=0, help="rescan every SECONDS until the batch has no queued/running run")
    a = ap.parse_args()
    global SPLIT, OUT
    SPLIT, OUT = a.split, ("ckpt_eval.json" if a.split == "val" else f"ckpt_eval_{a.split}.json")
    os.environ["CKPT_SPLIT"] = SPLIT                          # spawned workers re-import the module
    sys.path.insert(0, str(ROOT / "src"))
    jobs_for(a.batch, a.n)
    report(a.batch, a.n, status="running", started_at=time.strftime("%Y-%m-%d %H:%M:%S"), finished_at=None, error=None,
           watch=a.watch or None)
    try:
        while True:
            run_once(a.batch, a.workers, a.n)
            if not a.watch:
                break
            man = json.loads((ROOT / "logs" / a.batch / "manifest.json").read_text())
            if not any(r.get("status") in ("queued", "running") for r in man["runs"]) and not jobs_for(a.batch, a.n):
                print("batch finished, every checkpoint evaluated", flush=True)
                break
            report(a.batch, a.n)
            time.sleep(a.watch)
    except BaseException as e:
        report(a.batch, a.n, status="failed", error=f"{e.__class__.__name__}: {e}"[:500],
               finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        raise
    jobs_for(a.batch, a.n)                                    # final counts
    report(a.batch, a.n, status="finished", finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
