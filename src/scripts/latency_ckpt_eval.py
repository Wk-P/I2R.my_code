#!/usr/bin/env python3
"""Evaluate every checkpoint (and the final model) of a latency batch on the validation set, against the exact
solution of the same objective, and write the result next to the run as ckpt_eval.json.

    .venv/bin/python src/scripts/latency_ckpt_eval.py --batch latency_full_15m [--workers 4] [--n 200] [--watch 600]

Runs whose manifest status is "done" are evaluated; a (run, step) already in ckpt_eval.json for the same model file
(size + mtime) is skipped, so the script can be rerun or left watching (--watch SECONDS) while the batch trains.

Per step, over the instances the policy placed completely (no violation, no EXIT):
  ar_gap   = (exact AR - AR) / exact AR          relative, against the exact solution of the run's objective
  lat_gap  = (D - exact D) / exact D             relative (D = request-weighted distance, km; propagation latency = D / v)
  j_gap    = exact J - J                         absolute (J = AR_norm - L_norm, Combined's objective)
and, against fixed references (the same for every objective, so ar / lat / joint runs share one axis):
  ar_gap_best  = (AR-only exact AR - AR) / AR-only exact AR
  lat_gap_best = (D - Latency-only exact D) / Latency-only exact D
and completion / violation / EXIT rates over all instances. All gaps are reported for every objective, so a
Combined run shows its AR and its latency side by side.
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
    t0 = time.time()
    insts = json.loads((ROOT / "data" / E.SETS["val"][0] / f"{scen}.json").read_text())[:n]
    ex = E.exact_rows(scen, n, "val")
    n = min(n, len(insts), len({i for i, _ in ex}))
    sc = json.loads(LAT.SCALES_FILE.read_text())[scen]
    mech, _ = split_algo(algo)
    kw = {}
    if mech == "lagrange":
        lam = job.get("lam")
        kw = {"lam": float(lam), "lam_max": float("inf") if job.get("lam_max") in (None, "none") else float(job["lam_max"])}
    path = Path(job["model"])
    model = E.load_model(str(path.relative_to(ROOT)), "cpu", algo)
    env = PlacementEnv(insts[:n], mech, "ar_pen", obs_mode="raw", full_episode=True, exit_action=mech == "mask",
                       objective=obj, lat_scen=scen, lat_set=E.SETS["val"][1], lat_scale=sc, **kw)
    E.rollout(model, env, 0)
    ok, viol, exits, cap, priv = [], 0, 0, 0, 0
    for i in range(n):
        info, _, _ = E.rollout(model, env, i)
        e = ex[(i, LAT.SCHEME[obj])]
        c, p = info["capacity_violations"] > 0, info["conflict_violations"] > 0
        viol += c or p
        cap += c
        priv += p
        exits += bool(info["exited"])
        if info["valid_placed"] == env.M and not info["exited"]:
            ok.append((info["ar"], info["d_km"], e["AR"], e["D_km"], ex[(i, "AR-only")]["AR"], ex[(i, "Latency-only")]["D_km"]))
    a = np.array(ok) if ok else np.zeros((0, 6))
    mean = lambda x: round(float(x.mean()), 6) if len(x) else None
    J = lambda ar, d: np.array([LAT.score(x, y, sc) for x, y in zip(ar, d)])
    rec = {"step": job["step"], "file": path.name, "sig": job["sig"], "n": n, "n_completed": len(ok),
           "completion": round(len(ok) / n, 6), "viol": round(viol / n, 6), "cap_viol": round(cap / n, 6),
           "priv_viol": round(priv / n, 6), "exit": round(exits / n, 6),
           "ar": mean(a[:, 0]), "exact_ar": mean(a[:, 2]), "d_km": mean(a[:, 1]), "exact_d_km": mean(a[:, 3]),
           "ar_gap": mean((a[:, 2] - a[:, 0]) / a[:, 2]) if len(a) else None,
           "lat_gap": mean((a[:, 1] - a[:, 3]) / a[:, 3]) if len(a) else None,
           "ar_gap_best": mean((a[:, 4] - a[:, 0]) / a[:, 4]) if len(a) else None,
           "lat_gap_best": mean((a[:, 1] - a[:, 5]) / a[:, 5]) if len(a) else None,
           "j": mean(J(a[:, 0], a[:, 1])), "exact_j": mean(J(a[:, 2], a[:, 3])),
           "j_gap": mean(J(a[:, 2], a[:, 3]) - J(a[:, 0], a[:, 1])) if len(a) else None,
           "lam": job.get("lam"), "eval_seconds": round(time.time() - t0, 1)}
    return {"rdir": job["rdir"], "rec": rec}


def jobs_for(batch: str, n: int) -> list[dict]:
    man = json.loads((ROOT / "logs" / batch / "manifest.json").read_text())
    space, out = man["results_space"], []
    for r in man["runs"]:
        if r.get("status") != "done":
            continue
        rdir = ROOT / "results" / space / r["scenario"] / r["dir"] / r["exp_id"]
        res = json.loads((rdir / "results.json").read_text()) if (rdir / "results.json").exists() else None
        if res is None:
            continue
        done = {x["step"]: x.get("sig") for x in (json.loads((rdir / "ckpt_eval.json").read_text())["steps"]
                                                     if (rdir / "ckpt_eval.json").exists() else [])}
        lam_ck = json.loads((rdir / "ckpt_lambda.json").read_text()) if (rdir / "ckpt_lambda.json").exists() else {}
        tr = res.get("training") or {}
        for step, f in model_files(rdir, r["exp_id"], tr.get("total_steps") or man["params"]["steps"]):
            sig = file_sig(f)
            if done.get(step) == sig:
                continue
            final = f.name.startswith("model_")
            out.append({"rdir": str(rdir), "scenario": r["scenario"], "objective": res["objective"], "algo": res["algo"],
                        "step": step, "model": str(f), "sig": sig, "n": n, "final": final,
                        "lam": tr.get("final_lambda") if final else lam_ck.get(str(step)),
                        "lam_max": tr.get("lambda_max", lam_ck.get("lambda_max"))})
    return out


def store(rdir: str, rec: dict, meta: dict) -> None:
    p = Path(rdir) / "ckpt_eval.json"
    d = json.loads(p.read_text()) if p.exists() else {"schema": 1, "set": "val", **meta, "steps": []}
    d["steps"] = sorted([x for x in d["steps"] if x["step"] != rec["step"]] + [rec], key=lambda x: x["step"])
    d["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1))
    tmp.replace(p)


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
    ap.add_argument("--n", type=int, default=200, help="validation instances (valset_v6.1.0 has exact solutions for 200)")
    ap.add_argument("--watch", type=int, default=0, help="rescan every SECONDS until the batch has no queued/running run")
    a = ap.parse_args()
    while True:
        run_once(a.batch, a.workers, a.n)
        if not a.watch:
            break
        man = json.loads((ROOT / "logs" / a.batch / "manifest.json").read_text())
        if not any(r.get("status") in ("queued", "running") for r in man["runs"]) and not jobs_for(a.batch, a.n):
            print("batch finished, every checkpoint evaluated", flush=True)
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
