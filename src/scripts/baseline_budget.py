#!/usr/bin/env python3
"""Adapted TSP (SPEA2 + TOPSIS, objectives AR and D) under a reduced search budget: quality against budget.

    .venv/bin/python src/scripts/baseline_budget.py quality [--pops 20,50,100] [--gens 0,1,2,5,10,20,50,100,200]
                                                            [--n 1000] [--workers 40] [--out results/baselines/budget]
    .venv/bin/python src/scripts/baseline_budget.py timing  [--n 50] --rl <runs.json>   # one CPU thread, same machine

quality: one SPEA2 run per (instance, population) to max(gens), the TOPSIS pick of the archive recorded at every
generation in --gens (generation 0 = random initial population + environmental selection), on test ids 0..n-1;
per (pop, gen, scenario): completion over all instances, J gap to the Combined ILP over completed instances, and the
paired J difference to Mask PPO Combined (--rl-csv, latency_rl_eval per_instance.csv) over common completed instances.
timing: wall time per instance with torch / numpy on one thread: TSP for every (pop, gen) and the Mask PPO policies.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))


def one_threaded():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"


def q_chunk(job):
    one_threaded()
    from paper_rl import latency as LAT
    from paper_rl.baselines import tsp
    from latency_ar_study import evaluate
    scen, pops, gens, ids = job
    insts = json.loads((ROOT / "data" / "testset_v6.0.4" / f"{scen}.json").read_text())
    ends = LAT.endpoints(scen, "test")
    out = []
    for i in ids:
        inst = insts[i]
        c, e, conf = inst["ECUs"], inst["SVCs"], [list(s) for s in inst["conflict_sets"]]
        W, _ = LAT.instance_latency(inst, scen, "test", i)
        for pop in pops:
            snaps = tsp(c, e, conf, W, "ar_d", seed=i, snapshots=gens, pop=pop, archive=pop)
            for g in gens:
                ev = evaluate(snaps[g], c, e, conf, W)
                ok = ev["feasible"]
                out.append({"scenario": scen.upper(), "instance": i, "pop": pop, "gen": g, "completed": ok,
                            "AR": ev["AR"] if ok else "", "D_km": ev["D_km"] if ok else "",
                            "J": LAT.j_value(ev["AR"], ev["D_km"], ends[i]) if ok else ""})
    return out


def quality(a):
    pops, gens = [int(x) for x in a.pops.split(",")], [int(x) for x in a.gens.split(",")]
    jobs = [(s, pops, gens, list(range(k, min(k + 10, a.n)))) for s in ("lt", "eq", "gt") for k in range(0, a.n, 10)]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for k, rr in enumerate(pool.map(q_chunk, jobs), 1):
            rows += rr
            if k % 30 == 0 or k == len(jobs):
                print(f"[{time.time() - t0:6.0f} s] {k}/{len(jobs)}", flush=True)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "quality_per_instance.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("written", out / "quality_per_instance.csv")


def timing(a):
    one_threaded()
    import torch
    torch.set_num_threads(1)
    from paper_rl import latency as LAT
    from paper_rl.baselines import tsp
    import latency_rl_eval as E
    pops, gens = [int(x) for x in a.pops.split(",")], [int(x) for x in a.gens.split(",")]
    res = []
    for scen in ("lt", "eq", "gt"):
        insts = json.loads((ROOT / "data" / "testset_v6.0.4" / f"{scen}.json").read_text())[: a.n]
        prep = []
        for i, inst in enumerate(insts):
            W, _ = LAT.instance_latency(inst, scen, "test", i)
            prep.append((inst["ECUs"], inst["SVCs"], [list(s) for s in inst["conflict_sets"]], W))
        for pop in pops:
            for g in gens:
                ts = []
                for i, (c, e, conf, W) in enumerate(prep):
                    t = time.perf_counter()
                    tsp(c, e, conf, W, "ar_d", seed=i, pop=pop, archive=pop, generations=g)
                    ts.append(1000 * (time.perf_counter() - t))
                res.append({"method": "tsp", "scenario": scen.upper(), "pop": pop, "gen": g,
                            "ms_mean": float(np.mean(ts)), "ms_median": float(np.median(ts))})
                print(res[-1], flush=True)
        if a.rl:
            path = json.loads(Path(a.rl).read_text())[scen]["joint"]
            model = E.load_model(path, "cpu", "mask_ppo")
            env = E.policy_env(insts, "mask_ppo", path, objective="joint", lat_scen=scen, lat_set="test")
            E.rollout(model, env, 0)
            ts = [E.rollout(model, env, i)[2] for i in range(len(insts))]
            res.append({"method": "mask_ppo_joint", "scenario": scen.upper(), "pop": "", "gen": "",
                        "ms_mean": float(np.mean(ts)), "ms_median": float(np.median(ts))})
            print(res[-1], flush=True)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "timing.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["quality", "timing"])
    ap.add_argument("--pops", default="20,50,100")
    ap.add_argument("--gens", default="0,1,2,5,10,20,50,100,200")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--rl", default=None)
    ap.add_argument("--out", default="results/baselines/budget")
    a = ap.parse_args()
    quality(a) if a.mode == "quality" else timing(a)


if __name__ == "__main__":
    main()
