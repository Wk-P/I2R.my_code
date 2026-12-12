#!/usr/bin/env python3
"""Re-score the historical v6 main table (12 variants x LT / EQ / GT x seeds 1-3 = 108 final models) with the v8.1 gap
definition. No training. Steps of an ops batch (settings: the config's `reeval` section):

    fetch   copy the runs' final model + results.json and the old evaluation summaries from the remote checkout
    eval    --scen S --mech M: deterministic CPU evaluation on the fixed test set, per-instance AR kept in
            <dest>/per_instance/<exp_id>.json (finished runs are skipped, so the batch can be restarted)
    report  both gap definitions side by side, and the check that the old one reproduces the old numbers

gap_old = 1 - mean(AR) / mean(AR*) over ALL instances (paper, v6); gap_new = mean((AR* - AR) / AR*) over COMPLETED
instances (v8.1, latency_ckpt_eval.py), completion rate reported next to it.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))
SCENS = ("lt", "eq", "gt")
STRATEGY = {"mask": "maskable", "repair": "repair", "lagrange": "lagrangian", "none": "unconstraint"}   # names of table_2d.json


def run_dir(cfg: dict, r: dict) -> Path:
    return ROOT / cfg["dest"] / r["rel"]


def select(cfg: dict, base: Path) -> list[dict]:
    """The main table's runs, same selection as merge_2d_table.py, from the old summaries under `base`."""
    rd = lambda b: json.loads((base / "paper_contents" / b / "test_eval.json").read_text())
    rows = []
    for s in cfg["sources"]:
        keep = None
        if s.get("n_epochs"):
            man = json.loads((base / "logs" / s["train_batch"] / "manifest.json").read_text())
            keep = {r["exp_id"] for r in man["runs"] if r["params"].get("n_epochs") == s["n_epochs"]}
        for r in rd(s["eval"]):
            if f"{r['mech']}_{r['learner']}" in s["variants"] and (keep is None or r["exp_id"] in keep):
                rows.append(dict(r, rel=r["dir"].split(cfg["remote_root"].rstrip("/") + "/")[-1]))
    n = len(rows)
    if n != cfg["expect_runs"] or len({r["exp_id"] for r in rows}) != n:
        raise SystemExit(f"{n} runs selected, expected {cfg['expect_runs']} distinct ones")
    return rows


def fetch(cfg: dict) -> None:
    dest = ROOT / cfg["dest"]
    dest.mkdir(parents=True, exist_ok=True)
    src = f"{cfg['host']}:{cfg['remote_root'].rstrip('/')}/"

    def rsync(paths: list[str], *flt: str) -> None:
        subprocess.run(["rsync", "-rtL", "--relative", "--files-from=-", *flt, src, str(dest) + "/"],
                       input="\n".join(paths), text=True, check=True)
    rsync([f"paper_contents/{s['eval']}/test_eval.json" for s in cfg["sources"]]
          + [f"logs/{s['train_batch']}/manifest.json" for s in cfg["sources"] if s.get("n_epochs")])
    rows = select(cfg, dest)
    rsync([r["rel"] + "/" for r in rows], "--include=*/", "--include=model_*", "--include=results.json", "--exclude=*")
    miss = [r["rel"] for r in rows if not list(run_dir(cfg, r).glob("model_*")) or not (run_dir(cfg, r) / "results.json").exists()]
    if miss:
        raise SystemExit(f"missing after the copy: {miss}")
    print(f"{len(rows)} runs copied to {cfg['dest']}", flush=True)


def evaluate(cfg: dict, scen: str, mech: str, workers: int) -> None:
    import eval_testset_v6_0_4 as E
    out = ROOT / cfg["dest"] / "per_instance"
    out.mkdir(exist_ok=True)
    rows = [r for r in select(cfg, ROOT / cfg["dest"]) if (r["scen"], r["mech"]) == (scen, mech)]
    todo = [r for r in rows if not (out / f"{r['exp_id']}.json").exists()]
    n = len(json.loads((ROOT / "data/testset_v6.0.4" / f"{scen}.json").read_text()))
    jobs = [(dict(dir=str(run_dir(cfg, r)), res=json.loads((run_dir(cfg, r) / "results.json").read_text())), lo)
            for r in todo for lo in range(0, n, E.CHUNK)]
    print(f"{scen} {mech}: {len(todo)} of {len(rows)} runs to evaluate, {n} instances each", flush=True)
    parts: dict = {}
    t0 = time.time()
    with Pool(workers) as pool:
        for eid, lo, ev in pool.imap_unordered(E.eval_chunk, jobs):
            p = parts.setdefault(eid, {})
            p[lo] = ev
            if len(p) * E.CHUNK >= n:
                ev = [e for k in sorted(p) for e in p[k]]
                assert len(ev) == n
                doc = {k: [float(e[k]) for e in ev] for k in ("ar", "ar_star")}
                doc.update({k: [int(e[k] > 0) for e in ev] for k in ("success", "cap_v", "conf_v", "exited")})
                tmp = out / f"{eid}.tmp"
                tmp.write_text(json.dumps(doc))
                tmp.replace(out / f"{eid}.json")
                print(f"  {eid} done ({(time.time() - t0) / 60:.1f} min)", flush=True)


def report(cfg: dict) -> None:
    dest = ROOT / cfg["dest"]
    runs = []
    for r in select(cfg, dest):
        d = {k: np.array(v) for k, v in json.loads((dest / "per_instance" / f"{r['exp_id']}.json").read_text()).items()}
        ok = (d["success"] == 1) & (d["exited"] == 0)
        ar, x = d["ar"], d["ar_star"]
        runs.append(dict(variant=f"{r['mech']}_{r['learner']}", scen=r["scen"], seed=r["seed"], exp_id=r["exp_id"],
                         gap_paper=r["new"]["gap"], gap_old=float(1 - ar.mean() / x.mean()),
                         gap_completed_ratio=float(1 - ar[ok].mean() / x[ok].mean()),
                         gap_new=float(((x - ar) / x)[ok].mean()), completion=float(ok.mean()),
                         ar_completed=float(ar[ok].mean())))
    keys = ("gap_paper", "gap_old", "gap_completed_ratio", "gap_new", "completion", "ar_completed")
    table = []
    for v in dict.fromkeys(r["variant"] for r in runs):
        g = [r for r in runs if r["variant"] == v]
        seeds = sorted({r["seed"] for r in g})
        row = dict(variant=v, seeds=seeds)
        for k in keys:
            per = [st.mean(r[k] for r in g if r["seed"] == s) for s in seeds]              # per seed: mean of scenarios
            row[k] = dict({s: st.mean(r[k] for r in g if r["scen"] == s) for s in SCENS}, mean=st.mean(per), std=st.stdev(per))
        table.append(row)
    table.sort(key=lambda t: t["gap_new"]["mean"])
    worst = max(runs, key=lambda r: abs(r["gap_old"] - r["gap_paper"]))
    diff = abs(worst["gap_old"] - worst["gap_paper"])
    (dest / "regap.json").write_text(json.dumps(dict(runs=runs, table=table, max_repro_diff=diff), indent=1))
    # version 2 of the historical AR table for the panel (/api/v2/summary, next to the paper's table_2d.json)
    three = lambda x: {s: x[s] for s in SCENS}
    (dest / "table_v2.json").write_text(json.dumps(dict(
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S"), script="src/ops/reeval_v6_main.py",
        test_set="data/testset_v6.0.4/{scen}.json", n_test=5000, n_runs=len(runs), max_repro_diff=diff,
        cells=[dict(strategy=STRATEGY[t["variant"].split("_")[0]], RL_algorithm=t["variant"].split("_")[1].upper(),
                    seeds=t["seeds"], gap=three(t["gap_new"]), mean=t["gap_new"]["mean"], mean_std=t["gap_new"]["std"],
                    completion=three(t["completion"]), completion_mean=t["completion"]["mean"],
                    gap_v1_mean=t["gap_old"]["mean"]) for t in table]), indent=1))
    p = lambda x: f"{100 * x:.2f}%"
    L = ["# v6 主表按 v8.1 口径重算的 AR gap", "",
         "新口径：只算完成的实例，逐实例 (AR* − AR) / AR* 取均值。旧口径：全部实例，1 − mean(AR) / mean(AR*)。",
         f"复核：旧口径重算与原结果逐 run 最大相差 {100 * diff:.4f} 个百分点（{worst['exp_id']}）。", "",
         "| 变体 | LT | EQ | GT | 均值（新口径） | 完成率 LT / EQ / GT | 旧口径均值 |", "|---|---|---|---|---|---|---|"]
    for t in table:
        a, c = t["gap_new"], t["completion"]
        L.append(f"| {t['variant']} | {p(a['lt'])} | {p(a['eq'])} | {p(a['gt'])} | {p(a['mean'])} ± {p(a['std'])} | "
                 f"{p(c['lt'])} / {p(c['eq'])} / {p(c['gt'])} | {p(t['gap_old']['mean'])} |")
    (dest / "regap.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L), flush=True)
    if diff > cfg["repro_tol"]:
        raise SystemExit(f"old gaps not reproduced: {worst['exp_id']} differs by {diff:.6f} > {cfg['repro_tol']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["fetch", "eval", "report"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--scen", choices=SCENS)
    ap.add_argument("--mech", choices=["mask", "repair", "lagrange", "none"])
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / a.config).read_text(encoding="utf-8"))["reeval"]
    if a.step == "fetch":
        fetch(cfg)
    elif a.step == "eval":
        evaluate(cfg, a.scen, a.mech, cfg["workers"])
    else:
        report(cfg)


if __name__ == "__main__":
    main()
