#!/usr/bin/env python3
"""Summarise results/diag_joint_regret/critic_raw.json against the exact Q* (action_rank_raw.json)."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent.parent
D = ROOT / "results" / "diag_joint_regret"
C = json.loads((D / "critic_raw.json").read_text())
QS = json.loads((D / "action_rank_raw.json").read_text())["q"]
P = {(r["scen"], r["k"], r["t"]): {int(n): v for n, v in r["p"].items()}
     for r in json.loads((D / "action_rank_raw.json").read_text())["probs"] if r["ckpt"] == "15M"}
DELTA = 0.01

for scen in ("lt", "eq", "gt"):
    rows = [r for r in C if r["scen"] == scen]
    span = None
    vs, vmc = [], []
    st = {"n": 0, "pol": 0, "crit": 0, "qpi": 0, "qpi_says_greedy_better": 0, "wrong": 0,
          "rho_c": [], "rho_pi": [], "rho_c_pi": [], "snr": [], "gap_pi": [], "gap_c": []}
    for r in rows:
        acts = {int(a): v for a, v in r["act"].items()}
        p = P[(scen, r["k"], r["t"])]
        vs.append(r["vc_s"]); vmc.append(sum(p[a] * acts[a]["q_mean"] for a in acts))
        q = {a: QS.get(f"{scen}|{r['k']}|{r['t']}|{a}") for a in acts}
        q = {a: v for a, v in q.items() if v is not None}
        if len(q) < 2:
            continue
        best = max(q.values())
        near = {a for a, v in q.items() if best - v <= DELTA}
        if len(near) == len(q):
            continue
        st["n"] += 1
        g = r["a_greedy"]
        arg = lambda f: max(q, key=f)
        st["pol"] += g in near
        st["crit"] += arg(lambda a: acts[a]["vc"]) in near
        st["qpi"] += arg(lambda a: acts[a]["q_mean"]) in near
        A = sorted(q)
        if len({round(q[a], 9) for a in A}) > 1:
            st["rho_c"].append(spearmanr([acts[a]["vc"] for a in A], [q[a] for a in A])[0])
            st["rho_pi"].append(spearmanr([acts[a]["q_mean"] for a in A], [q[a] for a in A])[0])
            st["rho_c_pi"].append(spearmanr([acts[a]["vc"] for a in A], [acts[a]["q_mean"] for a in A])[0])
        if g not in near:
            st["wrong"] += 1
            b = max(near, key=lambda a: q[a])
            d_pi = acts[b]["q_mean"] - acts[g]["q_mean"]
            st["gap_pi"].append(d_pi)
            st["gap_c"].append(acts[b]["vc"] - acts[g]["vc"])
            st["qpi_says_greedy_better"] += d_pi <= 0
            sd = np.mean([acts[b]["q_std"], acts[g]["q_std"]])
            if sd > 0:
                st["snr"].append(d_pi / sd)
    n, w = st["n"], st["wrong"]
    nm = lambda x: np.nanmean(x) if len(x) else float("nan")
    print(f"=== {scen.upper()}  decision states {n}, policy wrong {w}")
    print(f"  critic V(s) vs MC V^pi(s): corr {np.corrcoef(vs, vmc)[0, 1]:.3f}, mean abs err {np.mean(np.abs(np.subtract(vs, vmc))):.4f}, "
          f"MC V spread (std over states) {np.std(vmc):.4f}")
    print(f"  argmax lands in near-opt set: policy {st['pol'] / n:.0%} | critic V(s') {st['crit'] / n:.0%} | MC Q^pi {st['qpi'] / n:.0%}")
    print(f"  within-state Spearman vs Q*: critic {nm(st['rho_c']):.2f}, MC Q^pi {nm(st['rho_pi']):.2f};  critic vs Q^pi {nm(st['rho_c_pi']):.2f}")
    if w:
        print(f"  when policy wrong: Q^pi(near-opt) - Q^pi(greedy) median {np.median(st['gap_pi']):+.4f} "
              f"(<=0, i.e. under current policy greedy looks as good or better: {st['qpi_says_greedy_better'] / w:.0%}); "
              f"critic diff median {np.median(st['gap_c']):+.4f}")
        print(f"  signal / single-return std (when wrong): median {np.median(st['snr']):.2f}, >1: {np.mean(np.array(st['snr']) > 1):.0%}")
