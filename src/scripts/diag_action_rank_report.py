#!/usr/bin/env python3
"""Summarise results/diag_joint_regret/action_rank_raw.json (see diag_action_rank.py)."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
d = json.loads((ROOT / "results" / "diag_joint_regret" / "action_rank_raw.json").read_text())
Q = d["q"]

for scen in ("lt", "eq", "gt"):
    for ck in ("5M", "15M"):
        rows = [r for r in d["probs"] if r["scen"] == scen and r["ckpt"] == ck]
        for delta in (1e-6, 0.01, 0.03):
            mass, greedy_ok, rank, p_best_wrong, ratio, n_choice, n_near = [], [], [], [], [], [], []
            for r in rows:
                q = {n: Q[f"{scen}|{r['k']}|{r['t']}|{n}"] for n in r["legal"]}
                q = {n: v for n, v in q.items() if v is not None}
                if len(q) < 2:
                    continue
                best = max(q.values())
                near = {n for n, v in q.items() if best - v <= delta}
                if len(near) == len(q):
                    continue                                   # every action is near-optimal: no decision to judge
                p = {int(n): v for n, v in r["p"].items()}
                g = max(r["legal"], key=lambda n: p[n])
                order = sorted(q, key=lambda n: -p[n])
                mass.append(sum(p[n] for n in near))
                greedy_ok.append(g in near)
                rank.append(1 + min(order.index(n) for n in near))
                n_choice.append(len(q)); n_near.append(len(near))
                if g not in near:
                    pb = max(p[n] for n in near)
                    p_best_wrong.append(pb)
                    ratio.append(pb / p[g])
            mass, rank = np.array(mass), np.array(rank)
            pw, ra = np.array(p_best_wrong), np.array(ratio)
            print(f"{scen.upper()} {ck:>3s} δ={delta:<6g} states {len(mass):5d} (legal {np.mean(n_choice):.1f}, near {np.mean(n_near):.1f}) | "
                  f"near-opt mass {mass.mean():.2f} (median {np.median(mass):.2f}, <0.1: {np.mean(mass < 0.1):.0%}) | "
                  f"greedy near-opt {np.mean(greedy_ok):.0%} | rank of best near-opt: 1 {np.mean(rank == 1):.0%}, 2 {np.mean(rank == 2):.0%}, 3+ {np.mean(rank >= 3):.0%} | "
                  f"when wrong: p(near) {np.median(pw):.2f}, p(near)/p(greedy) median {np.median(ra):.2f}, >0.5: {np.mean(ra > 0.5):.0%}")
        print()
