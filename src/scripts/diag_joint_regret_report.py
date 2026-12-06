#!/usr/bin/env python3
"""Summarise results/diag_joint_regret/<tag>_raw.json: where (which step) and on what (AR / latency) J is lost.

    .venv/bin/python src/scripts/diag_joint_regret_report.py full15m [l6]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
from paper_rl import latency as LAT  # noqa: E402

EPS = 1e-6

for tag in sys.argv[1:]:
    data = json.loads((ROOT / "results" / "diag_joint_regret" / f"{tag}_raw.json").read_text())
    for scen in ("lt", "eq", "gt"):
        es = [e for e in data if e["scen"] == scen]
        if not es:
            continue
        sc = LAT.load_scales(scen)
        ok = [e for e in es if e["completed"] and all(v is not None for v in e["V"])]
        M = max(len(e["steps"]) for e in ok)
        R = np.zeros((len(ok), M)); RA = np.zeros_like(R); RD = np.zeros_like(R)
        for i, e in enumerate(ok):
            V = e["V"]
            for t in range(len(e["steps"])):
                R[i, t] = V[t][2] - V[t + 1][2]
                RA[i, t] = (V[t][0] - V[t + 1][0]) / sc["s_ar"]
                RD[i, t] = (V[t + 1][1] - V[t][1]) / sc["s_d"]
        tot = R.sum()
        gap = R.sum(1)
        ar_gap = np.array([(e["V"][0][0] - e["ar"]) / e["V"][0][0] for e in ok])
        dead = [e for e in es if not e["completed"]]
        first_inf = [next((t for t, v in enumerate(e["V"]) if v is None), None) for e in dead]
        print(f"\n=== {tag} {scen.upper()}  completed {len(ok)}/{len(es)}  mean J gap {gap.mean():.3f}  "
              f"AR gap {100 * ar_gap.mean():.2f}%  zero-gap {np.mean(gap < EPS):.1%}")
        print(f"  J loss split: AR part {RA.sum() / tot:+.1%}, latency part {RD.sum() / tot:+.1%}")
        print("  step:      " + " ".join(f"{t:>5d}" for t in range(M)))
        print("  share J:   " + " ".join(f"{R[:, t].sum() / tot:5.1%}" for t in range(M)))
        print("  AR part:   " + " ".join(f"{RA[:, t].sum() / tot:5.1%}" for t in range(M)))
        print("  lat part:  " + " ".join(f"{RD[:, t].sum() / tot:5.1%}" for t in range(M)))
        print("  P(err):    " + " ".join(f"{np.mean(R[:, t] > EPS):5.1%}" for t in range(M)))
        c = np.cumsum([R[:, t].sum() / tot for t in range(M)])
        print(f"  cumulative: first 3 {c[2]:.0%}, first 5 {c[4]:.0%}, first half {c[M // 2 - 1]:.0%}")
        nerr = (R > EPS).sum(1)
        print(f"  mistakes per instance: mean {nerr.mean():.2f}, "
              f"dist " + ", ".join(f"{j}:{np.mean(nerr == j):.0%}" for j in range(5)) + f", 5+:{np.mean(nerr >= 5):.0%}")
        big = np.sort(gap)[::-1]
        print(f"  gap concentration: top 10% instances carry {big[:len(big) // 10].sum() / big.sum():.0%} of J loss")
        if dead:
            print(f"  not completed {len(dead)}: first dead-end step {sorted(x for x in first_inf if x is not None)[:20]}")
