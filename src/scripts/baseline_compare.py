#!/usr/bin/env python3
"""Paper tables: Mask PPO against the Xu et al. (2020) baselines and the exact optimum, on the same test instances.

    .venv/bin/python src/scripts/baseline_compare.py --baselines results/baselines/per_instance.csv
                                                     --rl <latency_rl_eval out>/per_instance.csv [--out results/baselines]

Groups (RL objective: compared baselines):
  AR-only       ar:    bfd_pt, ffd_pt, tsp_ar_al      AR %, AR difference (pp), AR gap to the AR-only ILP (%)
  Latency-only  lat:   nearest                         D km, D difference (km), D gap to the Latency-only ILP (%)
  Combined      joint: tsp_ar_d                        J, AR, D differences; absolute J gap to the Combined ILP;
                                                       trade-offs of Combined against the AR-only / Latency-only policies
Rules: differences between two methods over the instances both completed (complete, violation-free), with that count;
completion over all instances; one row per scenario and an equal-weight LT/EQ/GT mean (mean of the three scenario
means). A difference is "policy - baseline" (positive AR / J = policy better; negative D = policy better).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
SCENS = ("LT", "EQ", "GT")
GROUPS = {"ar": ["bfd_pt", "ffd_pt", "tsp_ar_al"], "lat": ["nearest"], "joint": ["tsp_ar_d"]}
NAMES = {"bfd_pt": "BFD-PT", "ffd_pt": "FFD-PT", "tsp_ar_al": "TSP (原目标)", "nearest": "Nearest Feasible",
         "tsp_ar_d": "TSP (适配)", "ar": "Mask PPO AR-only", "lat": "Mask PPO Latency-only", "joint": "Mask PPO Combined"}


def load(path: str, key: str) -> dict:
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        r["completed"] = r["completed"] == "True"
        for k in ("AR", "D_km", "J"):
            r[k] = float(r[k]) if r.get(k) not in (None, "") else None
        out[(r[key], r["scenario"].upper(), int(r["instance"]))] = r
    return out


def exact(r: dict) -> dict:
    g = lambda k: float(r[k])
    if "exact_ar_AR" in r:                                   # baseline_eval rows carry all three schemes
        return {"ar": g("exact_ar_AR"), "lat": g("exact_lat_D_km"), "joint": g("exact_joint_J")}
    return None


def stats(rows_by: dict, method: str, scen: str, ids: list[int]) -> dict:
    rs = [rows_by[(method, scen, i)] for i in ids]
    ok = [r for r in rs if r["completed"]]
    return {"n": len(rs), "compl": 100 * len(ok) / len(rs), "ok": {int(r["instance"]) for r in ok}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baselines", default="results/baselines/per_instance.csv")
    ap.add_argument("--rl", required=True)
    ap.add_argument("--out", default="results/baselines")
    a = ap.parse_args()
    B, R = load(a.baselines, "method"), load(a.rl, "objective")
    rows = {**B, **R}
    ids = {s: sorted(i for (m, sc, i) in B if sc == s and m == "nearest") for s in SCENS}
    EX = {(s, i): exact(B[("nearest", s, i)]) for s in SCENS for i in ids[s]}
    pct = lambda x: f"{x:.2f}"
    md, flat = [], []

    def val(m, s, i, k):
        return rows[(m, s, i)][k]

    for obj, bases in GROUPS.items():
        md += [f"## {'AR-only' if obj == 'ar' else 'Latency-only' if obj == 'lat' else 'Combined'}", ""]
        # per-method absolute table
        md += ["| 方法 | 场景 | 完整可行 % | AR % | D km | J | gap (对本组 ILP) |", "|---|---|---|---|---|---|---|"]
        for m in [obj] + bases:
            acc = []
            for s in SCENS:
                if not all((m, s, i) in rows for i in ids[s]):
                    continue
                st = stats(rows, m, s, ids[s])
                ok = sorted(st["ok"])
                ar = np.array([val(m, s, i, "AR") for i in ok]); d = np.array([val(m, s, i, "D_km") for i in ok])
                j = np.array([val(m, s, i, "J") for i in ok]); e = np.array([EX[(s, i)][obj] for i in ok])
                gap = (100 * np.mean((e - ar) / e) if obj == "ar" else 100 * np.mean((d - e) / e) if obj == "lat"
                       else float(np.mean(e - j)))
                v = [st["compl"], 100 * ar.mean(), d.mean(), j.mean(), gap]
                acc.append(v)
                md.append(f"| {NAMES[m]} | {s} | {v[0]:.1f} | {pct(v[1])} | {v[2]:.3f} | {v[3]:.3f} | {v[4]:.3f} |")
                flat.append({"group": obj, "method": m, "scenario": s, "completion_pct": v[0], "n_completed": len(ok),
                             "AR_pct": v[1], "D_km": v[2], "J": v[3], "gap": v[4]})
            if len(acc) == 3:
                v = np.mean(acc, 0)
                md.append(f"| {NAMES[m]} | 等权均值 | {v[0]:.1f} | {pct(v[1])} | {v[2]:.3f} | {v[3]:.3f} | {v[4]:.3f} |")
        md += ["", "gap：AR-only 为相对 AR-only ILP 的 AR gap（%），Latency-only 为相对 Latency-only ILP 的距离 gap（%），"
               "Combined 为相对 Combined ILP 的绝对 J gap；均在各自完整可行实例上。", ""]
        # paired differences policy - baseline on common completed instances
        others = bases + ([("ar"), ("lat")] if obj == "joint" else [])
        md += ["| 对照 | 场景 | 共同实例 n | ΔAR (pp) | ΔD (km) | ΔJ | Δ完整可行 (pp) |", "|---|---|---|---|---|---|---|"]
        for b in others:
            acc = []
            for s in SCENS:
                if not all((x, s, i) in rows for x in (obj, b) for i in ids[s]):
                    continue
                sp, sb = stats(rows, obj, s, ids[s]), stats(rows, b, s, ids[s])
                com = sorted(sp["ok"] & sb["ok"])
                dd = lambda k: np.array([val(obj, s, i, k) - val(b, s, i, k) for i in com])
                v = [len(com), 100 * dd("AR").mean(), dd("D_km").mean(), dd("J").mean(), sp["compl"] - sb["compl"]]
                acc.append(v)
                md.append(f"| {NAMES[obj]} − {NAMES[b]} | {s} | {v[0]} | {v[1]:+.2f} | {v[2]:+.3f} | {v[3]:+.3f} | {v[4]:+.1f} |")
                flat.append({"group": obj, "method": f"{obj}-{b}", "scenario": s, "n_common": v[0], "dAR_pp": v[1],
                             "dD_km": v[2], "dJ": v[3], "dcompl_pp": v[4]})
            if len(acc) == 3:
                v = np.mean(acc, 0)
                md.append(f"| {NAMES[obj]} − {NAMES[b]} | 等权均值 | {v[0]:.0f} | {v[1]:+.2f} | {v[2]:+.3f} | {v[3]:+.3f} | {v[4]:+.1f} |")
        md += ["", "差值 = 策略 − 对照，在两者都完整可行的共同实例上计算；ΔAR、ΔJ 为正、ΔD 为负表示策略更好。", ""]
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(out / "compare.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in flat for k in r)))
        w.writeheader()
        w.writerows(flat)
    print("\n".join(md))


if __name__ == "__main__":
    main()
