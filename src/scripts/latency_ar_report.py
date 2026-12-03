#!/usr/bin/env python3
"""Summary of the AR vs. latency study (src/scripts/latency_ar_study.py): tables, paired differences, checks.

    .venv\\Scripts\\python.exe src\\scripts\\latency_ar_report.py [--dir results/latency_ar_study]
                                                              [--size-kb S --rate-mbps B]

Reads <dir>/test_<scen>.csv, config.json, scales.json; writes into <dir>:
    summary.csv   per scenario and scheme: AR %, weighted distance km, propagation latency us, full upload latency
                  ms (only with --size-kb/--rate-mbps, else empty = pending), joint score J, active ECUs, proven share
    paired.csv    per scenario: Combined - AR-only and Combined - Latency-only, per-instance paired differences of
                  AR (pp), D (km), L_prop (us), J: mean, std, 95% t interval, share of instances < 0 / = 0 / > 0
    checks.json   proven optimality, constraint checks, AR-only vs. the dataset AR*, and the cross-checks every exact
                  solution must pass (each scheme is best on its own objective among the three placements)
    summary.md    the two tables above, as Markdown

Full latency: L = D/v + T with T = sum_m Q_m S_m / (Q B), the same for every placement of an instance (every service is
placed once), so it shifts all three schemes equally and leaves every paired difference unchanged. With one common
request size S (KB) and rate B (Mbit/s), T = 8 S / (1000 B) s per request.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent.parent
SCENS = ("lt", "eq", "gt")
SCHEMES = ("AR-only", "Latency-only", "Combined")
PAIRS = (("Combined", "AR-only"), ("Combined", "Latency-only"))
EPS = 1e-6


def load(d: Path, scen: str) -> dict[int, dict[str, dict]]:
    by = {}
    with open(d / f"test_{scen}.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            by.setdefault(int(r["instance"]), {})[r["scheme"]] = r
    return by


def ci(x: np.ndarray) -> tuple[float, float, float, float]:
    m, s = float(x.mean()), float(x.std(ddof=1))
    h = float(stats.t.ppf(0.975, len(x) - 1) * s / math.sqrt(len(x)))
    return m, s, m - h, m + h


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(ROOT / "results" / "latency_ar_study"))
    ap.add_argument("--size-kb", type=float, default=None)
    ap.add_argument("--rate-mbps", type=float, default=None)
    a = ap.parse_args()
    d = Path(a.dir)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    v = cfg["sim"]["v_km_per_s"]
    t_ms = 8 * a.size_kb / (1000 * a.rate_mbps) * 1e3 if a.size_kb and a.rate_mbps else None

    summary, paired, checks = [], [], {}
    for scen in SCENS:
        by = load(d, scen)
        ids = sorted(by)
        data = json.loads((ROOT / cfg["test_file"].format(scen=scen)).read_text(encoding="utf-8"))
        data = data if isinstance(data, list) else data["instances"]
        assert all(set(by[i]) == set(SCHEMES) for i in ids), f"{scen}: missing schemes"
        g = lambda s, k: np.array([float(by[i][s][k]) for i in ids])
        ok = lambda s, k: sum(by[i][s][k] == "True" for i in ids)
        ar = {s: g(s, "AR") for s in SCHEMES}
        dk = {s: g(s, "D_km") for s in SCHEMES}
        j = {s: g(s, "J") for s in SCHEMES}
        same = lambda s1, s2: sum(by[i][s1]["alloc"] == by[i][s2]["alloc"] for i in ids)
        star = g("AR-only", "ar_star_dataset")
        checks[scen] = {
            "instances": len(ids),
            "proven_optimal": {s: ok(s, "proven_optimal") for s in SCHEMES},
            "feasible": {s: ok(s, "feasible") for s in SCHEMES},
            "each_service_once": {s: ok(s, "once") for s in SCHEMES},
            "capacity_ok": {s: ok(s, "capacity_ok") for s in SCHEMES},
            "privacy_ok": {s: ok(s, "privacy_ok") for s in SCHEMES},
            "ar_only_minus_dataset_ar_star_max_abs": float(np.abs(ar["AR-only"] - star).max()),
            "violations_ar_only_not_max_ar": int((ar["AR-only"] < np.maximum(ar["Latency-only"], ar["Combined"]) - EPS).sum()),
            "violations_latency_only_not_min_d": int((dk["Latency-only"] > np.minimum(dk["AR-only"], dk["Combined"]) + EPS).sum()),
            "violations_combined_not_max_j": int((j["Combined"] < np.maximum(j["AR-only"], j["Latency-only"]) - EPS).sum()),
            "combined_same_placement_as_ar_only": same("Combined", "AR-only"),
            "combined_same_placement_as_latency_only": same("Combined", "Latency-only"),
            "ar_only_same_placement_as_dataset_alloc": sum(json.loads(by[i]["AR-only"]["alloc"]) == list(data[i]["alloc"])
                                                           for i in ids),
            "milp_per_instance_mean": {s: float(g(s, "n_milp").mean()) for s in SCHEMES},
        }
        for s in SCHEMES:
            summary.append({
                "scenario": scen.upper(), "scheme": s, "n": len(ids),
                "AR_pct": 100 * ar[s].mean(), "AR_pct_std": 100 * ar[s].std(ddof=1),
                "D_km": dk[s].mean(), "D_km_std": dk[s].std(ddof=1),
                "L_prop_us": dk[s].mean() / v * 1e6,
                "L_full_ms": (dk[s].mean() / v * 1e3 + t_ms) if t_ms is not None else "",
                "J": j[s].mean(), "active_ecus": g(s, "active_ecus").mean(),
                "proven_pct": 100 * ok(s, "proven_optimal") / len(ids),
            })
        for s1, s2 in PAIRS:
            row = {"scenario": scen.upper(), "pair": f"{s1} - {s2}", "n": len(ids)}
            for name, x in (("dAR_pp", 100 * (ar[s1] - ar[s2])), ("dD_km", dk[s1] - dk[s2]),
                            ("dL_prop_us", (dk[s1] - dk[s2]) / v * 1e6), ("dJ", j[s1] - j[s2])):
                m, s, lo, hi = ci(x)
                row.update({f"{name}_mean": m, f"{name}_std": s, f"{name}_ci_lo": lo, f"{name}_ci_hi": hi,
                            f"{name}_neg_pct": 100 * float((x < -EPS).mean()),
                            f"{name}_zero_pct": 100 * float((np.abs(x) <= EPS).mean()),
                            f"{name}_pos_pct": 100 * float((x > EPS).mean())})
            paired.append(row)

    for name, rows in (("summary.csv", summary), ("paired.csv", paired)):
        with open(d / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (d / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")

    full = "待定（S_m、B 未定）" if t_ms is None else f"S = {a.size_kb} KB, B = {a.rate_mbps} Mbit/s"
    md = ["| 场景 | 方案 | AR (%) | 加权距离 (km) | 传播时延 (µs) | 上传时延 (ms) | J | 启用 ECU | 证明最优 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        lf = "待定" if r["L_full_ms"] == "" else f"{r['L_full_ms']:.3f}"
        md.append(f"| {r['scenario']} | {r['scheme']} | {r['AR_pct']:.2f} ± {r['AR_pct_std']:.2f} | "
                  f"{r['D_km']:.3f} ± {r['D_km_std']:.3f} | {r['L_prop_us']:.2f} | {lf} | {r['J']:.3f} | "
                  f"{r['active_ecus']:.2f} | {r['proven_pct']:.0f}% |")
    md += ["", f"上传时延：{full}", "",
           "| 场景 | 配对差值 | ΔAR (pp) [95% CI] | ΔD (km) [95% CI] | ΔL_prop (µs) [95% CI] | ΔJ | ΔD<0 / =0 / >0 |",
           "|---|---|---|---|---|---|---|"]
    for r in paired:
        f = lambda k, p: f"{r[k + '_mean']:+.{p}f} [{r[k + '_ci_lo']:+.{p}f}, {r[k + '_ci_hi']:+.{p}f}]"
        md.append(f"| {r['scenario']} | {r['pair']} | {f('dAR_pp', 2)} | {f('dD_km', 3)} | {f('dL_prop_us', 2)} | "
                  f"{r['dJ_mean']:+.3f} | {r['dD_km_neg_pct']:.1f}% / {r['dD_km_zero_pct']:.1f}% / {r['dD_km_pos_pct']:.1f}% |")
    (d / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print()
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
