#!/usr/bin/env python3
"""Thesis figures and tables of the latency study: J, AR and L of the exact optimum and of Masking PPO, per scenario
(LT / EQ / GT) and objective (AR-only / Latency-only / Combined), PPO as mean +- SD over seeds.

    .venv/bin/python src/scripts/latency_rl_report.py --eval results/latency_rl_50m/eval_test_s1 \\
        results/latency_rl_50m/eval_test_s2 results/latency_rl_50m/eval_test_s3 --out results/latency_rl_50m/report

--eval: one latency_rl_eval.py output directory per seed (per_instance.csv), all on the same test instances.

Metrics (professor's definition):
  J   = AR_norm - L_norm, scored with the scale fixed before training (results/latency_ar_study/scales.json), higher better
  AR  = per instance, mean over the switched-on ECUs of used / total capacity; % (differences in percentage points)
  L   = per instance, one-way request transmission delay client -> hosting ECU, weighted by the request counts; us.
        Currently the propagation part D / v only (upload part pending: S_m, B not fixed).

Solution quality (figures, quality table, the three differences) uses, per scenario, the COMMON instances: those every
policy in the figure (all objectives, all seeds) placed completely (all services, no violation, no EXIT); n is printed.
The exact solution of an objective is the same for every seed. Rates (complete placement, capacity / privacy violation,
EXIT) are over ALL test instances.

Writes into --out: fig_J / fig_AR / fig_L (.png, .pdf), quality.csv, rates.csv, differences.csv, report.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
from paper_rl import latency as LAT  # noqa: E402

V = LAT.SIM["v_km_per_s"]
SCENS = ["LT", "EQ", "GT"]
OBJS = ["ar", "lat", "joint"]
NAME = {"ar": "AR-only", "lat": "Latency-only", "joint": "Combined"}
C_EXACT, C_PPO = "#257de0", "#f47230"        # categorical slots 1 and 2 of the reference palette
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def ms(xs: list[float]) -> tuple[float, float]:
    return (st.mean(xs), st.stdev(xs) if len(xs) > 1 else 0.0)


def fmt(m: float, s: float, d: int = 2, seeds: int = 1) -> str:
    return f"{m:.{d}f} ± {s:.{d}f}" if seeds > 1 else f"{m:.{d}f}"


def load(dirs: list[str]) -> dict:
    """rows[(seed, scen, obj, instance)] = row of per_instance.csv; seed = position in --eval, from 1."""
    rows = {}
    for s, d in enumerate(dirs, 1):
        with open(Path(d) / "per_instance.csv", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                rows[(s, r["scenario"], r["objective"], int(r["instance"]))] = r
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="", help="model label in titles, e.g. '50M'")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load(a.eval)
    seeds = sorted({k[0] for k in rows})
    S = len(seeds)
    yes = lambda r, c: r[c] == "True"

    # ── rates over all instances ───────────────────────────────────────────────────────────────────────────
    rates = []
    for scen in SCENS:
        for obj in OBJS:
            per = defaultdict(list)
            for s in seeds:
                rs = [r for (s2, sc, o, _), r in rows.items() if s2 == s and sc == scen and o == obj]
                n = len(rs)
                per["n"].append(n)
                for col, key in (("completed", "complete"), ("capacity_violated", "capacity"),
                                 ("privacy_violated", "privacy"), ("exited", "exit")):
                    per[key].append(100 * sum(yes(r, col) for r in rs) / n)
            rates.append({"scenario": scen, "objective": NAME[obj], "n_instances": per["n"][0],
                          **{f"{k}_pct_mean": ms(per[k])[0] for k in ("complete", "capacity", "privacy", "exit")},
                          **{f"{k}_pct_sd": ms(per[k])[1] for k in ("complete", "capacity", "privacy", "exit")}})

    # ── solution quality on the common instances ───────────────────────────────────────────────────────────
    quality, diffs, common_n = [], [], {}
    Q = {}                                       # (scen, obj, metric) -> {"exact": v, "ppo": [per seed]}
    for scen in SCENS:
        ids = sorted({i for (_, sc, _, i) in rows if sc == scen})
        common = [i for i in ids if all(yes(rows[(s, scen, o, i)], "completed") for s in seeds for o in OBJS)]
        common_n[scen] = (len(common), len(ids))
        for obj in OBJS:
            r0 = [rows[(seeds[0], scen, obj, i)] for i in common]
            ex = {"J": st.mean(float(r["exact_J"]) for r in r0),
                  "AR": 100 * st.mean(float(r["exact_AR"]) for r in r0),
                  "L": st.mean(float(r["exact_D_km"]) for r in r0) / V * 1e6}
            pp = {"J": [], "AR": [], "L": []}
            for s in seeds:
                rs = [rows[(s, scen, obj, i)] for i in common]
                pp["J"].append(st.mean(float(r["J"]) for r in rs))
                pp["AR"].append(100 * st.mean(float(r["AR"]) for r in rs))
                pp["L"].append(st.mean(float(r["D_km"]) for r in rs) / V * 1e6)
            for m in ("J", "AR", "L"):
                Q[(scen, obj, m)] = {"exact": ex[m], "ppo": pp[m]}
            quality.append({"scenario": scen, "objective": NAME[obj], "n_common": len(common),
                            **{f"exact_{m}": ex[m] for m in ("J", "AR", "L")},
                            **{f"ppo_{m}_mean": ms(pp[m])[0] for m in ("J", "AR", "L")},
                            **{f"ppo_{m}_sd": ms(pp[m])[1] for m in ("J", "AR", "L")}})

        # the three differences, exact and PPO (PPO: per seed, then mean +- SD)
        def d(obj1, obj2, m):
            e = Q[(scen, obj1, m)]["exact"] - Q[(scen, obj2, m)]["exact"]
            p = [x - y for x, y in zip(Q[(scen, obj1, m)]["ppo"], Q[(scen, obj2, m)]["ppo"])]
            return e, p
        for comp, metric, (e, p) in (
                ("Combined vs AR-only", "dL_us", d("joint", "ar", "L")),
                ("Combined vs AR-only", "dAR_pp", d("joint", "ar", "AR")),
                ("Combined vs Latency-only", "dAR_pp", d("joint", "lat", "AR")),
                ("Combined vs Latency-only", "dL_us", d("joint", "lat", "L")),
                ("Combined: PPO vs exact", "dJ", (0.0, [x - Q[(scen, "joint", "J")]["exact"] for x in Q[(scen, "joint", "J")]["ppo"]])),
                ("Combined vs AR-only", "dJ", d("joint", "ar", "J")),
                ("Combined vs Latency-only", "dJ", d("joint", "lat", "J"))):
            diffs.append({"scenario": scen, "comparison": comp, "metric": metric, "exact": e,
                          "ppo_mean": ms(p)[0], "ppo_sd": ms(p)[1]})

    for name, rr in (("rates.csv", rates), ("quality.csv", quality), ("differences.csv", diffs)):
        with open(out / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)

    # ── figures ────────────────────────────────────────────────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.titlesize": 11, "font.family": "DejaVu Sans"})
    ylab = {"J": "Combined objective J\n(higher is better)", "AR": "Resource utilisation AR (%)\n(higher is better)",
            "L": "Request transmission delay L (µs)\n(lower is better)"}
    for m in ("J", "AR", "L"):
        fig, axes = plt.subplots(1, 3, figsize=(11, 4.0), sharey=True)
        for ax, scen in zip(axes, SCENS):
            x = range(len(OBJS))
            w = 0.36
            ev = [Q[(scen, o, m)]["exact"] for o in OBJS]
            pm = [ms(Q[(scen, o, m)]["ppo"])[0] for o in OBJS]
            ps = [ms(Q[(scen, o, m)]["ppo"])[1] for o in OBJS]
            ax.bar([i - w / 2 - 0.01 for i in x], ev, w, color=C_EXACT, label="Exact optimum", zorder=2)
            ax.bar([i + w / 2 + 0.01 for i in x], pm, w, color=C_PPO, label=f"Masking PPO (mean ± SD, {S} seeds)",
                   yerr=ps if S > 1 else None, error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3}, zorder=2)
            ax.axhline(0, color=INK2, lw=0.8, zorder=1)
            ax.set_xticks(list(x), [NAME[o] for o in OBJS])
            ax.set_title(f"{scen}  (n = {common_n[scen][0]} / {common_n[scen][1]})")
            ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axes[0].set_ylabel(ylab[m])
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False, fontsize=9)
        fig.suptitle(f"{m}: exact optimum vs Masking PPO{(' ' + a.label) if a.label else ''}, common completely placed "
                     f"test instances (n per scenario)", fontsize=11, y=0.99)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        for ext in ("png", "pdf"):
            fig.savefig(out / f"fig_{m}.{ext}", dpi=200)
        plt.close(fig)

    # ── report.md ──────────────────────────────────────────────────────────────────────────────────────────
    def q(scen, obj, m, dd):
        v = Q[(scen, obj, m)]
        return f"{v['exact']:.{dd}f} | {fmt(*ms(v['ppo']), dd, S)}"
    D = {(x["scenario"], x["comparison"], x["metric"]): x for x in diffs}
    def dv(scen, comp, met, dd, sign=True):
        x = D[(scen, comp, met)]
        f = "+" if sign else ""
        p = f"{x['ppo_mean']:{f}.{dd}f}" + (f" ± {x['ppo_sd']:.{dd}f}" if S > 1 else "")
        return f"{x['exact']:{f}.{dd}f}", p
    md = [f"# 时延研究：J / AR / L{(' · ' + a.label) if a.label else ''}", "",
          f"- 测试集：每个场景 {common_n['LT'][1]} 个实例（data/testset_v6.0.4，前 n 个），精确解全部证明最优。"
          f"PPO：{S} 个种子，均值 ± 标准差。",
          "- 解质量（J、AR、L 和三个差值）只用**共同样本**：所有目标、所有种子的策略都完整部署成功的实例；"
          + "，".join(f"{s} {common_n[s][0]} / {common_n[s][1]}" for s in SCENS) + "。",
          "- L 目前只含传播时延 D / v（v = 2×10⁵ km/s），上传部分待定（S_m、B 未定）。J 用训练前锁定的归一化参数评分。", "",
          "## 1. 解质量（共同样本）", "",
          "| 场景 | 目标 | J 精确 | J PPO | AR % 精确 | AR % PPO | L µs 精确 | L µs PPO |", "|---|---|---|---|---|---|---|---|"]
    for scen in SCENS:
        for o in OBJS:
            md.append(f"| {scen} | {NAME[o]} | {q(scen, o, 'J', 3)} | {q(scen, o, 'AR', 1)} | {q(scen, o, 'L', 2)} |")
    md += ["", "## 2. 论文结论用的三个差值", "",
           "| 场景 | 比较 | 指标 | 精确解 | Masking PPO |", "|---|---|---|---|---|"]
    for scen in SCENS:
        for comp, met, unit, dd in (("Combined vs AR-only", "dL_us", "时延 L 变化 (µs)", 2),
                                    ("Combined vs AR-only", "dAR_pp", "AR 变化 (百分点)", 1),
                                    ("Combined vs Latency-only", "dAR_pp", "AR 变化 (百分点)", 1),
                                    ("Combined vs Latency-only", "dL_us", "时延 L 变化 (µs)", 2),
                                    ("Combined: PPO vs exact", "dJ", "J 差 (PPO − 精确)", 3)):
            e, p = dv(scen, comp, met, dd)
            md.append(f"| {scen} | {comp} | {unit} | {'—' if comp.startswith('Combined:') else e} | {p} |")
    md += ["", "变化 = Combined − 对照（时延为负表示 Combined 更快；AR 为负表示 Combined 利用率更低）。", "",
           "## 3. 全部测试实例上的比例（%）", "",
           "| 场景 | 目标 | 完整部署 | 容量违规 | 隐私违规 | EXIT |", "|---|---|---|---|---|---|"]
    for r in rates:
        f2 = lambda k: fmt(r[f"{k}_pct_mean"], r[f"{k}_pct_sd"], 1, S)
        md.append(f"| {r['scenario']} | {r['objective']} | {f2('complete')} | {f2('capacity')} | {f2('privacy')} | {f2('exit')} |")
    md += ["", "图：fig_J、fig_AR、fig_L（.png / .pdf）。"]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
