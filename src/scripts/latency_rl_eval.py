#!/usr/bin/env python3
"""Evaluate the three latency-study Masking + PPO policies against the exact optimum of the same objective.

    .venv\\Scripts\\python.exe src\\scripts\\latency_rl_eval.py --runs results/latency_rl/runs.json [--n-test 1000]
                                                            [--out results/latency_rl/eval_<tag>] [--device cpu]
    .venv\\Scripts\\python.exe src\\scripts\\latency_rl_eval.py --runs ... --diagnostic       # request-shift diagnostic only

runs.json: {"<scen>": {"ar": "<model.zip>", "lat": "...", "joint": "..."}, ...} (paths relative to the repo root).

Test instances: ids 0..n-1 of data/testset_v6.0.4/<scen>.json with the inputs seeded as in latency_ar_study ("test"),
whose exact optima (all three schemes, proven) are in results/latency_ar_study/test_<scen>.csv. Each policy runs one
deterministic episode per instance (argmax under the action mask, EXIT allowed only at a dead end).

Writes into --out:
  per_instance.csv   scenario, objective, instance, completed (all services placed, no violation, no EXIT), exited,
                     violated (capacity_violated or privacy_violated: a conflict set on one ECU), AR, D_km, L_prop_us, J, objective value of the policy and of the exact solution of the
                     same objective, gap (exact - policy; AR in pp, latency as D in km, J), decision ms
  summary.csv / .md  per scenario and objective: completion / violation / EXIT rate over ALL instances; AR %, D km,
                     L_prop us, J, the gap to the exact solution of the same objective and its 95% interval over the
                     COMPLETED instances (the exact values over the same instances next to them); decision time
  diagnostic.json    (--diagnostic) one instance, fixed capacities / conflicts / positions, two request distributions:
                     exact placement of every scheme and the policies' placement under each
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))

from paper_rl import latency as LAT  # noqa: E402
from paper_rl.env import PlacementEnv  # noqa: E402

V = LAT.SIM["v_km_per_s"]


def load_model(path: str, device: str, algo: str = "mask_ppo"):
    from paper_rl.train import model_class, split_algo
    mech, learner = split_algo(algo)
    return model_class(learner, mech).load(str(ROOT / path), device=device)


def policy_env(insts: list, algo: str, path: str, **lat) -> PlacementEnv:
    """The evaluation environment of a policy trained with `algo`, as train.py builds it: EXIT with Masking only;
    Lagrangian with the run's final lambda (results.json next to the model) and its lambda_max."""
    from paper_rl.train import split_algo
    mech, _ = split_algo(algo)
    kw = {}
    if mech == "lagrange":
        res = json.loads((ROOT / path).parent.joinpath("results.json").read_text())["training"]
        lm = res.get("lambda_max")
        kw = {"lam": float(res["final_lambda"]), "lam_max": float("inf") if lm in (None, "none") else float(lm)}
    return PlacementEnv(insts, mech, "ar_pen", obs_mode="raw", full_episode=True, exit_action=mech == "mask", **kw, **lat)


def rollout(model, env, idx: int) -> tuple[dict, list[int], float]:
    env.use_instance(idx)
    obs, _ = env.reset()
    done, t0 = False, time.perf_counter()
    masked_ppo = env.mechanism == "mask" and type(model).__name__ == "MaskablePPO"
    while not done:
        if masked_ppo:
            a, _ = model.predict(obs, deterministic=True, action_masks=env.action_masks())
        else:
            a, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = env.step(int(a))
    ms = (time.perf_counter() - t0) * 1e3
    alloc = [-1] * env.M
    for n, hs in enumerate(env.hosted):
        for k in hs:
            alloc[env.order[k]] = n
    return info, alloc, ms


def objective_value(obj: str, ar: float, d: float, ep) -> float:
    return ar if obj == "ar" else -d if obj == "lat" else LAT.j_value(ar, d, ep)


def gap(obj: str, exact: dict, ar: float, d: float, ep) -> float:
    """exact - policy on the objective, in its natural unit: AR in pp, latency as D in km (policy - exact), J."""
    if obj == "ar":
        return 100 * (exact["AR"] - ar)
    if obj == "lat":
        return d - exact["D_km"]
    return LAT.j_value(exact["AR"], exact["D_km"], ep) - LAT.j_value(ar, d, ep)


def ci(x: np.ndarray) -> tuple[float, float, float]:
    from scipy import stats
    if len(x) < 2:
        return (float(x.mean()) if len(x) else float("nan"),) * 3
    m = float(x.mean())
    h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
    return m, m - h, m + h


SETS = {"test": ("testset_v6.0.4", "test", "test"),      # --set: instance file, input-seed set, exact-solution csv prefix
        "val": ("valset_v6.1.0", "calib", "val")}        # val: exact solutions from src/scripts/latency_val_exact.py


def exact_rows(scen: str, n: int, which: str = "test") -> dict:
    """Exact solutions of the first n instances: AR-only / Latency-only = the per-instance J endpoints
    (results/j_endpoints/<set>_<scen>.jsonl), Combined = max J per instance (combined_<set>_<scen>.jsonl, if solved).
    {(i, scheme): {"AR", "D_km", "proven", "alloc" (None for the endpoints), "J" (Combined)}}"""
    seedset = SETS[which][1]
    ends = LAT.endpoints(scen, seedset)
    pe = LAT.ENDPOINT_DIR / f"{seedset}_{scen}.jsonl"
    proven = {r["instance"]: r["proven"] for r in map(json.loads, pe.read_text().splitlines()) if r}
    out = {}
    for i in range(min(n, len(ends))):
        if not np.isfinite(ends[i]).all():
            continue
        out[(i, "AR-only")] = {"AR": ends[i, 0], "D_km": ends[i, 1], "proven": proven[i], "alloc": None}
        out[(i, "Latency-only")] = {"AR": ends[i, 2], "D_km": ends[i, 3], "proven": proven[i], "alloc": None}
    pc = LAT.combined_path(seedset, scen)
    if pc.exists():
        for r in map(json.loads, pc.read_text().splitlines()):
            if r["instance"] < n:
                out[(r["instance"], "Combined")] = {"AR": r["AR"], "D_km": r["D_km"], "J": r["J"], "proven": r["proven"],
                                                    "alloc": r["alloc"]}
    return out


def evaluate(runs: dict, n: int, device: str, out: Path, which: str = "test", algo: str = "mask_ppo") -> None:
    rows, summ = [], []
    for scen, models in runs.items():
        test = json.loads((ROOT / "data" / SETS[which][0] / f"{scen}.json").read_text())[:n]
        ex = exact_rows(scen, n, which)
        ends = LAT.endpoints(scen, SETS[which][1])
        for obj, path in models.items():
            model = load_model(path, device, algo)
            env = policy_env(test, algo, path, objective=obj, lat_scen=scen, lat_set=SETS[which][1])
            rollout(model, env, 0)                                     # warm-up (lazy init, CUDA graphs)
            for i in range(len(test)):
                info, alloc, ms = rollout(model, env, i)
                e = ex[(i, LAT.SCHEME[obj])]
                done = info["valid_placed"] == env.M and not info["exited"]
                cap_v, priv_v = info["capacity_violations"] > 0, info["conflict_violations"] > 0
                viol = cap_v or priv_v
                ar, d = info["ar"], info["d_km"]
                rows.append({"algo": algo, "scenario": scen.upper(), "objective": obj, "scheme": LAT.SCHEME[obj], "instance": i,
                             "completed": done, "exited": info["exited"], "violated": viol,
                             "capacity_violated": cap_v, "privacy_violated": priv_v,
                             "AR": round(ar, 8) if done else "", "D_km": round(d, 8) if done else "",
                             "L_prop_us": round(d / V * 1e6, 6) if done else "",
                             "J": round(LAT.j_value(ar, d, ends[i]), 8) if done else "",
                             "value": round(objective_value(obj, ar, d, ends[i]), 8) if done else "",
                             "exact_AR": e["AR"], "exact_D_km": e["D_km"], "exact_J": round(LAT.j_value(e["AR"], e["D_km"], ends[i]), 8),
                             "exact_value": round(objective_value(obj, e["AR"], e["D_km"], ends[i]), 8), "exact_proven": e["proven"],
                             "gap": round(gap(obj, e, ar, d, ends[i]), 8) if done else "",
                             "same_as_exact": alloc == e["alloc"], "decision_ms": round(ms, 3), "alloc": json.dumps(alloc)})
            rs = [r for r in rows if r["scenario"] == scen.upper() and r["objective"] == obj]
            ok = [r for r in rs if r["completed"]]
            f = lambda k: np.array([float(r[k]) for r in ok])
            g = ci(f("gap")) if ok else (float("nan"),) * 3
            summ.append({"algo": algo, "scenario": scen.upper(), "objective": obj, "scheme": LAT.SCHEME[obj], "model": path, "n": len(rs),
                         "completion_pct": 100 * len(ok) / len(rs),
                         "violation_pct": 100 * np.mean([r["violated"] for r in rs]),
                         "capacity_violation_pct": 100 * np.mean([r["capacity_violated"] for r in rs]),
                         "privacy_violation_pct": 100 * np.mean([r["privacy_violated"] for r in rs]),
                         "exit_pct": 100 * np.mean([r["exited"] for r in rs]),
                         "n_completed": len(ok),
                         "AR_pct": 100 * f("AR").mean(), "exact_AR_pct": 100 * f("exact_AR").mean(),
                         "D_km": f("D_km").mean(), "exact_D_km": f("exact_D_km").mean(),
                         "L_prop_us": f("D_km").mean() / V * 1e6, "J": f("J").mean(), "exact_J": f("exact_J").mean(),
                         "gap_mean": g[0], "gap_ci_lo": g[1], "gap_ci_hi": g[2],
                         "same_as_exact_pct": 100 * np.mean([r["same_as_exact"] for r in ok]),
                         "exact_proven_pct": 100 * np.mean([r["exact_proven"] for r in rs]),
                         "decision_ms_mean": float(np.mean([r["decision_ms"] for r in rs])),
                         "decision_ms_p95": float(np.percentile([r["decision_ms"] for r in rs], 95))})
            s = summ[-1]
            print(f"[{scen}] {obj:5s} completed {s['completion_pct']:.2f}% EXIT {s['exit_pct']:.2f}% viol {s['violation_pct']:.2f}% | "
                  f"AR {s['AR_pct']:.2f}% (exact {s['exact_AR_pct']:.2f}) D {s['D_km']:.3f} km (exact {s['exact_D_km']:.3f}) "
                  f"J {s['J']:.3f} (exact {s['exact_J']:.3f}) | gap {s['gap_mean']:.4f} | {s['decision_ms_mean']:.1f} ms", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for name, rr in (("per_instance.csv", rows), ("summary.csv", summ)):
        with open(out / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
    unit = {"ar": "pp AR", "lat": "km D", "joint": "J"}
    md = ["| 场景 | 目标 | 完整部署 | 违规 | EXIT | AR (%) [精确] | 加权距离 km [精确] | 传播时延 µs | J [精确] | 差距 (精确 − 策略) [95% CI] | 决策 ms |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summ:
        md.append(f"| {s['scenario']} | {s['scheme']} | {s['completion_pct']:.2f}% | {s['violation_pct']:.2f}% | {s['exit_pct']:.2f}% | "
                  f"{s['AR_pct']:.2f} [{s['exact_AR_pct']:.2f}] | {s['D_km']:.3f} [{s['exact_D_km']:.3f}] | {s['L_prop_us']:.2f} | "
                  f"{s['J']:.3f} [{s['exact_J']:.3f}] | {s['gap_mean']:.3f} {unit[s['objective']]} [{s['gap_ci_lo']:.3f}, {s['gap_ci_hi']:.3f}] | "
                  f"{s['decision_ms_mean']:.1f} |")
    md += ["", "解质量（AR、距离、J、差距）只统计完整部署的实例，方括号内是同一批实例上同目标精确解的均值；完整部署、违规、EXIT 比例按全部实例计算。",
           "上传时延的完整值待定（S_m、B 未定），传播时延 = D / v。差距的单位：Utilization-only 为 AR 百分点，Latency-only 为加权距离 km（策略 − 精确），Combined 为 J。"]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


# ── request-shift diagnostic ─────────────────────────────────────────────────────────────────────────────────────
def diagnostic(runs: dict, device: str, out: Path, scen: str = "eq", idx: int = 0, algo: str = "mask_ppo") -> None:
    """Instance idx of the test set: capacities, conflicts and all coordinates fixed; two request distributions with the
    same total and the same per-service totals, (A) every request from the region nearest ECU a, (B) from the region
    nearest ECU b, a and b the two ECUs farthest apart. The exact solution of every scheme and every policy is
    computed under A and B."""
    import latency_ar_study as S
    inst = json.loads((ROOT / "data" / "testset_v6.0.4" / f"{scen}.json").read_text())[idx]
    c, e, conf = inst["ECUs"], inst["SVCs"], [list(s) for s in inst["conflict_sets"]]
    raise NotImplementedError("v8: latency no longer depends on request distributions; diagnostic retired")
    sim = LAT.simulate_inputs(len(c), len(e), LAT.input_seed(scen, "test", idx))
    d, q0 = sim["d"], sim["q"]
    exy = np.array(sim["ecu_xy"])
    dist = np.linalg.norm(exy[:, None] - exy[None], axis=2)
    a, b = map(int, np.unravel_index(dist.argmax(), dist.shape))
    ua, ub = int(d[:, a].argmin()), int(d[:, b].argmin())
    res = {"scenario": scen, "instance": idx, "ecu_a": a, "ecu_b": b, "region_a": ua, "region_b": ub,
           "ECUs": c, "SVCs": e, "conflict_sets": conf, "variants": {}}
    for name, u in (("A", ua), ("B", ub)):
        q = np.zeros_like(q0)
        q[u] = q0.sum(0)                                            # same per-service totals, all from region u
        W, _ = LAT.latency_coeffs(d, q)
        ev = lambda al: dict(S.evaluate(al, c, e, conf, W), alloc=al)
        mdl = S.Model(c, e, conf, W)
        xa, xl = S.solve_ar_only(mdl, ev), S.solve_latency_only(mdl, ev)
        ep = (xa["AR"], xa["D_km"], xl["AR"], xl["D_km"])            # this variant's own J endpoints
        exact = {"ar": xa, "lat": xl, "joint": S.solve_combined_j(mdl, ev, ep)}
        var = {"q_region": u, "exact": {}, "policy": {}}
        x = dict(inst, latency_inputs={"d": d.tolist(), "q": q.tolist()}, j_endpoints=ep)
        for obj, r in exact.items():
            var["exact"][obj] = {"alloc": r["alloc"], "AR": r["AR"], "D_km": r["D_km"], "proven": r["proven"],
                                 "on_ecu_a": sum(n == a for n in r["alloc"]), "on_ecu_b": sum(n == b for n in r["alloc"])}
        for obj, path in runs.get(scen, {}).items():
            env = policy_env([x], algo, path, objective=obj, lat_scen=scen, lat_set="test")
            info, alloc, _ = rollout(load_model(path, device, algo), env, 0)
            var["policy"][obj] = {"alloc": alloc, "completed": info["valid_placed"] == env.M and not info["exited"],
                                  "AR": info["ar"], "D_km": info["d_km"],
                                  "on_ecu_a": sum(n == a for n in alloc), "on_ecu_b": sum(n == b for n in alloc)}
        res["variants"][name] = var
    for side in ("exact", "policy"):
        for obj in res["variants"]["A"][side]:
            A, B = res["variants"]["A"][side][obj], res["variants"]["B"][side][obj]
            print(f"{side:6s} {obj:5s}  A: AR {A['AR']:.4f} D {A['D_km']:.3f} km, on a/b {A['on_ecu_a']}/{A['on_ecu_b']} | "
                  f"B: AR {B['AR']:.4f} D {B['D_km']:.3f} km, on a/b {B['on_ecu_a']}/{B['on_ecu_b']} | "
                  f"placement changed: {A['alloc'] != B['alloc']}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "diagnostic.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--set", default="test", choices=list(SETS), help="test (final) or val (validation, for step selection)")
    ap.add_argument("--out", default=str(ROOT / "results" / "latency_rl" / "eval"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--algo", default="mask_ppo", help="train.py algorithm the --runs models were trained with")
    ap.add_argument("--diagnostic", action="store_true")
    ap.add_argument("--diag-scen", default="eq")
    ap.add_argument("--diag-instance", type=int, default=0)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    runs = json.loads(Path(a.runs).read_text())
    if a.diagnostic:
        diagnostic(runs, a.device, Path(a.out), a.diag_scen, a.diag_instance, a.algo)
    else:
        evaluate(runs, a.n_test, a.device, Path(a.out), a.set, a.algo)


if __name__ == "__main__":
    main()
