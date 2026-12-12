#!/usr/bin/env python3
"""Full comparison of the v8.1 main line: every method on every objective, scenario and metric.

Methods: the exact solutions (ILP); PPO / Masking / Lagrangian / Repair PPO trained for the objective; greedy (nearest,
greedy_ar, greedy_j); heuristics (best-fit, random, FFD-PT, BFD-PT); TSP of Xu et al. 2020 (original / adapted objectives).
Every placement is judged by the same function (latency_ar_study.evaluate) on the same 5000 test instances.

    place  --scen S   per-instance placements of the policies and of the greedy rules -> <out>/place_<S>.json
    time              single process, one thread, the same first n instances for every method incl. the ILP -> <out>/time.json
    report            joins place_*, the Xu baselines (batch v81_baselines_xu) and time.json (if present) -> <out>/full.{json,md}

Settings: the config's `compare` section. Gap = mean over COMPLETED instances of the per-instance relative gap to the
objective's exact solution. gap_common compares a method with the reference method on the instances both completed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))
SCENS = ("lt", "eq", "gt")
OBJS = ("ar", "lat", "joint")
GREEDY = ("nearest_desc", "greedy_ar", "greedy_j", "bestfit", "random")     # services in the policies' order (demand descending)
FIELDS = ("placed", "cap", "priv", "ar", "d")


def models(cfg: dict) -> dict:
    """{(algo, objective, scen): (model path, test gap recorded by latency_ckpt_eval)} of the main line."""
    out = {}
    for src in cfg["policies"]:
        man = json.loads((ROOT / "logs" / src["batch"] / "manifest.json").read_text())
        for r in man["runs"]:
            if r["dir"] not in src["algos"] or r.get("status") != "done" or (src.get("variant") and r.get("variant") != src["variant"]):
                continue
            d = ROOT / "results" / man["results_space"] / r["scenario"] / r["dir"] / r["exp_id"]
            f = next(iter(sorted(d.glob(f"model_{r['exp_id']}_*"))))
            last = json.loads((d / "ckpt_eval_test.json").read_text())["steps"][-1]
            key = (r["dir"], src["objective"], r["scenario"])
            assert key not in out, key
            out[key] = (str(f.relative_to(ROOT)), last["gap"])
    want = {(a, o, s) for a in cfg["algos"] for o in OBJS for s in SCENS}
    if set(out) != want:
        raise SystemExit(f"policies missing {sorted(want - set(out))}, unexpected {sorted(set(out) - want)}")
    return out


def greedy_alloc(env, i: int, rule: str) -> list[int]:
    from joint_baselines import _pick
    rng = np.random.default_rng(i)
    env.use_instance(i)
    env.reset()
    while env.t < env.M:
        if rule == "greedy_ar":
            m = env.t
            cand = np.flatnonzero(env._feasible(m))
            k = len(env.legal_ecus)
            a = int(cand[int(np.argmax([(env.legal_ru + env.e[m] / env.c[n]) / (k + (n not in env.legal_ecus)) for n in cand]))]) if len(cand) else None
        else:
            a = _pick(env, "nearest" if rule == "nearest_desc" else rule, rng)
        if a is None:
            break
        env.step(a)
    alloc = [-1] * env.M
    for n, hs in enumerate(env.hosted):
        for k in hs:
            alloc[env.order[k]] = n
    return alloc


def setup(scen: str, w: float, n: int):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    torch.set_num_threads(1)
    from paper_rl import latency as LAT
    LAT.set_weight(w)
    return LAT, json.loads((ROOT / "data" / "testset_v6.0.4" / f"{scen}.json").read_text())[:n]


def greedy_env(insts, scen):
    from paper_rl.env import PlacementEnv
    return PlacementEnv(insts, "none", "ar_pen", obs_mode="raw", full_episode=True, objective="joint", lat_scen=scen, lat_set="test")


def place_chunk(job: tuple) -> tuple:
    key, path, scen, w, n, ids = job
    LAT, insts = setup(scen, w, n)
    import latency_rl_eval as E
    from latency_ar_study import evaluate
    if path:
        algo, obj = key.split(":")
        model = E.load_model(path, "cpu", algo)
        env = E.policy_env(insts, algo, path, objective=obj, lat_scen=scen, lat_set="test")
    else:
        env = greedy_env(insts, scen)
    rows = []
    for i in ids:
        alloc = E.rollout(model, env, i)[1] if path else greedy_alloc(env, i, key)
        x = insts[i]
        placed = all(a >= 0 for a in alloc)
        ev = evaluate(alloc, x["ECUs"], x["SVCs"], x["conflict_sets"], LAT.instance_latency(x, scen, "test", i)[0]) if placed else None
        ok = bool(ev and ev["feasible"])
        rows.append([int(placed), int(placed and not ev["capacity_ok"]), int(placed and not ev["privacy_ok"]),
                     float(ev["AR"]) if ok else None, float(ev["D_km"]) if ok else None])
    return key, ids[0], rows


def place(cfg: dict, scen: str) -> None:
    n, w, step = cfg["n"], cfg["w_ar"], 250
    jobs = {f"{a}:{o}": p for (a, o, s), (p, _) in models(cfg).items() if s == scen}
    jobs.update({g: None for g in GREEDY})
    tasks = [(k, p, scen, w, n, list(range(lo, min(lo + step, n)))) for k, p in jobs.items() for lo in range(0, n, step)]
    parts: dict = {}
    t0 = time.time()
    with ProcessPoolExecutor(cfg["workers"]) as pool:
        for c, (k, lo, rows) in enumerate(pool.map(place_chunk, tasks), 1):
            parts.setdefault(k, {})[lo] = rows
            if c % 40 == 0 or c == len(tasks):
                print(f"{scen}: {c}/{len(tasks)} chunks, {(time.time() - t0) / 60:.1f} min", flush=True)
    doc = {k: [r for lo in sorted(p) for r in p[lo]] for k, p in parts.items()}
    assert all(len(v) == n for v in doc.values())
    save(cfg, f"place_{scen}.json", dict(n=n, w_ar=w, fields=FIELDS, methods=doc))


def save(cfg: dict, name: str, doc: dict) -> None:
    out = ROOT / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / (name + ".tmp")
    tmp.write_text(json.dumps(doc))
    tmp.replace(out / name)


def timing(cfg: dict) -> None:
    import latency_ar_study as S
    from paper_rl.baselines import METHODS
    n, out = cfg["n_time"], {}
    pol = models(cfg)
    for scen in SCENS:
        LAT, insts = setup(scen, cfg["w_ar"], n)
        import latency_rl_eval as E
        ends = LAT.endpoints(scen, "test")
        Ws = [LAT.instance_latency(x, scen, "test", i)[0] for i, x in enumerate(insts)]

        def clock(fn) -> dict:
            fn(0)                                                  # warm-up
            ts = []
            for i in range(n):
                t0 = time.perf_counter()
                fn(i)
                ts.append(1e3 * (time.perf_counter() - t0))
            return dict(mean_ms=float(np.mean(ts)), median_ms=float(np.median(ts)), p95_ms=float(np.percentile(ts, 95)))
        res = {}
        env = greedy_env(insts, scen)
        for g in GREEDY:
            res[g] = clock(lambda i: greedy_alloc(env, i, g))
        for name, f in METHODS.items():
            kw = (lambda i: {"seed": i}) if name.startswith("tsp") else (lambda i: {})
            res[name] = clock(lambda i: f(insts[i]["ECUs"], insts[i]["SVCs"], [list(s) for s in insts[i]["conflict_sets"]], Ws[i], **kw(i)))
        for (a, o, s), (p, _) in pol.items():
            if s == scen:
                model, penv = E.load_model(p, "cpu", a), E.policy_env(insts, a, p, objective=o, lat_scen=scen, lat_set="test")
                res[f"{a}:{o}"] = clock(lambda i: E.rollout(model, penv, i))

        def ilp(obj: str):
            def run(i):
                x = insts[i]
                c, e, cf = x["ECUs"], x["SVCs"], [list(s) for s in x["conflict_sets"]]
                ev = lambda al: dict(S.evaluate(al, c, e, cf, Ws[i]), alloc=al)
                m = S.Model(c, e, cf, Ws[i])
                return S.solve_ar_only(m, ev) if obj == "ar" else S.solve_latency_only(m, ev) if obj == "lat" else S.solve_combined_j(m, ev, ends[i])
            return run
        for o in OBJS:
            res[f"ilp:{o}"] = clock(ilp(o))
        out[scen] = res
        print(scen, {k: round(v["mean_ms"], 2) for k, v in res.items()}, flush=True)
    save(cfg, "time.json", dict(n=n, load1=os.getloadavg()[0], generated_at=time.strftime("%Y-%m-%d %H:%M:%S"), scenarios=out))


NAMES = {"ilp": ("精确解", "ILP"), "mask_ppo": ("RL", "Masking PPO"), "ppo": ("RL", "PPO（惩罚式）"), "lagrange_ppo": ("RL", "Lagrangian PPO"),
         "repair_ppo": ("RL", "Repair PPO"), "nearest": ("贪心", "最近可行 ECU（Xu）"), "nearest_desc": ("贪心", "最近可行 ECU（需求降序）"),
         "greedy_ar": ("贪心", "贪心 AR"), "greedy_j": ("贪心", "贪心 J"), "bestfit": ("启发式", "best-fit（e/c）"), "bfd_pt": ("启发式", "BFD-PT"),
         "ffd_pt": ("启发式", "FFD-PT"), "random": ("启发式", "随机可行"), "tsp_ar_al": ("TSP", "TSP 原目标"), "tsp_ar_d": ("TSP", "TSP 适配（AR、D）")}


def report(cfg: dict) -> None:
    import csv
    from paper_rl import latency as LAT
    import latency_rl_eval as E
    LAT.set_weight(cfg["w_ar"])
    out, n = ROOT / cfg["out"], cfg["n"]
    f = lambda v: np.nan if v in (None, "") else float(v)
    data, exact, gaps = {}, {}, {}
    for s in SCENS:
        doc = json.loads((out / f"place_{s}.json").read_text())
        assert doc["n"] == n and doc["w_ar"] == cfg["w_ar"]
        for k, rows in doc["methods"].items():
            data[k, s] = np.array([[f(v) for v in r] for r in rows])
        xu: dict = {}
        with open(ROOT / cfg["xu"].format(scen=s) / "per_instance.csv", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                xu.setdefault(r["method"], {})[int(r["instance"])] = [r["all_placed"] == "True", r["cap_violated"] == "True",
                                                                     r["priv_violated"] == "True", f(r["AR"]), f(r["D_km"])]
        for k, rows in xu.items():
            assert sorted(rows) == list(range(n)), (k, s, len(rows))
            data[k, s] = np.array([rows[i] for i in range(n)], dtype=float)
        ex = E.exact_rows(s, n)
        exact[s] = {o: np.array([[ex[(i, LAT.SCHEME[o])]["AR"], ex[(i, LAT.SCHEME[o])]["D_km"]] for i in range(n)]) for o in OBJS}
        for o in OBJS:
            data[f"ilp:{o}", s] = np.column_stack([np.ones(n), np.zeros((n, 2)), exact[s][o]])
    J = lambda ar, d: LAT.J_W_AR * ar + (1 - LAT.J_W_AR) * (1 - d / LAT.D_REF_KM)

    def gap(a: np.ndarray, s: str, o: str) -> np.ndarray:
        x = exact[s][o]
        if o == "ar":
            return (x[:, 0] - a[:, 3]) / x[:, 0]
        if o == "lat":
            return (a[:, 4] - x[:, 1]) / x[:, 1]
        jx = J(x[:, 0], x[:, 1])
        return (jx - J(a[:, 3], a[:, 4])) / jx
    t = json.loads((out / "time.json").read_text()) if (out / "time.json").exists() else None
    tables, worst = {}, 0.0
    pol = models(cfg)
    for o in OBJS:
        keys = [f"ilp:{o}"] + [f"{a}:{o}" for a in cfg["algos"]] + sorted({k for k, _ in data if ":" not in k}, key=list(NAMES).index)
        ref = {s: gap(data[f"{cfg['reference']}:{o}", s], s, o) for s in SCENS}
        rows = []
        for k in keys:
            per = {}
            for s in SCENS:
                a = data[k, s]
                g, both = gap(a, s, o), None
                ok = ~np.isnan(g)
                both = ok & ~np.isnan(ref[s])
                per[s] = dict(gap=float(g[ok].mean()), completion=float(ok.mean()), priv=float(a[:, 2].mean()), cap=float(a[:, 1].mean()),
                              unplaced=float(1 - a[:, 0].mean()), pass_rate=float((g[ok] <= 0.05).sum() / n), n_common=int(both.sum()),
                              gap_common=float(g[both].mean()), ref_gap_common=float(ref[s][both].mean()),
                              ar=float(np.nanmean(a[:, 3])), d_km=float(np.nanmean(a[:, 4])),
                              **{f"gap_{q}": float(np.nanmean(gap(a, s, q))) for q in OBJS},
                              ms=t["scenarios"][s][k]["mean_ms"] if t else None)
                algo = k.split(":")[0]
                if (algo, o, s) in pol:
                    worst = max(worst, abs(per[s]["gap"] - pol[algo, o, s][1]))
            mean = {q: None if per["lt"][q] is None else float(np.mean([per[s][q] for s in SCENS])) for q in per["lt"]}
            rows.append(dict(key=k, group=NAMES[k.split(":")[0]][0], name=NAMES[k.split(":")[0]][1], per=per, mean=mean))
        tables[o] = rows
    (out / "full.json").write_text(json.dumps(dict(n=n, w_ar=cfg["w_ar"], reference=cfg["reference"], check_max_diff=worst, time=t and {
        k: t[k] for k in ("n", "load1", "generated_at")}, tables=tables), ensure_ascii=False, indent=1))
    p = lambda v: f"{100 * v:.2f}%"
    L = ["# v8.1 主线全面对比", "", f"test 集每场景 {n} 个实例；J = {cfg['w_ar']:g}·AR + {1 - cfg['w_ar']:g}·(1 − D/40)。gap 只算完成的实例，相对同目标 ILP 精确解。",
         f"「同批对比」= 该方法与 {NAMES[cfg['reference']][1]} 都完成的实例上，该方法的 gap / {NAMES[cfg['reference']][1]} 的 gap。",
         f"复核：策略的 gap 与训练批次的 test 评估最多相差 {100 * worst:.4f} 个百分点。", ""]
    for o, title in zip(OBJS, ("AR-only", "Latency-only", f"Joint J（w_ar = {cfg['w_ar']:g}）")):
        L += [f"## {title}", "", "| 类别 | 方法 | gap LT | gap EQ | gap GT | **gap 均值** | 隐私违约 LT / 均值 | 容量违约 LT / 均值 | 完成率 LT / 均值 | 同批对比（均值） | AR gap | 时延 gap | J gap | 单实例 ms |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in tables[o]:
            a, m = r["per"], r["mean"]
            L.append(f"| {r['group']} | {r['name']} | {p(a['lt']['gap'])} | {p(a['eq']['gap'])} | {p(a['gt']['gap'])} | **{p(m['gap'])}** | "
                     f"{p(a['lt']['priv'])} / {p(m['priv'])} | {p(a['lt']['cap'])} / {p(m['cap'])} | {p(a['lt']['completion'])} / {p(m['completion'])} | "
                     f"{p(m['gap_common'])} / {p(m['ref_gap_common'])} | {p(m['gap_ar'])} | {p(m['gap_lat'])} | {p(m['gap_joint'])} | "
                     f"{'待测' if m['ms'] is None else format(m['ms'], '.1f')} |")
        L.append("")
    (out / "full.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L), flush=True)
    if worst > cfg["check_tol"]:
        raise SystemExit(f"policy gaps differ from the batches' test evaluation by {worst:.6f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["place", "time", "report"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--scen", choices=SCENS)
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / a.config).read_text(encoding="utf-8"))["compare"]
    {"place": lambda: place(cfg, a.scen), "time": lambda: timing(cfg), "report": lambda: report(cfg)}[a.step]()


if __name__ == "__main__":
    main()
