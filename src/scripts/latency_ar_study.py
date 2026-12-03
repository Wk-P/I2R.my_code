#!/usr/bin/env python3
"""Supplementary simulation: resource utilisation (AR) vs. one-way request latency in service placement.

Three placements of the same instances, differing only in the objective (constraints C1-C5 of the thesis, Ch. 3):

    AR-only       max AR;              ties -> lowest latency
    Latency-only  max -L;              ties -> highest AR
    Combined      max AR_norm - L_norm (equal weights, scales fixed on calibration instances)

Instances: the existing ones (ECU capacities, service demands, privacy conflict sets). Independent test instances =
data/testset_v6.0.4/<scen>.json (ids 0..n-1); calibration instances (normalisation scales) = data/valset_v6.1.0,
disjoint from the test set. Added simulation inputs, synthetic and seeded per instance (simulate_inputs):
client-region and ECU coordinates, the request matrix q[u][m].

Latency model. One-way upload latency of one request of service m from region u to ECU n:
    ell_unm = d_un / v + S_m / B
(transmission from the first bit sent until the ECU has received the request; connection already established).
Request-weighted mean latency of a placement x:
    L = sum_u sum_m q_um ell_{u, n(m), m} / Q = D / v + T,   D = sum_um q_um d_{u,n(m)} / Q,   T = sum_m Q_m S_m / (Q B)
D is the request-weighted mean distance; T does not depend on the placement (every service is placed exactly once),
so all three objectives and all paired differences depend on D only. S_m and B are not given yet: L_prop = D / v is
reported, the full L needs --size-kb / --rate-mbps.

Exact solution. With the number of active ECUs fixed to k (sum_n y_n = k, active <=> hosts a service), AR = F(x)/k
is linear, so every objective -- and every lexicographic tie-break -- is a MILP per k; the best over the feasible k
is the optimum. Each MILP is built with PuLP and solved by HiGHS (scipy.optimize.milp, MIP gap 0); a result is marked proven_optimal only if every one of its
sub-problems ended Optimal or proven Infeasible.

    .venv\\Scripts\\python.exe src\\scripts\\latency_ar_study.py --n-test 1000 --n-calib 200
    .venv\\Scripts\\python.exe src\\scripts\\latency_ar_study.py --selftest     # brute-force check on tiny instances
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import platform
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pulp
import scipy

ROOT = Path(__file__).resolve().parent.parent.parent
SCENARIOS = ("eq", "gt", "lt")
SCEN_INDEX = {"lt": 0, "eq": 1, "gt": 2}              # order of the existing instance generators (seed offsets)
TEST_FILE = ROOT / "data" / "testset_v6.0.4" / "{scen}.json"
CALIB_FILE = ROOT / "data" / "valset_v6.1.0" / "{scen}.json"
SCHEMES = ("AR-only", "Latency-only", "Combined")

# ── simulation parameters (self-chosen; written to config.json and the report) ──────────────────────────────────
SIM = {
    "area_km": 20.0,                # square service area, side length (km): a metropolitan region
    "regions": 10,                  # client regions U
    "v_km_per_s": 2.0e5,            # propagation speed in optical fibre, ~2/3 c (km/s): 1 km = 5 us
    "requests_per_instance": 10_000,  # expected total requests per instance (one observation window)
    "zipf_s": 0.8,                  # service popularity ~ rank^-s, random rank order per instance
    "region_weight_sigma": 0.5,     # region activity ~ LogNormal(0, sigma)
    "affinity_sigma": 0.75,         # region-service affinity ~ LogNormal(0, sigma): different mixes per region
    "seed_base": 1_200_000_000,     # input seed = base + set * 100_000_000 + scenario * 10_000_000 + instance id
    "set_offset": {"test": 0, "calib": 1},
}
TOL_AR = 1e-6                       # tie-break tolerance on F (sum of utilisations) when holding AR at its optimum
TOL_D = 1e-6                        # tie-break tolerance on D (km) when holding latency at its optimum
TIME_LIMIT_S = 300.0                 # per MILP; a sub-problem stopped by it makes the result "not proven optimal"


# ── inputs ────────────────────────────────────────────────────────────────────────────────────────────────────
def input_seed(scen: str, which: str, idx: int) -> int:
    return SIM["seed_base"] + SIM["set_offset"][which] * 100_000_000 + SCEN_INDEX[scen] * 10_000_000 + idx


def simulate_inputs(N: int, M: int, seed: int) -> dict:
    """Coordinates (km) of U client regions and N ECUs, uniform in the square; Euclidean distance d[u][n] as the
    equivalent link length; Poisson request counts q[u][m] with mean Lambda * w_u * p_m * a_um (normalised)."""
    rng = np.random.default_rng(seed)
    U, A = SIM["regions"], SIM["area_km"]
    reg = rng.uniform(0, A, size=(U, 2))
    ecu = rng.uniform(0, A, size=(N, 2))
    d = np.linalg.norm(reg[:, None, :] - ecu[None, :, :], axis=2)
    pop = (1.0 + rng.permutation(M)) ** -SIM["zipf_s"]
    w = rng.lognormal(0.0, SIM["region_weight_sigma"], size=U)
    aff = rng.lognormal(0.0, SIM["affinity_sigma"], size=(U, M))
    lam = w[:, None] * pop[None, :] * aff
    lam *= SIM["requests_per_instance"] / lam.sum()
    q = rng.poisson(lam)
    return {"region_xy": reg.round(4).tolist(), "ecu_xy": ecu.round(4).tolist(), "d": d, "q": q}


def latency_coeffs(d: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, int]:
    """W[m][n] = sum_u q_um d_un / Q, so that D(x) = sum_mn W[m][n] x_mn (km)."""
    Q = int(q.sum())
    return (q.T @ d) / Q, Q


# ── evaluation of a placement (independent of the MILP) ──────────────────────────────────────────────────────────
def evaluate(alloc: list[int], c, e, conflicts, W) -> dict:
    """alloc[m] = ECU of service m. Checks every constraint and recomputes AR, D from the placement itself."""
    N, M = len(c), len(e)
    load = [0] * N
    hosts: dict[int, list[int]] = {}
    for m, n in enumerate(alloc):
        load[n] += e[m]
        hosts.setdefault(n, []).append(m)
    once = len(alloc) == M and all(0 <= n < N for n in alloc)
    cap_ok = all(load[n] <= c[n] for n in range(N))
    priv_ok = all(len(set(cs) & set(svcs)) <= 1 for cs in conflicts for svcs in hosts.values())
    F = sum(e[m] / c[n] for m, n in enumerate(alloc))
    k = len(hosts)
    D = float(sum(W[m][n] for m, n in enumerate(alloc)))
    return {"feasible": once and cap_ok and priv_ok, "once": once, "capacity_ok": cap_ok, "privacy_ok": priv_ok,
            "k": k, "F": F, "AR": F / k, "D_km": D}


# ── MILP per number of active ECUs ───────────────────────────────────────────────────────────────────────────────
class Model:
    def __init__(self, c, e, conflicts, W):
        self.c, self.e, self.conf, self.W = c, e, conflicts, W
        self.N, self.M = len(c), len(e)
        self.statuses: list[str] = []
        self.raw: list = []

    def k_range(self) -> range:
        """k from the smallest number of ECUs whose capacity can hold all demand to min(N, M)."""
        need, caps, k = sum(self.e), sorted(self.c, reverse=True), 0
        while k < self.N and sum(caps[:k]) < need:
            k += 1
        return range(max(1, k), min(self.N, self.M) + 1)

    def solve(self, sense, objective, k: int | None = None, extra=()) -> list[int] | None:
        """objective(x) -> linear expression; extra: [(x) -> constraint]. Returns the placement or None (infeasible)."""
        N, M, c, e = self.N, self.M, self.c, self.e
        prob = pulp.LpProblem("placement", sense)
        x = pulp.LpVariable.dicts("x", (range(M), range(N)), cat="Binary")
        y = pulp.LpVariable.dicts("y", range(N), cat="Binary")
        prob += objective(x)
        for m in range(M):                                                       # C1
            prob += pulp.lpSum(x[m][n] for n in range(N)) == 1
        for n in range(N):
            prob += pulp.lpSum(e[m] * x[m][n] for m in range(M)) <= c[n] * y[n]   # C2
            for m in range(M):
                prob += x[m][n] <= y[n]                                          # C3
            prob += y[n] <= pulp.lpSum(x[m][n] for m in range(M))                # active <=> hosts a service
            for cs in self.conf:                                                 # C4
                if len(cs) >= 2:
                    prob += pulp.lpSum(x[m][n] for m in cs) <= 1
        if k is not None:
            prob += pulp.lpSum(y[n] for n in range(N)) == k
        for f in extra:
            prob += f(x)
        st, sol = _highs(prob)
        self.raw.append(st)
        self.statuses.append(st)
        if st not in ("Optimal", "Feasible"):
            return None
        return [next(n for n in range(N) if sol[x[m][n].name] > 0.5) for m in range(M)]

    def F(self, x):
        return pulp.lpSum(self.e[m] / self.c[n] * x[m][n] for m in range(self.M) for n in range(self.N))

    def D(self, x):
        return pulp.lpSum(float(self.W[m][n]) * x[m][n] for m in range(self.M) for n in range(self.N))


def _highs(prob: pulp.LpProblem) -> tuple[str, dict]:
    """Solve a pure-binary PuLP model with HiGHS (scipy.optimize.milp), relative and absolute MIP gap 0.

    Not CBC: the CBC 2.10.3 binary bundled with PuLP hangs in its root cut loop on some of these models, idle and
    past its own time limit. Returns (status, {variable name: value}); status Optimal (proven), Feasible (time limit
    with an incumbent), Infeasible (proven) or NoSolution."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix
    vs = prob.variables()
    col = {v.name: j for j, v in enumerate(vs)}
    sign = -1.0 if prob.sense == pulp.LpMaximize else 1.0
    cost = np.zeros(len(vs))
    for v, a in prob.objective.items():
        cost[col[v.name]] = sign * a
    rows, cols, vals, lo, hi = [], [], [], [], []
    for i, con in enumerate(prob.constraints.values()):
        for v, a in con.items():
            rows.append(i); cols.append(col[v.name]); vals.append(a)
        rhs = -con.constant
        lo.append(rhs if con.sense in (pulp.LpConstraintEQ, pulp.LpConstraintGE) else -np.inf)
        hi.append(rhs if con.sense in (pulp.LpConstraintEQ, pulp.LpConstraintLE) else np.inf)
    A = csr_matrix((vals, (rows, cols)), shape=(len(lo), len(vs)))
    res = milp(cost, integrality=np.ones(len(vs)), bounds=Bounds(0, 1),
               constraints=LinearConstraint(A, lo, hi),
               options={"time_limit": TIME_LIMIT_S, "mip_rel_gap": 0.0, "disp": False})
    # scipy milp status: 0 optimal, 1 time/iteration limit, 2 infeasible, 3 unbounded, 4 other
    if res.status == 2:
        return "Infeasible", {}
    if res.x is None:
        return "NoSolution", {}
    return ("Optimal" if res.status == 0 else "Feasible"), {v.name: res.x[j] for j, v in enumerate(vs)}


def _proven(statuses: list[str]) -> bool:
    return all(s in ("Optimal", "Infeasible") for s in statuses)


def solve_ar_only(mdl: Model, ev) -> dict:
    """max AR = max_k max F/k; ties (every k reaching AR*) -> min D with F >= F*_k - TOL_AR."""
    mdl.statuses = []
    best_k = {}
    for k in mdl.k_range():
        a = mdl.solve(pulp.LpMaximize, mdl.F, k)
        if a is not None:
            best_k[k] = ev(a)["F"]
    ar_star = max(F / k for k, F in best_k.items())
    cands = []
    for k, F in best_k.items():
        if F / k >= ar_star - TOL_AR:
            a = mdl.solve(pulp.LpMinimize, mdl.D, k, [lambda x, F=F: mdl.F(x) >= F - TOL_AR])
            if a is not None:
                cands.append(ev(a))
    r = min(cands, key=lambda s: (s["D_km"], -s["AR"]))
    return dict(r, ar_opt=ar_star, proven=_proven(mdl.statuses), n_milp=len(mdl.statuses))


def solve_latency_only(mdl: Model, ev) -> dict:
    """min D (k free); ties -> for every k, max F subject to D <= D* + TOL_D; the highest AR wins."""
    mdl.statuses = []
    a = mdl.solve(pulp.LpMinimize, mdl.D)
    d_star = ev(a)["D_km"]
    cands = []
    for k in mdl.k_range():
        b = mdl.solve(pulp.LpMaximize, mdl.F, k, [lambda x: mdl.D(x) <= d_star + TOL_D])
        if b is not None:
            cands.append(ev(b))
    cands = cands or [ev(a)]
    r = max(cands, key=lambda s: (s["AR"], -s["D_km"]))
    return dict(r, d_opt=d_star, proven=_proven(mdl.statuses), n_milp=len(mdl.statuses))


def solve_combined(mdl: Model, ev, scale: dict) -> dict:
    """max J = (AR - AR_lo)/s_AR - (D - D_lo)/s_D: for every k, max F/(k s_AR) - D/s_D; the best J wins."""
    mdl.statuses = []
    cands = []
    for k in mdl.k_range():
        a = mdl.solve(pulp.LpMaximize, lambda x, k=k: mdl.F(x) * (1.0 / (k * scale["s_ar"])) - mdl.D(x) * (1.0 / scale["s_d"]), k)
        if a is not None:
            cands.append(ev(a))
    r = max(cands, key=lambda s: (score(s["AR"], s["D_km"], scale), s["AR"]))
    return dict(r, proven=_proven(mdl.statuses), n_milp=len(mdl.statuses))


def score(ar: float, d_km: float, scale: dict) -> float:
    return (ar - scale["ar_lo"]) / scale["s_ar"] - (d_km - scale["d_lo"]) / scale["s_d"]


# ── one instance ─────────────────────────────────────────────────────────────────────────────────────────────────
def run_instance(job: tuple) -> dict:
    scen, which, idx, inst, scale, schemes = job
    c, e, conf = inst["ECUs"], inst["SVCs"], [list(s) for s in inst["conflict_sets"]]
    seed = input_seed(scen, which, idx)
    sim = simulate_inputs(len(c), len(e), seed)
    W, Q = latency_coeffs(sim["d"], sim["q"])
    ev = lambda a: dict(evaluate(a, c, e, conf, W), alloc=a)
    mdl = Model(c, e, conf, W)
    t0 = time.time()
    out = {"scenario": scen, "set": which, "instance": idx, "input_seed": seed, "N": len(c), "M": len(e),
           "U": SIM["regions"], "Q": Q, "ar_star_dataset": inst.get("ar_star"), "schemes": {}}
    if "AR-only" in schemes:
        out["schemes"]["AR-only"] = solve_ar_only(mdl, ev)
    if "Latency-only" in schemes:
        out["schemes"]["Latency-only"] = solve_latency_only(mdl, ev)
    if "Combined" in schemes:
        out["schemes"]["Combined"] = solve_combined(mdl, ev, scale)
    out["seconds"] = round(time.time() - t0, 2)
    return out


# ── calibration of the normalisation scales ─────────────────────────────────────────────────────────────────────
def calibrate(rows: list[dict]) -> dict:
    """Per scenario, from the calibration instances: s_AR = median AR span (AR-only AR - Latency-only AR),
    s_D = median D span (AR-only D - Latency-only D); reference points AR_lo, D_lo = medians of the Latency-only
    AR and D. Zero span: the mean of the spans; if that is also 0, s = 1 (the term then cannot trade off)."""
    ar_span = np.array([r["schemes"]["AR-only"]["AR"] - r["schemes"]["Latency-only"]["AR"] for r in rows])
    d_span = np.array([r["schemes"]["AR-only"]["D_km"] - r["schemes"]["Latency-only"]["D_km"] for r in rows])
    note = []

    def pick(span, name):
        s = float(np.median(span))
        if s <= 1e-12:
            s = float(np.mean(span))
            note.append(f"{name}: median span 0, mean used")
            if s <= 1e-12:
                s = 1.0
                note.append(f"{name}: all spans 0, scale 1")
        return s

    return {"s_ar": pick(ar_span, "AR"), "s_d": pick(d_span, "D"),
            "ar_lo": float(np.median([r["schemes"]["Latency-only"]["AR"] for r in rows])),
            "d_lo": float(np.median([r["schemes"]["Latency-only"]["D_km"] for r in rows])),
            "n": len(rows), "ar_span_mean": float(ar_span.mean()), "d_span_mean": float(d_span.mean()),
            "ar_span_zero_frac": float((ar_span <= 1e-12).mean()), "d_span_zero_frac": float((d_span <= 1e-12).mean()),
            "notes": note}


# ── tiny brute-force check ───────────────────────────────────────────────────────────────────────────────────────
def selftest(n_inst: int = 40) -> None:
    """Exhaustive enumeration on tiny instances (N=4, M=6: 4096 placements) vs. the MILP of every scheme, plus a
    hand-checkable 2x2 example."""
    # hand example: ECUs c=(100, 50) at x=0 and x=10 km; services e=(40, 30), no conflict; one region at x=0 asking
    # 300 requests of service 0 and 100 of service 1. Placing both on ECU 0: AR = 0.7, D = 0 km.
    # Service 1 on ECU 1: AR = (0.4 + 0.6)/2 = 0.5, D = 100*10/400 = 2.5 km -> L_prop = 12.5 us.
    W, Q = latency_coeffs(np.array([[0.0, 10.0]]), np.array([[300, 100]]))
    r = evaluate([0, 1], [100, 50], [40, 30], [], W)
    assert Q == 400 and abs(r["AR"] - 0.5) < 1e-12 and abs(r["D_km"] - 2.5) < 1e-12, r
    assert abs(r["D_km"] / SIM["v_km_per_s"] * 1e6 - 12.5) < 1e-9
    r = evaluate([0, 0], [100, 50], [40, 30], [], W)
    assert abs(r["AR"] - 0.7) < 1e-12 and r["D_km"] == 0.0
    assert not evaluate([0, 0], [100, 50], [40, 30], [[0, 1]], W)["feasible"]      # privacy conflict
    assert not evaluate([1, 1], [100, 50], [40, 30], [], W)["feasible"]            # capacity
    print("hand example: AR 0.5 / 0.7, D 2.5 km = 12.5 us, constraint checks  OK")

    rng = np.random.default_rng(7)
    bad, checked = 0, 0
    for t in range(n_inst):
        N, M = 4, 6
        c = [int(v) for v in rng.choice(np.arange(50, 200, 5), N)]
        e = [int(v) for v in rng.choice(np.arange(10, 100, 5), M)]
        conf = [sorted(set(int(v) for v in rng.choice(M, 2, replace=False))) for _ in range(3)]
        sim = simulate_inputs(N, M, 10_000 + t)
        W, _ = latency_coeffs(sim["d"], sim["q"])
        allp = [evaluate(list(a), c, e, conf, W) for a in itertools.product(range(N), repeat=M)]
        feas = [p for p in allp if p["feasible"]]
        if not feas:
            continue
        checked += 1
        scale = {"s_ar": 0.05, "s_d": 1.0, "ar_lo": 0.7, "d_lo": 5.0}
        ar_bf = max(p["AR"] for p in feas)
        ar_bf_d = min(p["D_km"] for p in feas if p["AR"] >= ar_bf - 1e-9)
        d_bf = min(p["D_km"] for p in feas)
        d_bf_ar = max(p["AR"] for p in feas if p["D_km"] <= d_bf + 1e-9)
        j_bf = max(score(p["AR"], p["D_km"], scale) for p in feas)
        ev = lambda a: dict(evaluate(a, c, e, conf, W), alloc=a)
        mdl = Model(c, e, conf, W)
        a, l, cb = solve_ar_only(mdl, ev), solve_latency_only(mdl, ev), solve_combined(mdl, ev, scale)
        ok = (abs(a["AR"] - ar_bf) < 1e-7 and abs(a["D_km"] - ar_bf_d) < 1e-5 and abs(l["D_km"] - d_bf) < 1e-5
              and abs(l["AR"] - d_bf_ar) < 1e-7 and abs(score(cb["AR"], cb["D_km"], scale) - j_bf) < 1e-5
              and a["feasible"] and l["feasible"] and cb["feasible"] and a["proven"] and l["proven"] and cb["proven"])
        if not ok:
            bad += 1
            print("MISMATCH", t, a, l, cb, ar_bf, ar_bf_d, d_bf, d_bf_ar, j_bf)
    print(f"brute force: {checked} feasible tiny instances, {bad} mismatches")
    if bad:
        sys.exit(1)


# ── main ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def load(path_tpl: Path, scen: str, n: int) -> list[dict]:
    data = json.loads(Path(str(path_tpl).format(scen=scen)).read_text(encoding="utf-8"))
    data = data["instances"] if isinstance(data, dict) else data
    return data[:n]


def flat_rows(results: list[dict], scale: dict, v: float, tx_us) -> list[dict]:
    rows = []
    for r in results:
        for s, x in r["schemes"].items():
            lp = x["D_km"] / v * 1e6
            rows.append({"scenario": r["scenario"], "set": r["set"], "instance": r["instance"], "input_seed": r["input_seed"],
                         "N": r["N"], "M": r["M"], "U": r["U"], "Q": r["Q"], "scheme": s, "active_ecus": x["k"],
                         "AR": round(x["AR"], 8), "D_km": round(x["D_km"], 8), "L_prop_us": round(lp, 6),
                         "L_full_ms": "" if tx_us is None else round((lp + tx_us[(r["scenario"], r["instance"])]) / 1000, 6),
                         "J": round(score(x["AR"], x["D_km"], scale), 8), "proven_optimal": x["proven"], "n_milp": x["n_milp"],
                         "feasible": x["feasible"], "once": x["once"], "capacity_ok": x["capacity_ok"],
                         "privacy_ok": x["privacy_ok"], "ar_star_dataset": r["ar_star_dataset"],
                         "alloc": json.dumps(x["alloc"])})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scen", default="eq,gt,lt")
    ap.add_argument("--n-test", type=int, default=1000, help="test instances: ids 0..n-1 of testset_v6.0.4")
    ap.add_argument("--n-calib", type=int, default=200, help="calibration instances: ids 0..n-1 of valset_v6.1.0")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--out", default=str(ROOT / "results" / "latency_ar_study"))
    ap.add_argument("--size-kb", type=float, default=None, help="request size S_m (kB, same for all m) once given")
    ap.add_argument("--rate-mbps", type=float, default=None, help="uniform sending rate B (Mbit/s) once given")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    v = SIM["v_km_per_s"]
    cfg = {"sim": SIM, "tol_ar": TOL_AR, "tol_d_km": TOL_D, "n_test": a.n_test, "n_calib": a.n_calib,
           "test_file": "data/testset_v6.0.4/{scen}.json", "calib_file": "data/valset_v6.1.0/{scen}.json",
           "size_kb": a.size_kb, "rate_mbps": a.rate_mbps, "solver": f"HiGHS via scipy {scipy.__version__} (model built with PuLP {pulp.__version__}), MIP gap 0, time limit {TIME_LIMIT_S} s per MILP",
           "python": platform.python_version(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    scales = {}
    with Pool(a.workers) as pool:
        for scen in a.scen.split(","):
            t0 = time.time()
            cal = pool.map(run_instance, [(scen, "calib", i, x, None, ("AR-only", "Latency-only"))
                                          for i, x in enumerate(load(CALIB_FILE, scen, a.n_calib))], chunksize=2)
            scale = calibrate(cal)
            scales[scen] = scale
            print(f"[{scen}] calibration on {len(cal)} instances ({time.time() - t0:.0f} s): {scale}", flush=True)
            t0 = time.time()
            res = pool.map(run_instance, [(scen, "test", i, x, scale, SCHEMES)
                                          for i, x in enumerate(load(TEST_FILE, scen, a.n_test))], chunksize=2)
            print(f"[{scen}] {len(res)} test instances ({time.time() - t0:.0f} s)", flush=True)
            tx = None
            if a.size_kb is not None and a.rate_mbps is not None:     # S_m / B, same for every m: T = S / B per request
                t_us = a.size_kb * 8e3 / (a.rate_mbps * 1e6) * 1e6
                tx = {(scen, r["instance"]): t_us for r in res}
            for name, rows in (("calibration", flat_rows(cal, scale, v, None)), ("test", flat_rows(res, scale, v, tx))):
                with open(out / f"{name}_{scen}.csv", "w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
            (out / f"inputs_{scen}.json").write_text(json.dumps(
                [{"instance": i, "input_seed": input_seed(scen, "test", i),
                  **{k: v_ for k, v_ in simulate_inputs(len(x["ECUs"]), len(x["SVCs"]), input_seed(scen, "test", i)).items()
                     if k in ("region_xy", "ecu_xy")},
                  "q": simulate_inputs(len(x["ECUs"]), len(x["SVCs"]), input_seed(scen, "test", i))["q"].tolist()}
                 for i, x in enumerate(load(TEST_FILE, scen, a.n_test))]), encoding="utf-8")
    (out / "scales.json").write_text(json.dumps(scales, indent=2), encoding="utf-8")
    cfg["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print("done:", out)


if __name__ == "__main__":
    main()
