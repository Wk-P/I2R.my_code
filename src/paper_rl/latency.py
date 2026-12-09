"""Multi-client upload latency of a placement (shared by the exact solver and the RL environment).

One source of truth for the simulated inputs of the utilisation / latency study: src/scripts/latency_ar_study.py (exact
optima) and paper_rl.env.PlacementEnv(objective=...) (Masking + PPO) both build the request-weighted latency of an
instance from here, so the same instance has the same inputs everywhere.

Inputs per instance (synthetic, seeded; see SIM): U client regions and the N ECUs at uniform coordinates in a square
area; equivalent link length d_un = Euclidean distance (km); requests q_um ~ Poisson(Lambda w_u p_m a_um).
Latency = propagation latency only (no processing / transmission term). One request of service m from region u to
ECU n: ell_unm = d_un / v. Request-weighted mean over all requests of a placement x (n(m) = ECU of m):
    L = D / v,   D = sum_um q_um d_{u n(m)} / Q   (request-weighted distance, km)
so every objective and every ratio of latencies is the same in D and in L. D = sum_m W[m][n(m)] with
W[m][n] = sum_u q_um d_un / Q.

Objectives (thesis notation):
    ar     AR
    lat    -L          (equivalently -D)
    joint  J = 0.5 AR_norm + 0.5 (1 - L_norm), normalised per instance by its own AR-only / Latency-only exact
           solutions (see j_value below)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
SCEN_INDEX = {"lt": 0, "eq": 1, "gt": 2}              # order of the existing instance generators (seed offsets)
OBJECTIVES = ("ar", "lat", "joint")
SCHEME = {"ar": "AR-only", "lat": "Latency-only", "joint": "Combined"}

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
    # test = data/testset_v6.0.4, calib = data/valset_v6.1.0, train = RL training pool (results/sup_diag), index = position
    "set_offset": {"test": 0, "calib": 1, "train": 2},
}
D_CAP_KM = SIM["area_km"] * math.sqrt(2.0)            # no link is longer than the diagonal: 0 <= d_un, D <= D_CAP_KM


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


def instance_latency(inst: dict, scen: str, which: str, idx: int) -> tuple[np.ndarray, np.ndarray]:
    """(W [M, N], share [M]) of an instance in its original service order. share_m = Q_m / Q.
    Explicit inputs inst["latency_inputs"] = {"d": U x N, "q": U x M} override the seeded ones (diagnostic instances)."""
    li = inst.get("latency_inputs")
    if li is not None:
        d, q = np.asarray(li["d"], dtype=float), np.asarray(li["q"], dtype=float)
    else:
        s = simulate_inputs(len(inst["ECUs"]), len(inst["SVCs"]), input_seed(scen, which, idx))
        d, q = s["d"], s["q"]
    W, Q = latency_coeffs(d, q)
    return W, q.sum(0) / Q


# ── J: per-instance normalisation (spec frozen 2026-12-09) ──────────────────────────────────────────────────────
# Each instance i has two exact (ILP) endpoints: its AR-only solution (AR_ar, L_ar) and its Latency-only solution
# (AR_lat, L_lat) (src/scripts/j_endpoints.py -> results/j_endpoints/<set>_<scen>.jsonl). Latency = propagation only,
# L = D / v, so every latency ratio below is the same in D (km) and in L (ms).
#     AR_norm = (AR - AR_lat) / (AR_ar - AR_lat)          L_norm = (L - L_lat) / (L_ar - L_lat)
#     J       = 0.5 * AR_norm + 0.5 * (1 - L_norm)        both endpoints: J = 0.5;  J <= 1 (AR <= AR_ar, L >= L_lat)
# Degenerate span (AR_ar - AR_lat <= TOL_AR, or L_ar - L_lat <= TOL_D_KM / v): that term is dropped and the other
# term takes the whole weight; both degenerate (the two endpoints coincide): J = 1 at that optimum (AR >= AR_ar - TOL_AR
# and D <= D_lat + TOL_D_KM), else 0. Degenerate instances are counted by the evaluation scripts.
# Success reward of joint = max(J, 0) + REWARD_EPS (> 0 > every failure reward -(1 - valid / M) <= -1/M).
J_W_AR = 0.5                                        # weight of AR_norm; 1 - J_W_AR on (1 - L_norm)
TOL_AR = 1e-6                                       # AR (dimensionless) span below which the AR term is degenerate
TOL_D_KM = 1e-6                                     # D span (km; = 5e-6 us of latency) below which the latency term is
REWARD_EPS = 0.01                                   # degenerate; REWARD_EPS: floor of the joint success reward
ENDPOINT_DIR = ROOT / "results" / "j_endpoints"
_ENDS: dict = {}


def endpoints(scen: str, which: str) -> np.ndarray:
    """Endpoints of every instance of a set, by position: float64 array (n, 4) = AR_ar, D_ar, AR_lat, D_lat (km);
    rows not solved yet are nan (j_value then raises)."""
    key = (scen, which)
    if key not in _ENDS:
        p = ENDPOINT_DIR / f"{which}_{scen}.jsonl"
        if not p.exists():
            raise FileNotFoundError(f"{p}: run src/scripts/j_endpoints.py --set {which} --scen {scen}")
        recs = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        a = np.full((max(r["instance"] for r in recs) + 1, 4), np.nan)
        for r in recs:
            a[r["instance"]] = (r["ar_ar"], r["d_ar"], r["ar_lat"], r["d_lat"])
        _ENDS[key] = a
    return _ENDS[key]


def j_value(ar: float, d_km: float, ep) -> float:
    """J of a complete placement (AR, D) of an instance with endpoints ep = (AR_ar, D_ar, AR_lat, D_lat)."""
    ar_ar, d_ar, ar_lat, d_lat = (float(x) for x in ep)
    if not np.isfinite([ar_ar, d_ar, ar_lat, d_lat]).all():
        raise ValueError("instance without J endpoints")
    sa, sd = ar_ar - ar_lat, d_ar - d_lat
    ta = (ar - ar_lat) / sa if sa > TOL_AR else None
    tl = 1.0 - (d_km - d_lat) / sd if sd > TOL_D_KM else None
    if ta is not None and tl is not None:
        return J_W_AR * ta + (1.0 - J_W_AR) * tl
    if ta is not None or tl is not None:
        return ta if ta is not None else tl
    return 1.0 if ar >= ar_ar - TOL_AR and d_km <= d_lat + TOL_D_KM else 0.0


def degenerate(ep) -> bool:
    ar_ar, d_ar, ar_lat, d_lat = (float(x) for x in ep)
    return ar_ar - ar_lat <= TOL_AR or d_ar - d_lat <= TOL_D_KM


def success_reward(objective: str, ar: float, d_km: float, ep=None) -> float:
    """Terminal reward of a complete feasible placement:
        ar     AR                                   (the existing ar_pen success branch)
        lat    1 - D / D_CAP_KM                     (= 1 - L / L_CAP; L_CAP = latency over the area diagonal)
        joint  max(J, 0) + REWARD_EPS               (J per instance, see j_value)
    Every failure (EXIT, violation) keeps ar_pen's -(1 - valid / M) <= -1/M < 0, so every success ranks above it."""
    if objective == "ar":
        return ar
    if objective == "lat":
        return 1.0 - d_km / D_CAP_KM
    return max(j_value(ar, d_km, ep), 0.0) + REWARD_EPS
