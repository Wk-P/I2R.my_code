"""Client-to-ECU latency of a placement (shared by the exact solver and the RL environment).

One source of truth for the simulated inputs of the utilisation / latency study: src/scripts/latency_ar_study.py (exact
optima) and paper_rl.env.PlacementEnv(objective=...) (Masking + PPO) both build the latency of an instance from here,
so the same instance has the same inputs everywhere.

Problem version v8 (PROBLEM_VERSION; professors' feedback 2026-12-10): latency is distance only.
Inputs per instance (synthetic, seeded; see SIM): U client regions and the N ECUs at uniform coordinates in a square
area (20 km x 20 km, read as a grid); d_un = Manhattan distance |x_u - x_n| + |y_u - y_n| (km). Every client region
accesses every service; request counts play no part. Latency = propagation only (no upload / processing term).
Service m on ECU n(m) serves all U regions; its latency term is the sum of their distances, sum_u d_{u n(m)}. The
latency of a placement x is that sum over all services, reported as the mean per (region, service) pair:
    D = (1 / (U M)) sum_m sum_u d_{u n(m)}   (km),   L = D / v
Minimising D = minimising the plain sum of Manhattan distances. D = sum_m W[m][n(m)], W[m][n] = sum_u d_un / (U M).

Objectives (thesis notation):
    ar     AR
    lat    -L          (equivalently -D)
    joint  J = 0.5 AR_norm + 0.5 (1 - L_norm), normalised per instance by its own AR-only / Latency-only exact
           solutions (see j_value below)
"""
from __future__ import annotations

import json
import math
import os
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
    "seed_base": 1_200_000_000,     # input seed = base + set * 100_000_000 + scenario * 10_000_000 + instance id
    # test = data/testset_v6.0.4, calib = data/valset_v6.1.0, train = RL training pool (results/sup_diag), index = position
    "set_offset": {"test": 0, "calib": 1, "train": 2},
}
PROBLEM_VERSION = "v8.0.0"   # written to every run / batch / exact file; results of another version are refused
# no link is longer than the Manhattan diagonal of the area: 0 <= d_un, D <= D_CAP_KM
D_CAP_KM = 2.0 * SIM["area_km"]


def input_seed(scen: str, which: str, idx: int) -> int:
    return SIM["seed_base"] + SIM["set_offset"][which] * 100_000_000 + SCEN_INDEX[scen] * 10_000_000 + idx


def simulate_inputs(N: int, M: int, seed: int) -> dict:
    """Coordinates (km) of U client regions and N ECUs, uniform in the square, and the Manhattan distance d[u][n] (km).
    M is unused (kept for the callers' signature)."""
    rng = np.random.default_rng(seed)
    U, A = SIM["regions"], SIM["area_km"]
    reg = rng.uniform(0, A, size=(U, 2))
    ecu = rng.uniform(0, A, size=(N, 2))
    d = np.abs(reg[:, None, :] - ecu[None, :, :]).sum(axis=2)
    return {"region_xy": reg.round(4).tolist(), "ecu_xy": ecu.round(4).tolist(), "d": d}


def latency_coeffs(d: np.ndarray, M: int) -> tuple[np.ndarray, int]:
    """W[m][n] = sum_u d_un / (U M) for every service m, so that D(x) = sum_mn W[m][n] x_mn (km); also U M."""
    U = d.shape[0]
    return np.repeat(d.sum(0)[None, :] / (U * M), M, axis=0), U * M


def instance_latency(inst: dict, scen: str, which: str, idx: int) -> tuple[np.ndarray, np.ndarray]:
    """(W [M, N], share [M]) of an instance in its original service order; share_m = 1 / M (every service weighs the
    same). Explicit inputs inst["latency_inputs"] = {"d": U x N} override the seeded ones (diagnostic instances)."""
    M = len(inst["SVCs"])
    li = inst.get("latency_inputs")
    d = (np.asarray(li["d"], dtype=float) if li is not None
         else simulate_inputs(len(inst["ECUs"]), M, input_seed(scen, which, idx))["d"])
    W, _ = latency_coeffs(d, M)
    return W, np.full(M, 1.0 / M)


# ── J: per-instance normalisation (spec frozen 2026-12-09) ──────────────────────────────────────────────────────
# Each instance i has two exact (ILP) endpoints: its AR-only solution (AR_ar, L_ar) and its Latency-only solution
# (AR_lat, L_lat) (src/scripts/j_endpoints.py -> results/v8/exact/<set>_<scen>.jsonl). Latency = propagation only,
# L = D / v, so every latency ratio below is the same in D (km) and in L (ms).
#     AR_norm = (AR - AR_lat) / (AR_ar - AR_lat)          L_norm = (L - L_lat) / (L_ar - L_lat)
#     J       = 0.5 * AR_norm + 0.5 * (1 - L_norm)        both endpoints: J = 0.5;  J <= 1 (AR <= AR_ar, L >= L_lat)
# Degenerate span (AR_ar - AR_lat <= TOL_AR, or L_ar - L_lat <= TOL_D_KM / v): that term is dropped and the other
# term takes the whole weight; both degenerate (the two endpoints coincide): J = 1 at that optimum (AR >= AR_ar - TOL_AR
# and D <= D_lat + TOL_D_KM), else 0. Degenerate instances are counted by the evaluation scripts.
# Success reward of joint = max(J, 0) + REWARD_EPS (> 0 > every failure reward -(1 - valid / M) <= -1/M).
# Weight w_u of AR_norm, w_lat = 1 - w_u on (1 - L_norm) (= the negative latency, normalised). 2026-12-10: one run per
# weight set (professors' feedback); env J_W_AR (set by train.py --j-w-ar / set_weight) so that subprocesses inherit it.
J_W_AR = float(os.environ.get("J_W_AR", "0.5"))
TOL_AR = 1e-6                                       # AR (dimensionless) span below which the AR term is degenerate
TOL_D_KM = 1e-6                                     # D span (km; = 5e-6 us of latency) below which the latency term is
REWARD_EPS = 0.01                                   # degenerate; REWARD_EPS: floor of the joint success reward
ENDPOINT_DIR = ROOT / "results" / "v8" / "exact"     # AR-only / Latency-only endpoints and Combined per weight
_ENDS: dict = {}


def set_weight(w: float) -> None:
    """Weight w_u of AR_norm for this process and every subprocess it starts."""
    global J_W_AR
    assert 0.0 < w < 1.0, w
    J_W_AR = float(w)
    os.environ["J_W_AR"] = repr(J_W_AR)


def combined_path(which: str, scen: str) -> Path:
    """Combined (max J) exact solutions of a set for the current weight w_u."""
    return ENDPOINT_DIR / f"combined_w{J_W_AR:g}_{which}_{scen}.jsonl"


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
