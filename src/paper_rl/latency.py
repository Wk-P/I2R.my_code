"""Multi-client upload latency of a placement (shared by the exact solver and the RL environment).

One source of truth for the simulated inputs of the utilisation / latency study: src/scripts/latency_ar_study.py (exact
optima) and paper_rl.env.PlacementEnv(objective=...) (Masking + PPO) both build the request-weighted latency of an
instance from here, so the same instance has the same inputs everywhere.

Inputs per instance (synthetic, seeded; see SIM): U client regions and the N ECUs at uniform coordinates in a square
area; equivalent link length d_un = Euclidean distance (km); requests q_um ~ Poisson(Lambda w_u p_m a_um).
Latency of one request of service m from region u to ECU n (one way, connection established):
    ell_unm = d_un / v + S_m / B
Request-weighted mean over all requests of a placement x (n(m) = ECU of m):
    L = D / v + T,   D = sum_um q_um d_{u n(m)} / Q   (request-weighted distance, km),   T = sum_m Q_m S_m / (Q B)
T is the same for every placement of an instance (each service is placed exactly once), so every objective and every
difference between placements depends on D only. D = sum_m W[m][n(m)] with W[m][n] = sum_u q_um d_un / Q.

Objectives (thesis notation; scales from calibration instances, src/scripts/latency_ar_study.calibrate):
    ar     AR
    lat    -L          (equivalently -D)
    joint  J = AR_norm - L_norm = (AR - AR_lo) / s_AR - (D - D_lo) / s_D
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
SCALES_FILE = ROOT / "results" / "latency_ar_study" / "scales.json"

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


def score(ar: float, d_km: float, scale: dict) -> float:
    """J = AR_norm - L_norm."""
    return (ar - scale["ar_lo"]) / scale["s_ar"] - (d_km - scale["d_lo"]) / scale["s_d"]


def j_bounds(scale: dict) -> tuple[float, float]:
    """J over every conceivable placement lies in [J_min, J_max]: 0 <= AR <= 1, 0 <= D <= D_CAP_KM."""
    return score(0.0, D_CAP_KM, scale), score(1.0, 0.0, scale)


def load_scales(scen: str, path: Path | str | None = None) -> dict:
    return json.loads(Path(path or SCALES_FILE).read_text(encoding="utf-8"))[scen]


def success_reward(objective: str, ar: float, d_km: float, scale: dict | None) -> float:
    """Terminal reward of a complete feasible placement, a fixed increasing affine map of the objective into [0, 1]
    (the same for every instance of a scenario, so it keeps the order of all complete placements):
        ar     AR                                   (the existing ar_pen success branch)
        lat    1 - D / D_CAP_KM                     (= 1 - L_prop / (D_CAP_KM / v); -L up to a constant)
        joint  (J - J_min) / (J_max - J_min)        (J_min, J_max from j_bounds)
    Every failure (EXIT, violation) keeps ar_pen's -(1 - valid / M) <= -1/M < 0, so every success ranks above it."""
    if objective == "ar":
        return ar
    if objective == "lat":
        return 1.0 - d_km / D_CAP_KM
    lo, hi = j_bounds(scale)
    return (score(ar, d_km, scale) - lo) / (hi - lo)
