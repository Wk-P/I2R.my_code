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
    joint  J = w_ar ar_objective + w_lat lat_objective, w_lat = 1 - w_ar (one run per weight set); the two terms
           by problem.yaml joint.spec (see j_value below):
             raw           (v8.1, 2026-12-11)  ar_objective = AR (already in [0, 1]), lat_objective = 1 - D / d_ref_km
                           (d_ref_km = 40 = the Manhattan diameter of the 20 km area: in (0, 1) for every placement)
             per_instance  (v8.0)              AR_norm and 1 - L_norm, normalised by the instance's own exact endpoints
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

# ── problem definition: configs/<series>/problem.yaml (env PROBLEM_CONFIG), not hardcoded ─────────────────────────
import yaml  # noqa: E402

PROBLEM_CONFIG = Path(os.environ.get("PROBLEM_CONFIG") or ROOT / "configs" / "v8" / "problem.yaml")
PROBLEM = yaml.safe_load(PROBLEM_CONFIG.read_text(encoding="utf-8"))
SIM = PROBLEM["sim"]
PROBLEM_VERSION = PROBLEM["version"]   # written to every run / batch; results of another version are refused
SETS = PROBLEM["sets"]                 # {set: {size, file, desc}}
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
ENDPOINT_DIR = ROOT / PROBLEM["exact_dir"]     # AR-only / Latency-only endpoints (independent of the J spec)
COMBINED_DIR = ROOT / PROBLEM.get("combined_dir", PROBLEM["exact_dir"])   # Combined per weight + weights_auto.json
# J spec (problem.yaml joint): "raw" J = w AR + (1 - w)(1 - D / D_REF_KM); "per_instance" (v8.0) as described above
J_SPEC = (PROBLEM.get("joint") or {}).get("spec", "per_instance")
D_REF_KM = float((PROBLEM.get("joint") or {}).get("d_ref_km", D_CAP_KM))
assert J_SPEC in ("raw", "per_instance"), J_SPEC
_ENDS: dict = {}


def set_weight(w: float) -> None:
    """Weight w_u of AR_norm for this process and every subprocess it starts."""
    global J_W_AR
    assert 0.0 < w < 1.0, w
    J_W_AR = float(w)
    os.environ["J_W_AR"] = repr(J_W_AR)


def combined_path(which: str, scen: str) -> Path:
    """Combined (max J) exact solutions of a set for the current weight w_u."""
    return COMBINED_DIR / f"combined_w{J_W_AR:g}_{which}_{scen}.jsonl"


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
    """J of a complete placement (AR, D) of an instance with endpoints ep = (AR_ar, D_ar, AR_lat, D_lat)
    (raw spec: ep unused)."""
    if J_SPEC == "raw":
        return J_W_AR * ar + (1.0 - J_W_AR) * (1.0 - d_km / D_REF_KM)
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


def j_coeffs(ep) -> tuple[float, float]:
    """(a, b) with J = a * AR - b * D + const for every placement of the instance (degenerate per-instance terms
    dropped as in j_value); used by the Combined ILP (max a F / k - b D), shaping and Repair."""
    if J_SPEC == "raw":
        return J_W_AR, (1.0 - J_W_AR) / D_REF_KM
    ar_ar, d_ar, ar_lat, d_lat = (float(x) for x in ep)
    sa, sd = ar_ar - ar_lat, d_ar - d_lat
    wa = (J_W_AR if sd > TOL_D_KM else 1.0) / sa if sa > TOL_AR else 0.0
    wd = ((1.0 - J_W_AR) if sa > TOL_AR else 1.0) / sd if sd > TOL_D_KM else 0.0
    return wa, wd


def degenerate(ep) -> bool:
    if J_SPEC == "raw":
        return False                                # raw J has no per-instance span
    ar_ar, d_ar, ar_lat, d_lat = (float(x) for x in ep)
    return ar_ar - ar_lat <= TOL_AR or d_ar - d_lat <= TOL_D_KM


def success_reward(objective: str, ar: float, d_km: float, ep=None) -> float:
    """Terminal reward of a complete feasible placement:
        ar     AR                                   (the existing ar_pen success branch)
        lat    1 - D / D_CAP_KM                     (= 1 - L / L_CAP; L_CAP = latency over the area diagonal)
        joint  max(J, 0) + REWARD_EPS               (see j_value; raw J is > 0 already)
    Every failure (EXIT, violation) keeps ar_pen's -(1 - valid / M) <= -1/M < 0, so every success ranks above it."""
    if objective == "ar":
        return ar
    if objective == "lat":
        return 1.0 - d_km / D_CAP_KM
    return max(j_value(ar, d_km, ep), 0.0) + REWARD_EPS
