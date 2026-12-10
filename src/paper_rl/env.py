"""Unified placement environment (v4.3.1.3).

One class for every model and scenario. `mechanism` selects the
constraint-handling mechanism; the reward is selected by `reward_mode`
(succ_first | legacy | ar | objective | directional). Nothing here depends on the scenario except
N (ECUs) and M (services), which come from the instance data.
`obs_mode` (v4.3.4): "base" = the observation used up to v4.3.3; "conflict"
appends the raw conflict graph among the not-yet-placed services (fixed length
M(M-1)/2, see _conflict_obs). Everything else is identical.

Constraints (checked for the service being placed):
  capacity  -- containers already placed on the ECU + this service's demand
               must not exceed the ECU's container capacity;
  privacy   -- the ECU must not already host a service from a conflict set
               that also contains this service. Services sharing no conflict
               set may be co-located.

Episode: services are presented in descending order of demand; step t
places service t on ECU a_t, so an episode has M steps.

Mechanisms:
  none      action executed as chosen; violations are recorded.
  mask      action_masks() = ECUs satisfying both constraints. If no ECU is
            feasible the mask is all-True and the executed placement is a
            violation (under `directional` the episode ends first, see below).
  lagrange  action executed as chosen; every step is charged -lambda * c_t, c_t =
            number of constraints placement t violates (capacity + privacy, 0-2)
            (v5.0.3; v4.3.1.5-v5.0.2: -lambda * sum_t c_t once at the end). lambda is a
            dual variable updated by the trainer, fixed within an episode (set_lambda
            takes effect at the next reset, v5.0.3) and visible in the observation as
            lambda / lam_max.
  repair    an infeasible action is replaced by the feasible ECU of best marginal objective
            (original problem / objective ar: capacity best-fit, argmax demand / capacity;
            lat: least weighted distance; joint: largest partial J); if none exists the episode ends
            (dead end). Executed placements are therefore always feasible.
  (mask)    since v4.3.1.4 a dead end ends the episode before the next
            placement, so a masked agent never executes an infeasible one.
  full_episode=True (v4.3.7): no early stop for any mechanism. Mask: at a dead end the
            mask is all-True and the chosen placement is executed; repair: with nothing to
            repair to, the chosen action is executed. Violations are recorded; the episode
            always has M steps. dead_end then means "a dead end occurred".

AR (average resource utilization) is computed over feasibly executed
placements only:  AR = sum_{legal (i, j)} n_i / e_j / |ECUs hosting a legal
placement|. On a violation-free episode this is the usual AR; a violating
placement adds nothing.

Dead end (v4.3.1.4): mask -- the next service has no feasible ECU; repair --
no ECU to repair to. In every reward mode the episode ends at once as a
failure (no infeasible placement is executed); the penalty is
-M(1 - valid/M), or -C under `directional`.

Rewards (lagrange additionally gets -lambda * c_t at every step, v5.0.3):
  objective    (default in v4.3.1.4-v4.3.1.5) the objective only: r_t = 0 for t < M-1,
               terminal M * AR_exec, where AR_exec counts every executed
               placement, feasible or not -- no penalty for violations;
               the mechanism alone handles the constraints. Dead end: as above.
  succ_first   (default since v4.3.1.9, all 12 models) as legacy, but the
               success branch is M(1 + kappa AR), kappa = C.SUCC_KAPPA = 2,
               i.e. legacy + 2M: the same AR slope 2M, and every feasible
               completion (>= M) scores above every failure (<= 0)
  legacy       (default in v4.3.1.6 - v4.3.1.8)
               r_t = 0 for t < M-1; terminal  M(2AR-1) if all M services are
               placed feasibly, else -M(1 - valid/M)
  ar           same, success branch M * AR
  ar_raw       (v4.3.5) the objective itself: r_t = 0 for t < M-1, terminal
               AR if all M services are placed feasibly, else 0 (dead ends
               included); no scaling by M. Trained with gamma = 1, so the return
               is exactly AR * 1{feasible}.
  ar_pen       (v4.3.6, professor's spec) as ar_raw but a failure is penalised:
               terminal AR in (0, 1] if all M services are placed feasibly, else
               -(1 - valid/M) in [-1, 0) (dead ends included); no scaling by M,
               reward > 0 on success and < 0 on failure. gamma = 1.
  ar_tel       (v4.4.9) ar_pen redistributed in time, return-preserving per trajectory: every
               non-terminal step pays r_t = AR_t - AR_{t-1} (AR_0 = 0); the terminal step pays the
               ar_pen terminal reward minus everything paid so far, so the undiscounted return of every
               trajectory equals ar_pen's exactly (success: the last step is just dAR_M; EXIT / dead end:
               R_fail - AR_k). Lagrange's -lambda * violations is added on top, as for every mode.
  directional  r_t = obj(dAR_t) every step, +B on feasible completion,
               -C and termination at a dead end (mask: no feasible ECU for
               the next service; repair: no ECU to repair to);
               obj(d) = 1 + beta d (d > eps), beta d (|d| <= eps),
               -lam_d + beta d (d < -eps)
A repair dead end under succ_first / legacy / ar ends the episode with -M(1 - valid/M)
(ar_raw: 0; ar_pen: -(1 - valid/M)).
"""
from __future__ import annotations

import random
from collections import OrderedDict

import gymnasium as gym
import numpy as np

from paper_rl import config as C
from paper_rl import latency as LAT

MECHANISMS = ("none", "mask", "lagrange", "repair")
ORDERS = ("desc", "asc", "random")


def service_order(inst: dict, mode: str = "desc", seed: int = 0) -> list[int]:
    """Placement order of the services (v4.4.7): desc / asc demand (stable), or a fixed random
    permutation per instance (seeded by the instance content and `seed`)."""
    m_ = len(inst["SVCs"])
    if mode == "desc":
        return sorted(range(m_), key=lambda m: -inst["SVCs"][m])
    if mode == "asc":
        return sorted(range(m_), key=lambda m: inst["SVCs"][m])
    import hashlib
    import json
    key = json.dumps([inst["ECUs"], inst["SVCs"], inst["conflict_sets"], seed]).encode()
    return [int(m) for m in np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little")).permutation(m_)]


OBS_MODES = ("base", "conflict", "feas", "raw")   # raw: v4.4.3, state for src/paper_rl/graph_net
REWARD_MODES = ("objective", "succ_first", "legacy", "ar", "ar_raw", "ar_pen", "directional", "ar_tel", "ar_obj")


def obs_dim(n: int, m: int, obs_mode: str = "base", action_mode: str = "ecu", objective: str | None = None) -> int:
    if objective is not None:                # v7: raw observation + latency block (mean distance M x N, request share M)
        return obs_dim(n, m, obs_mode, action_mode) + m * n + m
    if action_mode == "joint":
        return 4 + 3 * n + 4 * m + m * n + 1
    if obs_mode == "raw":                    # caps N | demands M | conflict graph M*M | assignment+1 M | t
        return n + m + m * m + m + 1
    base = 6 + 5 * n + 2 * m + 1
    return base + {"conflict": m * (m - 1) // 2, "feas": m * n}.get(obs_mode, 0)


def mask_slice(n: int, m: int = 0, action_mode: str = "ecu") -> slice:
    """Position of the feasible-ECU flags in the observation (MaskableDQN); for the joint
    action, the M x N (service, ECU) feasibility block."""
    if action_mode == "joint":
        return slice(4 + 3 * n + 4 * m, 4 + 3 * n + 4 * m + m * n)
    return slice(6 + 4 * n, 6 + 5 * n)


def objective_reward(d: float) -> float:
    if d > C.DIR_EPS:
        return 1.0 + C.DIR_BETA * d
    if d < -C.DIR_EPS:
        return -C.DIR_LAMBDA + C.DIR_BETA * d
    return C.DIR_BETA * d


_LAT_CACHE: dict = {}                                   # (scen, set, idx) -> (W, share); shared by every env in a process


def _lat_inputs(inst: dict, scen: str, which: str, idx: int):
    if "latency_inputs" in inst:
        return LAT.instance_latency(inst, scen, which, idx)
    key = (scen, which, idx)
    if key not in _LAT_CACHE:
        _LAT_CACHE[key] = LAT.instance_latency(inst, scen, which, idx)
    return _LAT_CACHE[key]


class PlacementEnv(gym.Env):
    metadata = {"render_modes": []}
    STATIC_CACHE = 1024                                     # LRU size of _static per env (40 envs x 1024 x ~20 KB < 1 GB)

    def __init__(self, instances: list[dict], mechanism: str = "none",
                 reward_mode: str = "legacy", lam: float = 0.0, rng_seed: int | None = None,
                 obs_mode: str = "base", full_episode: bool = False, exit_action: bool = False,
                 action_mode: str = "ecu", order: str = "desc", order_seed: int = 0,
                 lam_max: float = C.LAMBDA_MAX, objective: str | None = None, lat_scen: str | None = None,
                 lat_set: str = "train", lat_scale=None, j_shape: str = ""):
        super().__init__()
        # v7.2 (joint only): potential-based shaping (Ng et al. 1999) of the J terminal reward. Phi(s) = the part of J
        # the partial placement already fixes ("d": -w_D * D of the legal placements, D is additive over services;
        # "ard": + w_AR * (AR of the legal placements - AR_lat)); every step pays Phi(s') - Phi(s), Phi(terminal) = 0,
        # so each episode's return is unchanged (gamma 1) and so is the optimal policy; constraints / failure untouched.
        assert j_shape in ("", "d", "ard"), j_shape
        assert not j_shape or objective == "joint", "--j-shape: --objective joint only"
        self.j_shape, self._phi = j_shape, 0.0
        # v7 (utilisation / latency study): objective None = the original AR problem, unchanged. Otherwise "ar" | "lat" |
        # "joint" (paper_rl.latency): every instance gets its multi-client inputs (seeded by lat_scen, lat_set and its
        # index in `instances`, or inst["latency_inputs"]); the raw observation ends with the latency block
        #   dbar[k, j] / D_CAP (M x N, placement order): request-weighted mean distance of service k's clients to ECU j,
        #   share[k] (M): service k's share of all requests,
        # identical for the three objectives; the ar_pen success branch AR becomes latency.success_reward (in [0, 1]),
        # the failure branch -(1 - valid / M) is unchanged. Mask + EXIT as before.
        assert objective is None or (objective in LAT.OBJECTIVES and obs_mode == "raw" and reward_mode == "ar_pen"
                                     and action_mode == "ecu" and lat_scen is not None), "objective: raw obs, ar_pen, ECU action"
        # J (joint) is normalised per instance by its own exact endpoints (latency.j_value), read by (lat_scen, lat_set,
        # index in `instances`) like the latency inputs; the scenario-wide calibration scale is gone
        assert lat_scale is None, "lat_scale removed: J is normalised per instance (latency.j_value)"
        self.objective, self.lat_scen, self.lat_set = objective, lat_scen, lat_set
        # v4.4.7: order in which the services are presented -- desc / asc (demand, stable) or
        # random: one fixed permutation per instance, from its content and order_seed, so an
        # instance keeps the same order in training and evaluation regardless of the split.
        assert order in ORDERS, order
        self.order_mode, self.order_seed = order, order_seed
        # v4.3.7 (professor's comment 1-②): never stop early -- every episode places all M
        # services; a mask / repair dead end executes the agent's own (infeasible) choice and
        # the violation is recorded instead of ending the episode.
        self.full_episode = full_episode
        # Mask gets an extra EXIT action (index N). It is masked while any ECU is
        # feasible and is the only valid action when none is, so Mask never violates; EXIT
        # ends the episode with the failure reward and the agent must learn to avoid it.
        self.exit_action = exit_action and mechanism == "mask"
        # v4.4.0: action_mode "joint" -- the agent picks (service, ECU), action = k * N + j
        # (+ EXIT = M * N); no fixed service order. Implemented for Mask (full episode).
        assert action_mode in ("ecu", "joint"), action_mode
        assert action_mode == "ecu" or (mechanism == "mask" and full_episode), "joint: Mask + full episode only"
        self.joint = action_mode == "joint"
        assert mechanism in MECHANISMS, mechanism
        assert obs_mode in OBS_MODES, obs_mode
        self.obs_mode = obs_mode
        assert reward_mode in REWARD_MODES, reward_mode
        self.instances = instances
        self.mechanism = mechanism
        self.reward_mode = reward_mode
        self.lam = self._lam_next = float(lam)
        self.lam_max = float(lam_max)                    # v5.0.3: per run; scales lambda in the observation (inf: no cap)
        self._rng = random.Random(rng_seed)
        self._fixed = None           # instance index forced by the next reset (evaluation)
        self.N = len(instances[0]["ECUs"])
        self.M = len(instances[0]["SVCs"])
        self.action_space = gym.spaces.Discrete((self.M * self.N if self.joint else self.N) + self.exit_action)
        # v4.5.4: the raw observation of Lagrange carries lambda / LAMBDA_MAX as one extra last entry (the
        # structure-aware network reads it into its global token); every other raw observation is unchanged
        self.raw_lam = obs_mode == "raw" and mechanism == "lagrange"
        self.observation_space = gym.spaces.Box(-1.0, 1.0 if obs_mode != "raw" else 1e4,
                                                (obs_dim(self.N, self.M, obs_mode, action_mode, objective) + self.raw_lam,), np.float32)
        self._pairs = np.triu_indices(self.M, k=1)       # (i, j), i < j, in placement order
        self._static: OrderedDict = OrderedDict()        # instance index -> _build_static, LRU of STATIC_CACHE entries

    # ── setup ────────────────────────────────────────────────────────────────
    def set_lambda(self, lam: float) -> None:
        self._lam_next = float(lam)                      # v5.0.3: applied at the next reset

    def reset(self, seed=None, options=None):
        self.lam = self._lam_next
        return self._reset(seed, options)

    def use_instance(self, idx: int) -> None:
        self._fixed = idx

    def _build_static(self, inst: dict, idx: int) -> tuple:
        """Everything reset derives from the instance alone (read-only afterwards)."""
        order = service_order(inst, self.order_mode, self.order_seed)
        pos = {old: new for new, old in enumerate(order)}
        c = np.array(inst["ECUs"], dtype=np.float32)
        e = np.array([inst["SVCs"][m] for m in order], dtype=np.float32)
        sets = [frozenset(pos[m] for m in s) for s in inst["conflict_sets"]]
        partners = [set().union(*(s for s in sets if m in s)) - {m} if any(m in s for s in sets)
                    else set() for m in range(self.M)]
        adj = np.zeros((self.M, self.M), dtype=np.float32)
        for m, ps in enumerate(partners):
            adj[m, list(ps)] = 1.0
        partner_idx = [np.array(sorted(ps), dtype=int) for ps in partners]
        W = lat_obs = ep = None
        if self.objective == "joint":
            ep = inst.get("j_endpoints") or LAT.endpoints(self.lat_scen, self.lat_set)[idx]   # own inputs: own endpoints
        if self.objective is not None:
            W0, share = _lat_inputs(inst, self.lat_scen, self.lat_set, idx)
            W = W0[order]                                   # placement order; D = sum_k W[k, n(k)]
            sh = share[order]
            dbar = np.divide(W, sh[:, None], out=np.zeros_like(W), where=sh[:, None] > 0)
            lat_obs = np.concatenate([(dbar / LAT.D_CAP_KM).ravel(), sh]).astype(np.float32)
        return (float(inst.get("ar_star", 0.0)), order, c, e, sets, partners, float(c.max()), adj[self._pairs],
                adj.ravel(), partner_idx, W, lat_obs, ep)

    def _reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng.seed(seed)
        idx = self._fixed if self._fixed is not None else self._rng.randrange(len(self.instances))
        self._fixed = None
        inst = self.instances[idx]
        self.inst_idx = idx
        st = self._static.get(idx)
        if st is None:                                      # per-instance constants (deterministic: a rebuild gives the same values)
            st = self._static[idx] = self._build_static(inst, idx)
            if len(self._static) > self.STATIC_CACHE:       # bounded: an unbounded cache grew ~20 KB per instance seen
                self._static.popitem(last=False)
        else:
            self._static.move_to_end(idx)
        (self.ar_star, self.order, self.c, self.e, self.sets, self.partners, self.max_cap, self.conflict_pairs,
         self._adj_flat, self._partner_idx, W, lat_obs, self.jend) = st
        self.c, self.e = self.c.copy(), self.e.copy()
        self._assign = np.zeros(self.M, dtype=np.float32)   # ECU + 1 of every placed service, updated on placement
        self.remaining = self.c.copy()
        self.hosted = [set() for _ in range(self.N)]       # every executed placement
        self._block = np.zeros((self.M, self.N), dtype=bool)   # [m, n]: a privacy partner of m is hosted on n
        self.d_legal = 0.0                                  # v7: request-weighted distance (km) of the legal placements
        if self.objective is not None:
            self.W, self._lat_obs = W, lat_obs
        self.t = 0
        self.placed = np.zeros(self.M, dtype=bool)
        self.legal_ru = 0.0
        self.legal_ecus: set[int] = set()
        self.exec_ru = 0.0                                  # every executed placement (objective)
        self.exec_ecus: set[int] = set()
        self.valid_placed = 0
        self.paid = 0.0                                     # ar_tel: reward paid so far this episode
        self.cap_violations = 0
        self.conflict_violations = 0
        self.repairs = 0
        self.dead_end = False
        self.exited = False
        self._phi = self._phi_now() if self.j_shape else 0.0
        return self._obs(), {}

    # ── constraints ─────────────────────────────────────────────────────────
    def _conflict(self, n: int, m: int) -> bool:
        return bool(self._block[m, n])                   # == bool(self.partners[m] & self.hosted[n])

    def _repair_target(self, m: int, cand: np.ndarray) -> int:
        """Repair: the feasible ECU with the best marginal value of the objective being optimised.
        Original AR problem and objective "ar": capacity best-fit, argmax e_m / c_n (unchanged).
        "lat": the smallest request-weighted distance W[m, n].
        "joint": the largest J of the legal partial placement after placing m on n."""
        if self.objective is None or self.objective == "ar":
            return int(cand[np.argmax(self.e[m] / self.c[cand])])
        if self.objective == "lat":
            return int(cand[np.argmin(self.W[m, cand])])
        k = len(self.legal_ecus)
        ar = [(self.legal_ru + self.e[m] / self.c[n]) / (k + (n not in self.legal_ecus)) for n in cand]
        j = [LAT.j_value(x, self.d_legal + self.W[m, n], self.jend) for x, n in zip(ar, cand)]
        return int(cand[int(np.argmax(j))])

    def _feasible(self, m: int) -> np.ndarray:
        return (self.remaining >= self.e[m]) & ~self._block[m]

    def action_masks(self) -> np.ndarray:
        if self.t >= self.M or self.mechanism != "mask":
            return np.ones(self.action_space.n, dtype=bool)
        if self.joint:
            f = self._joint_feasible().ravel()
            return np.append(f, not f.any()) if self.exit_action else f
        f = self._feasible(self.t)
        if self.exit_action:
            return np.append(f, not f.any())
        return f if f.any() else np.ones(self.N, dtype=bool)

    def _joint_feasible(self) -> np.ndarray:
        """M x N: unplaced service k can be placed on ECU j without violating anything."""
        f = np.zeros((self.M, self.N), dtype=bool)
        for k in np.flatnonzero(~self.placed):
            f[k] = self._feasible(k)
        return f

    @property
    def ar_exec(self) -> float:
        """AR over every executed placement, infeasible ones included (objective reward)."""
        return self.exec_ru / len(self.exec_ecus) if self.exec_ecus else 0.0

    @property
    def ar_obj(self) -> float:
        """v6.0.1: AR of the unconstrained objective -- every executed placement, infeasible ones included,
        each ECU's utilisation load_j / c_j clipped to 1 (overloading an ECU cannot push AR above 1)."""
        if not self.exec_ecus:
            return 0.0
        e = np.fromiter(self.exec_ecus, dtype=int)
        return float(np.minimum((self.c[e] - self.remaining[e]) / self.c[e], 1.0).mean())

    @property
    def ar(self) -> float:
        return self.legal_ru / len(self.legal_ecus) if self.legal_ecus else 0.0

    # ── observation ─────────────────────────────────────────────────────────
    def _obs_joint(self) -> np.ndarray:
        """Joint action (v4.4.0): no current service. Global (4) | per ECU: capacity, remaining,
        allowance (3N) | per service: demand if unplaced, placed flag, feasible-ECU share,
        conflicts with other unplaced services / M (4M) | (service, ECU) feasibility = the
        action mask (M x N, read by MaskableDQN) | lambda (1)."""
        n_, m, mc = self.N, self.M, self.max_cap
        total_cap = float(self.c.sum())
        un = ~self.placed
        F = self._joint_feasible()
        allowed = np.array([1.0 - len(set().union(*(self.partners[h] for h in self.hosted[n])) - self.hosted[n]) / m
                            if self.hosted[n] else 1.0 for n in range(n_)], dtype=np.float32)
        conf = np.array([len(self.partners[k] & set(np.flatnonzero(un))) / m if un[k] else 0.0
                         for k in range(m)], dtype=np.float32)
        lam_norm = self._lam_obs() if self.mechanism == "lagrange" else 0.0
        return np.concatenate([
            [self.ar, np.clip(self.remaining, 0, None).sum() / total_cap,
             self.e[un].sum() / total_cap, un.sum() / m],
            self.c / mc, np.clip(self.remaining / mc, -1.0, 1.0), allowed,
            np.where(un, self.e / mc, 0.0), self.placed.astype(np.float32), F.mean(axis=1), conf,
            F.ravel().astype(np.float32),
            [lam_norm],
        ]).astype(np.float32)

    def _obs(self) -> np.ndarray:
        if self.joint:
            return self._obs_joint()
        if self.obs_mode == "raw":
            return self._raw_obs()
        n_, m_, mc = self.N, self.M, self.max_cap
        total_cap = float(self.c.sum())
        if self.t < m_:
            m = self.t
            feas = self._feasible(m)
            conflict = np.array([self._conflict(n, m) for n in range(n_)], dtype=np.float32)
            head = [self.e[m] / mc, feas.mean()]
        else:
            feas = np.zeros(n_, dtype=bool)
            conflict = np.zeros(n_, dtype=np.float32)
            head = [0.0, 0.0]
        rem_svcs = np.where(np.arange(m_) >= self.t, self.e / mc, 0.0)
        svc_valid = np.zeros(m_, dtype=np.float32)
        for k in range(self.t, m_):
            svc_valid[k] = self._feasible(k).mean()
        allowed = np.array([1.0 - len(set().union(*(self.partners[h] for h in self.hosted[n])) - self.hosted[n]) / m_
                            if self.hosted[n] else 1.0 for n in range(n_)], dtype=np.float32)
        lam_norm = self._lam_obs() if self.mechanism == "lagrange" else 0.0
        return np.concatenate([
            [head[0], self.ar,
             np.clip(self.remaining, 0, None).sum() / total_cap,
             self.e[self.t:].sum() / total_cap,
             head[1], (m_ - self.t) / m_],
            self.c / mc,
            np.clip(self.remaining / mc, -1.0, 1.0),
            conflict,
            allowed,
            feas.astype(np.float32),        # mask_slice(n)
            rem_svcs,
            svc_valid,
            [lam_norm],
            self._conflict_obs(),
            self._feas_obs(),
        ]).astype(np.float32)

    def _feas_obs(self) -> np.ndarray:
        """v4.3.9: remaining-service x ECU feasibility matrix F (M x N, row-major, placement
        order); F[k, j] = 1 iff service k is not placed yet and could be placed on ECU j now
        without violating capacity or privacy, else 0."""
        if self.obs_mode != "feas":
            return np.zeros(0, dtype=np.float32)
        f = np.zeros((self.M, self.N), dtype=np.float32)
        for k in range(self.t, self.M):
            f[k] = self._feasible(k)
        return f.ravel()

    def _lam_obs(self) -> float:
        """lambda in the observation: lambda / lambda_max (clipped to 1); without a cap (lambda_max = inf, v5.0.3.2)
        lambda / (1 + lambda), which stays in [0, 1) and keeps distinguishing large values."""
        if np.isinf(self.lam_max):
            return self.lam / (1.0 + self.lam)
        return min(self.lam / self.lam_max, 1.0)

    def _raw_obs(self) -> np.ndarray:
        """v4.4.3: raw state for the structure-aware policy (src/paper_rl/graph_net.decode_raw):
        capacities (N), demands in placement order (M), conflict graph (M x M), ECU of every
        placed service + 1 (0 = not placed, M), current step t (1) [+ lambda / lam_max (1), Lagrange only, v4.5.4]."""
        # v5.0.0: the conflict graph is fixed within an episode (built in reset) and the assignment is kept up to date
        # in step(), instead of rebuilding both from partners / hosted on every call -- the same values
        lam = [self._lam_obs()] if self.raw_lam else []
        lat = self._lat_obs if self.objective is not None else []
        return np.concatenate([self.c, self.e, self._adj_flat, self._assign, [self.t], lam, lat]).astype(np.float32)

    def _conflict_obs(self) -> np.ndarray:
        """v4.3.4: raw conflict graph among the services not yet placed, fixed length
        M(M-1)/2 (upper triangle in placement order); a pair is 1 iff the two services
        conflict and both are still unplaced (current service included), else 0."""
        if self.obs_mode != "conflict":
            return np.zeros(0, dtype=np.float32)
        m, n = self._pairs
        return self.conflict_pairs * ((m >= self.t) & (n >= self.t))

    # ── step ────────────────────────────────────────────────────────────────
    def _fail_reward(self) -> float:
        if self.reward_mode == "ar_raw":
            return 0.0
        if self.reward_mode in ("ar_pen", "ar_tel"):
            return -(1.0 - self.valid_placed / self.M)
        return -self.M * (1.0 - self.valid_placed / self.M)

    def _success_reward(self) -> float:
        if self.objective is not None:                      # AR, 1 - D / D_CAP, or max(J, 0) + eps (J per instance)
            return LAT.success_reward(self.objective, self.ar, self.d_legal, self.jend)
        if self.reward_mode in ("ar_raw", "ar_pen", "ar_tel"):
            return self.ar
        if self.reward_mode == "ar":
            return self.M * self.ar
        if self.reward_mode == "succ_first":
            return self.M * (1.0 + C.SUCC_KAPPA * self.ar)
        return self.M * (2.0 * self.ar - 1.0)

    def _info(self, cap_v=False, conf_v=False) -> dict:
        return {"ar": self.ar, "ar_obj": self.ar_obj, "ar_star": self.ar_star, "valid_placed": self.valid_placed,
                "services_placed": self.t, "capacity_violations": self.cap_violations,
                "conflict_violations": self.conflict_violations, "repairs": self.repairs,
                "cap_violated": cap_v, "conflict_violated": conf_v, "dead_end": self.dead_end, "exited": self.exited,
                "ecus_used": len(self.legal_ecus), "inst_idx": self.inst_idx,
                "viol_rate_ep": (self.cap_violations + self.conflict_violations) / self.M,
                "cost_ep": self.cap_violations + self.conflict_violations, "d_km": self.d_legal}

    def _tel(self, r: float, done: bool, ar0: float) -> float:
        """v4.4.9 ar_tel: map the ar_pen reward of a step to the redistributed one (identity otherwise)."""
        if self.reward_mode != "ar_tel":
            return r
        r = r - self.paid if done else self.ar - ar0        # terminal: settle up to the ar_pen return
        self.paid += r
        return r

    def _phi_now(self) -> float:
        ar_ar, d_ar, ar_lat, d_lat = (float(x) for x in self.jend)
        sa, sd = ar_ar - ar_lat, d_ar - d_lat
        wa = (LAT.J_W_AR if sd > LAT.TOL_D_KM else 1.0) / sa if sa > LAT.TOL_AR else 0.0   # the weights of j_value
        wd = ((1.0 - LAT.J_W_AR) if sa > LAT.TOL_AR else 1.0) / sd if sd > LAT.TOL_D_KM else 0.0
        phi = -wd * self.d_legal
        if self.j_shape == "ard" and self.legal_ecus:
            phi += wa * (self.legal_ru / len(self.legal_ecus) - ar_lat)
        return phi

    def step(self, action: int):
        obs, r, done, trunc, info = self._step_core(action)
        if self.j_shape:                                    # potential-based shaping, Phi(terminal) = 0
            phi = 0.0 if done else self._phi_now()
            r, self._phi = r + phi - self._phi, phi
        return obs, float(r), done, trunc, info

    def _step_core(self, action: int):
        m, a = self.t, int(action)
        ar0 = self.ar
        directional = self.reward_mode == "directional"
        n_place = self.M * self.N if self.joint else self.N
        if self.exit_action and a == n_place:                # EXIT: no feasible ECU left
            self.exited = True
            return self._obs(), float(self._tel(self._fail_reward(), True, ar0)), True, False, self._info()
        if self.joint:
            m, a = divmod(a, self.N)
            assert not self.placed[m], "service already placed"

        if self.full_episode and self.mechanism == "mask" and not self._feasible(m).any():
            self.dead_end = True                          # all-True mask: placement will violate
        if self.mechanism == "repair":
            feas = self._feasible(m)
            if not feas[a]:
                if not feas.any() and self.full_episode:  # nothing to repair to: keep the action
                    self.dead_end = True
                elif not feas.any():                     # nothing to repair to: dead end
                    self.dead_end = True
                    r = -C.DIR_C * self.M if directional else self._tel(self._fail_reward(), True, ar0)
                    return self._obs(), r, True, False, self._info()
                if feas.any():
                    a = self._repair_target(m, np.flatnonzero(feas))
                    self.repairs += 1

        cap_v = bool(self.remaining[a] < self.e[m])
        conf_v = self._conflict(a, m)
        self.cap_violations += cap_v
        self.conflict_violations += conf_v
        self.remaining[a] -= self.e[m]
        self.hosted[a].add(m)
        self._block[self._partner_idx[m], a] = True
        self._assign[m] = a + 1
        self.exec_ru += float(self.e[m] / self.c[a])
        self.exec_ecus.add(a)
        if not (cap_v or conf_v):
            self.valid_placed += 1
            self.legal_ru += float(self.e[m] / self.c[a])
            self.legal_ecus.add(a)
            if self.objective is not None:
                self.d_legal += float(self.W[m, a])
        self.placed[m] = True
        self.t += 1
        done = self.t >= self.M
        success = done and self.valid_placed == self.M
        # c_t = int(cap_v) + int(conf_v) # removed from v4.3.1.5+

        dead = (not done and not self.full_episode and self.mechanism in ("mask", "repair")
                and not self._feasible(self.t).any())
        if dead:                                      # failure: stop before an infeasible placement
            self.dead_end = True
            done = True
            r = -C.DIR_C * self.M if directional else self._tel(self._fail_reward(), True, ar0)
        elif directional:
            r = objective_reward(self.ar - ar0)
            if success:
                r += C.DIR_B * self.M
        elif self.reward_mode == "ar_obj":
            r = self.ar_obj if done else 0.0                # v6.0.1-lagrangian: J_R = AR_obj, violations only via -lambda*c_t
        elif self.reward_mode == "objective":
            r = self.M * self.ar_exec if done else 0.0
        else:
            r = (self._success_reward() if success else self._fail_reward()) if done else 0.0
            r = self._tel(r, done, ar0)
        if self.mechanism == "lagrange":                    # per-step constraint cost c_t (v5.0.3)
            r -= self.lam * (int(cap_v) + int(conf_v))
        return self._obs(), float(r), done, False, self._info(cap_v, conf_v)
