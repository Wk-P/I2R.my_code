"""Batched PlacementEnv on torch tensors (GPU): every row is one episode state, every step is a few tensor ops.

Covers exactly the configuration of the latency study runs: mechanism mask + EXIT action, full episode, raw
observation, reward ar_pen, ECU action, objective ar / lat / joint. The per-instance constants come from the numpy
PlacementEnv itself (_build_static), and every update repeats its arithmetic in the same dtype and order:
remaining float32, e/c float32 then summed in float64, distance and rewards in float64. For the same actions the
observation, action mask and reward are bit-identical to paper_rl.env.PlacementEnv (src/scripts/check_torch_env.py).

State rows can be copied (branch from a state = index the state tensors), which replaces replaying a prefix.
"""
from __future__ import annotations

import numpy as np
import torch as th

from paper_rl import latency as LAT

FIELDS = ("inst", "t", "remaining", "block", "assign", "legal_ru", "used", "valid", "d_legal", "done", "exited")


class TorchPlacementBatch:
    def __init__(self, env, device: str = "cuda"):
        """env: a numpy PlacementEnv of the run (its instances, order, objective, scale); its pool is uploaded once."""
        assert env.mechanism == "mask" and env.exit_action and env.full_episode and env.obs_mode == "raw"
        assert env.reward_mode == "ar_pen" and not env.joint and env.objective is not None and not env.raw_lam
        self.dev = th.device(device)
        self.N, self.M = env.N, env.M
        self.objective = env.objective
        st = [env._build_static(x, i) for i, x in enumerate(env.instances)]
        f32 = lambda a: th.as_tensor(np.stack(a), dtype=th.float32, device=self.dev)
        self.c = f32([s[2] for s in st])                                   # P x N
        self.e = f32([s[3] for s in st])                                   # P x M (placement order)
        self.adj = f32([s[8] for s in st])                                 # P x M*M
        part = np.zeros((len(st), self.M, self.M), dtype=bool)
        for p, s in enumerate(st):
            for m, idx in enumerate(s[9]):
                part[p, m, idx] = True
        self.partner = th.as_tensor(part, device=self.dev)                 # P x M x M: [m, q] q is a partner of m
        self.W = th.as_tensor(np.stack([s[10] for s in st]), dtype=th.float64, device=self.dev)   # P x M x N
        self.lat_obs = f32([s[11] for s in st])                            # P x (M*N + M)
        self.n_inst = len(st)
        self.obs_dim = self.N + self.M + self.M * self.M + self.M + 1 + self.lat_obs.shape[1]
        if self.objective == "joint":                                      # P x 4: AR_ar, D_ar, AR_lat, D_lat
            self.jend = th.as_tensor(np.stack([s[12] for s in st]), dtype=th.float64, device=self.dev)
            assert th.isfinite(self.jend).all(), "instances without J endpoints"

    # ── state ────────────────────────────────────────────────────────────────
    def reset(self, inst: th.Tensor) -> dict:
        R, N, M, d = len(inst), self.N, self.M, self.dev
        return {"inst": inst.to(d), "t": th.zeros(R, dtype=th.long, device=d),
                "remaining": self.c[inst].clone(), "block": th.zeros(R, M, N, dtype=th.bool, device=d),
                "assign": th.zeros(R, M, dtype=th.float32, device=d),
                "legal_ru": th.zeros(R, dtype=th.float64, device=d), "used": th.zeros(R, N, dtype=th.bool, device=d),
                "valid": th.zeros(R, dtype=th.long, device=d), "d_legal": th.zeros(R, dtype=th.float64, device=d),
                "done": th.zeros(R, dtype=th.bool, device=d), "exited": th.zeros(R, dtype=th.bool, device=d)}

    @staticmethod
    def take(s: dict, idx: th.Tensor) -> dict:
        """Copy of the rows idx (a branch from those states)."""
        return {k: v[idx].clone() for k, v in s.items()}

    @staticmethod
    def cat(states: list) -> dict:
        return {k: th.cat([s[k] for s in states]) for k in states[0]}

    # ── observation / mask ──────────────────────────────────────────────────
    def obs(self, s: dict) -> th.Tensor:
        i = s["inst"]
        return th.cat([self.c[i], self.e[i], self.adj[i], s["assign"], s["t"].unsqueeze(1).to(th.float32),
                       self.lat_obs[i]], dim=1)

    def masks(self, s: dict) -> th.Tensor:
        R, i = len(s["t"]), s["inst"]
        tt = s["t"].clamp(max=self.M - 1)
        r = th.arange(R, device=self.dev)
        feas = (s["remaining"] >= self.e[i, tt].unsqueeze(1)) & ~s["block"][r, tt]
        m = th.cat([feas, ~feas.any(1, keepdim=True)], dim=1)
        over = s["done"] | (s["t"] >= self.M)
        m[over] = True                                     # terminal rows: never used, any valid distribution
        return m

    # ── step ─────────────────────────────────────────────────────────────────
    def _ar(self, s):
        k = s["used"].sum(1)
        return th.where(k > 0, s["legal_ru"] / k.clamp(min=1).to(th.float64), th.zeros_like(s["legal_ru"]))

    def _success_reward(self, s):
        ar, d = self._ar(s), s["d_legal"]
        k = lambda v: th.full_like(d, v)                 # tensor / tensor: CUDA turns "/ python scalar" into "* 1/x"
        if self.objective == "ar":
            return ar
        if self.objective == "lat":
            return 1.0 - d / k(LAT.D_CAP_KM)
        e = self.jend[s["inst"]]
        return th.clamp(self.j_value(ar, d, e), min=0.0) + k(LAT.REWARD_EPS)

    @staticmethod
    def j_value(ar, d, e):
        """latency.j_value, batched: e = R x 4 endpoints (AR_ar, D_ar, AR_lat, D_lat)."""
        if LAT.J_SPEC == "raw":
            return LAT.J_W_AR * ar + (1.0 - LAT.J_W_AR) * (1.0 - d / th.full_like(d, LAT.D_REF_KM))
        sa, sd = e[:, 0] - e[:, 2], e[:, 1] - e[:, 3]
        oka, okd = sa > LAT.TOL_AR, sd > LAT.TOL_D_KM
        ta = (ar - e[:, 2]) / th.where(oka, sa, th.ones_like(sa))
        tl = 1.0 - (d - e[:, 3]) / th.where(okd, sd, th.ones_like(sd))
        both = LAT.J_W_AR * ta + (1.0 - LAT.J_W_AR) * tl
        at_opt = ((ar >= e[:, 0] - LAT.TOL_AR) & (d <= e[:, 3] + LAT.TOL_D_KM)).to(ar.dtype)
        return th.where(oka & okd, both, th.where(oka, ta, th.where(okd, tl, at_opt)))

    def step(self, s: dict, act: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        """In place on the rows not done yet. Returns (reward float64, done-now bool) for every row."""
        R, N, M, d = len(act), self.N, self.M, self.dev
        live = ~s["done"]
        ex = live & (act == N)
        pl = live & (act < N)
        r = th.zeros(R, dtype=th.float64, device=d)
        rows = th.nonzero(pl).squeeze(1)
        if len(rows):
            i, m, a = s["inst"][rows], s["t"][rows], act[rows]
            em = self.e[i, m]
            cap_v = s["remaining"][rows, a] < em
            conf_v = s["block"][rows, m, a]
            s["remaining"][rows, a] = s["remaining"][rows, a] - em
            s["block"][rows, :, a] |= self.partner[i, m]
            s["assign"][rows, m] = (a + 1).to(th.float32)
            ok = ~(cap_v | conf_v)
            s["legal_ru"][rows] += th.where(ok, (em / self.c[i, a]).to(th.float64), th.zeros_like(em, dtype=th.float64))
            s["used"][rows, a] |= ok
            s["valid"][rows] += ok.long()
            s["d_legal"][rows] += th.where(ok, self.W[i, m, a], th.zeros_like(self.W[i, m, a]))
            s["t"][rows] += 1
        fin = pl & (s["t"] >= M)
        succ = fin & (s["valid"] == M)
        fail = (fin & ~succ) | ex
        r = th.where(succ, self._success_reward(s), r)
        r = th.where(fail, -(1.0 - s["valid"].to(th.float64) / th.full_like(r, M)), r)
        s["exited"] |= ex
        now = fin | ex
        s["done"] |= now
        return r, now
