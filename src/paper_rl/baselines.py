"""External baselines from Xu et al. (2020), "Trust-Oriented IoT Service Placement for Smart Cities in Edge Computing"
(IEEE IoT Journal), adapted to this paper's instances: ECU capacities c, service demands e, privacy conflict sets
(at most one service of a set per ECU, Xu eq. 13-17) and request-weighted distances W[m][n] (paper_rl.latency).

Every method returns alloc (alloc[m] = ECU of service m, or -1 if it could not place m) and is judged by
latency_ar_study.evaluate like the RL policies and the exact solutions.

  nearest   Xu's "Benchmark": services in index order, each to the closest ECU that can still take it (capacity and
            no privacy conflict), else the next closest. "Closest" = smallest request-weighted distance W[m][n]
            (the distance from m's requesting regions, weighted by their requests). Used as Nearest Feasible.
  ffd_pt    services by demand descending; each to the first ECU (index order) with room and no conflict.
  bfd_pt    services by demand descending; each to the feasible ECU with the least remaining capacity (best fit).
  tsp       SPEA2 + TOPSIS (Xu Sec. IV). Integer chromosome alloc, binary tournament on SPEA2 fitness, single-point
            crossover, per-gene mutation to a random ECU, SPEA2 environmental selection with archive truncation;
            TOPSIS (vector normalisation, eq. 19-24) picks one placement from the final archive.
            objectives="ar_d"  (adapted TSP)  max AR, min D                      — this paper's two objectives
            objectives="ar_al" (original-objective TSP, energy dropped) max AR, min AL (load-balance variance, eq. 6-7);
                                Xu's energy model (eq. 8-12) needs execution times t_m that these instances do not have.
            Xu do not report population size, generations, crossover / mutation rates, constraint handling or the
            TOPSIS weights; we use SPEA2's standard settings (Zitzler et al. 2001): population = archive = 100,
            200 generations, crossover 0.9, mutation 1/M per gene, Deb's constrained domination (fewer violations
            dominate; equal violations compare objectives), equal TOPSIS weights.
"""
from __future__ import annotations

import numpy as np

TSP_DEFAULTS = {"pop": 100, "archive": 100, "generations": 200, "p_cross": 0.9, "p_mut": None, "weights": None}


# ── constructive heuristics ──────────────────────────────────────────────────────────────────────────────────────
def _greedy(order, choose, c, e, conflicts) -> list[int]:
    N, M = len(c), len(e)
    rem = np.array(c, dtype=float)
    hosts = [set() for _ in range(N)]
    cs_of = [[set(cs) for cs in conflicts if m in cs] for m in range(M)]
    alloc = [-1] * M
    for m in order:
        feas = [n for n in range(N) if rem[n] >= e[m] and not any(hosts[n] & s for s in cs_of[m])]
        if not feas:
            continue                                        # dead end: m stays unplaced (incomplete placement)
        n = choose(m, feas, rem)
        alloc[m] = n
        rem[n] -= e[m]
        hosts[n].add(m)
    return alloc


def nearest_feasible(c, e, conflicts, W) -> list[int]:
    return _greedy(range(len(e)), lambda m, feas, rem: min(feas, key=lambda n: (W[m][n], n)), c, e, conflicts)


def ffd_pt(c, e, conflicts, W=None) -> list[int]:
    order = sorted(range(len(e)), key=lambda m: (-e[m], m))
    return _greedy(order, lambda m, feas, rem: feas[0], c, e, conflicts)


def bfd_pt(c, e, conflicts, W=None) -> list[int]:
    order = sorted(range(len(e)), key=lambda m: (-e[m], m))
    return _greedy(order, lambda m, feas, rem: min(feas, key=lambda n: (rem[n] - e[m], n)), c, e, conflicts)


# ── SPEA2 + TOPSIS ───────────────────────────────────────────────────────────────────────────────────────────────
class _Problem:
    def __init__(self, c, e, conflicts, W, objectives: str):
        self.c, self.e = np.asarray(c, float), np.asarray(e, float)
        self.N, self.M = len(c), len(e)
        self.W = np.asarray(W, float)
        self.conf = [np.array(cs) for cs in conflicts if len(cs) >= 2]
        self.obj = objectives

    def evaluate(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """X [P, M] ints -> (f [P, 2] to minimise, violation [P], AR [P])."""
        P, M, N = X.shape[0], self.M, self.N
        oh = np.zeros((P, M, N))
        oh[np.arange(P)[:, None], np.arange(M)[None, :], X] = 1.0
        load = np.einsum("pmn,m->pn", oh, self.e)
        used = oh.sum(1) > 0
        k = used.sum(1)
        re = load / self.c                                                    # RE_n (eq. 2)
        ar = re.sum(1) / k                                                    # AR (eq. 5): mean over employed ECUs
        viol = np.maximum(load - self.c, 0).sum(1) / self.c.sum()
        for cs in self.conf:
            viol = viol + np.maximum(oh[:, cs, :].sum(1) - 1, 0).sum(1)
        if self.obj == "ar_d":
            second = self.W[np.arange(M)[None, :], X].sum(1)                  # D (km)
        else:
            second = ((ar[:, None] - re) ** 2).sum(1) / k                     # AL (eq. 6-7), n = 1..N over NU
        return np.stack([-ar, second], 1), viol, ar


def _dominates(f, v) -> np.ndarray:
    """dom[i, j]: i constrained-dominates j."""
    le = (f[:, None, :] <= f[None, :, :]).all(2)
    lt = (f[:, None, :] < f[None, :, :]).any(2)
    pareto = le & lt
    vi, vj = v[:, None], v[None, :]
    return (vi < vj) | ((vi == vj) & pareto)


def _fitness(f, v) -> tuple[np.ndarray, np.ndarray]:
    n = len(f)
    dom = _dominates(f, v)
    S = dom.sum(1)
    R = (dom * S[:, None]).sum(0)                                             # raw fitness: strengths of dominators
    span = f.max(0) - f.min(0)
    fn = (f - f.min(0)) / np.where(span > 0, span, 1.0)
    dist = np.linalg.norm(fn[:, None] - fn[None, :], axis=2)
    np.fill_diagonal(dist, np.inf)
    kk = min(int(np.sqrt(n)), n - 1)
    sigma = np.sort(dist, 1)[:, kk - 1] if kk >= 1 else np.zeros(n)
    return R + 1.0 / (sigma + 2.0), dist


def _truncate(idx: list[int], dist: np.ndarray, size: int) -> list[int]:
    idx = list(idx)
    while len(idx) > size:
        d = np.sort(dist[np.ix_(idx, idx)], 1)                                # lexicographic nearest-neighbour order
        drop = min(range(len(idx)), key=lambda i: tuple(d[i]))
        idx.pop(drop)
    return idx


def topsis(f: np.ndarray, weights=None) -> int:
    """f [H, 2] to minimise (first column is -AR). Vector normalisation (eq. 19), weights (eq. 20), ideal = best of
    each column, negative ideal = worst (eq. 21-22), relative closeness (eq. 23), argmax (eq. 24)."""
    H, K = f.shape
    w = np.full(K, 1.0 / K) if weights is None else np.asarray(weights, float)
    benefit = -f                                                              # larger is better in every column
    raw = np.abs(benefit)
    norm = np.sqrt((raw ** 2).sum(0))
    V = benefit / np.where(norm > 0, norm, 1.0) * w
    best, worst = V.max(0), V.min(0)
    dp, dn = np.linalg.norm(V - best, axis=1), np.linalg.norm(V - worst, axis=1)
    rc = np.where(dp + dn > 0, dn / np.where(dp + dn > 0, dp + dn, 1.0), 1.0)
    return int(np.argmax(rc))


def _pick(prob, arch, weights) -> list[int]:
    f, v, _ = prob.evaluate(arch)
    ok = np.flatnonzero(v == 0)
    if len(ok) == 0:                                                          # no feasible placement found
        return arch[int(np.argmin(v))].tolist()
    nd = [i for i in ok if not any((f[j] <= f[i]).all() and (f[j] < f[i]).any() for j in ok)]
    return arch[nd[topsis(f[nd], weights)]].tolist()


def tsp(c, e, conflicts, W, objectives: str = "ar_d", seed: int = 0, snapshots=None, **kw):
    """snapshots: generations at which to also return the TOPSIS pick of the archive -> {generation: alloc}
    (one run gives the whole budget curve; generation g = the archive after g rounds of variation)."""
    p = {**TSP_DEFAULTS, **kw}
    if snapshots:
        p["generations"] = max(snapshots)
    snaps = {}
    prob = _Problem(c, e, conflicts, W, objectives)
    N, M = prob.N, prob.M
    rng = np.random.default_rng(seed)
    pm = p["p_mut"] if p["p_mut"] is not None else 1.0 / M
    pop = rng.integers(0, N, size=(p["pop"], M))
    arch = np.zeros((0, M), dtype=int)
    for g in range(p["generations"] + 1):
        U = np.unique(np.concatenate([pop, arch]), axis=0)                    # duplicates would distort density
        f, v, _ = prob.evaluate(U)
        F, dist = _fitness(f, v)
        nd = list(np.flatnonzero(F < 1.0))
        if len(nd) > p["archive"]:
            keep = _truncate(nd, dist, p["archive"])
        else:
            keep = list(np.argsort(F, kind="stable")[: min(p["archive"], len(U))])
        arch, Fa = U[keep], F[keep]
        if snapshots and g in snapshots:
            snaps[g] = _pick(prob, arch, p["weights"])
        if g == p["generations"]:
            break
        a, b = rng.integers(0, len(arch), size=(2, p["pop"]))                 # binary tournament on fitness
        parents = arch[np.where(Fa[a] <= Fa[b], a, b)]
        kids = parents.copy()
        for i in range(0, p["pop"] - 1, 2):                                   # single-point crossover
            if rng.random() < p["p_cross"] and M > 1:
                cut = rng.integers(1, M)
                kids[i, cut:], kids[i + 1, cut:] = parents[i + 1, cut:], parents[i, cut:]
        mut = rng.random(kids.shape) < pm
        kids[mut] = rng.integers(0, N, size=mut.sum())
        pop = kids
    return snaps if snapshots else _pick(prob, arch, p["weights"])


METHODS = {"nearest": nearest_feasible, "ffd_pt": ffd_pt, "bfd_pt": bfd_pt,
           "tsp_ar_d": lambda c, e, cf, W, seed=0: tsp(c, e, cf, W, "ar_d", seed),
           "tsp_ar_al": lambda c, e, cf, W, seed=0: tsp(c, e, cf, W, "ar_al", seed)}
