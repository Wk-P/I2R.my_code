"""Same-state branching Mask PPO (training only): the advantage of an action compares returns from the SAME state.

Diagnostic behind it (src/scripts/diag_critic.py, 15M joint models): where the greedy policy picks a sub-optimal ECU,
the policy's own Monte Carlo Q^pi already ranks the better ECU higher in ~80% of cases, but the difference (~0.004
reward) is 3-8x smaller than the critic's error and about one single-return std, so critic / GAE advantages lose it.

Rollout: every env slot runs either a MAIN episode (fresh training instance, policy sampled) or a BRANCH task. At each
state s_t of a main episode with >= 2 legal actions, K-1 branch tasks are queued: replay the main's first t actions
(no network calls), sample an action at s_t with the policy, follow the policy to the end. The main's own action at
s_t is the K-th sample. With returns G_1..G_K from s_t (gamma = 1: the sum of rewards from s_t on), each root
transition (s_t, a_k) gets
    A_k = G_k - mean_{j != k} G_j          (leave-one-out baseline; no critic, no GAE)
and the critic is trained on target G_k (PPO loss unchanged). Only root transitions enter the PPO update; the later
steps of a branch are rollout only. A rollout collects groups until n_steps * n_envs root transitions are available;
groups still open then are dropped. num_timesteps counts root transitions (training samples); every environment step
(main, branch and prefix replay) is counted in self.env_steps. Evaluation is unchanged.

impl "gpu" (default on CUDA): the same estimator, collected in waves on paper_rl.torch_env.TorchPlacementBatch (bit-
identical environment on GPU tensors). A wave runs `branch_wave` main episodes in lockstep, keeps every state, then
starts the K-1 branches of every root (state with >= 2 legal actions) at once by copying those state rows (no prefix
replay) and runs them in lockstep to the end. All roots of a wave are complete, so no group is dropped; the
transitions of the last wave beyond n_steps * n_envs are dropped at random. impl "loop": the per-slot version above.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import torch as th
from sb3_contrib import MaskablePPO
from stable_baselines3.common.utils import obs_as_tensor


class BranchMaskablePPO(MaskablePPO):
    def __init__(self, *args, branch_k: int = 4, branch_seed: int = 0, branch_impl: str = "gpu", branch_wave: int = 256,
                 **kwargs):
        self.branch_k = branch_k
        self.branch_seed = branch_seed
        self.branch_impl, self.branch_wave = branch_impl, branch_wave
        self.env_steps = 0
        super().__init__(*args, **kwargs)

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps: int, use_masking: bool = True) -> bool:
        if self.branch_impl == "gpu":
            return self._collect_gpu(env, callback, rollout_buffer, n_rollout_steps)
        envs, K = [e.unwrapped for e in env.envs], self.branch_k
        if not hasattr(self, "_rng"):
            self._rng = np.random.default_rng(self.branch_seed)
        n_inst = len(envs[0].instances)
        target = n_rollout_steps * len(envs)
        self.policy.set_training_mode(False)
        callback.on_rollout_start()
        base = self.num_timesteps

        queue: deque = deque()                          # branch tasks: (inst, prefix actions, gid)
        groups: dict = {}                               # gid -> {"need": K, "samples": [(obs, a, logp, v, mask, G)]}
        slot = [None] * len(envs)                       # per env: task dict
        obs = [None] * len(envs)
        samples: list = []
        next_gid = [0]

        def assign(m):
            e = envs[m]
            if queue:
                k, prefix, gid = queue.popleft()
                e.use_instance(k)
                o, _ = e.reset()
                for a in prefix:
                    o, _, _, _, _ = e.step(a)
                self.env_steps += len(prefix)
                slot[m] = {"main": False, "gid": gid, "root": None, "G": 0.0}
            else:
                k = int(self._rng.integers(n_inst))
                e.use_instance(k)
                o, _ = e.reset()
                slot[m] = {"main": True, "inst": k, "acts": [], "rews": [], "roots": []}   # roots: (t, gid, transition)
            obs[m] = o

        def add(gid, tr, G):
            g = groups.get(gid)
            if g is None:
                return
            g["samples"].append((*tr, G))
            if len(g["samples"]) == K:
                Gs = np.array([s[5] for s in g["samples"]])
                loo = (Gs.sum() - Gs) / (K - 1)
                for s, b in zip(g["samples"], loo):
                    samples.append((s[0], s[1], s[2], s[3], s[4], s[5] - b, s[5]))
                del groups[gid]

        for m in range(len(envs)):
            assign(m)
        while len(samples) < target:
            masks = np.stack([envs[m].action_masks() for m in range(len(envs))])
            with th.no_grad():
                acts, vals, logps = self.policy(obs_as_tensor(np.stack(obs), self.device), action_masks=masks)
            acts, vals, logps = acts.cpu().numpy(), vals.cpu().numpy().flatten(), logps.cpu().numpy()
            infos = []
            for m in range(len(envs)):
                s, a = slot[m], int(acts[m])
                tr = (obs[m], acts[m], logps[m], vals[m], masks[m])
                if s["main"]:
                    t = len(s["acts"])
                    if masks[m].sum() >= 2:
                        gid = next_gid[0]; next_gid[0] += 1
                        groups[gid] = {"samples": []}
                        s["roots"].append((t, gid, tr))
                        for _ in range(K - 1):
                            queue.append((s["inst"], list(s["acts"]), gid))
                    s["acts"].append(a)
                elif s["root"] is None:
                    s["root"] = tr
                o2, r, term, trunc, info = envs[m].step(a)
                self.env_steps += 1
                obs[m] = o2
                if s["main"]:
                    s["rews"].append(r)
                    infos.append(info)
                else:
                    s["G"] += r
                if term or trunc:
                    if s["main"]:
                        info["episode"] = {"r": float(sum(s["rews"])), "l": len(s["rews"])}   # what Monitor would add
                        tail = np.cumsum(s["rews"][::-1])[::-1]
                        for t, gid, rt in s["roots"]:
                            add(gid, rt, float(tail[t]))
                    elif s["root"] is not None:
                        add(s["gid"], s["root"], s["G"])
                    assign(m)
            self.num_timesteps = base + min(len(samples), target)
            callback.update_locals({"infos": infos})
            if not callback.on_step():
                return False

        self.num_timesteps = base + target
        steps = samples[:target]
        buf = rollout_buffer
        buf.reset()
        shape = (buf.buffer_size, buf.n_envs)
        buf.observations[:] = np.stack([s[0] for s in steps]).reshape(*shape, *buf.obs_shape)
        buf.actions[:] = np.array([s[1] for s in steps]).reshape(*shape, buf.action_dim)
        buf.log_probs[:] = np.array([s[2] for s in steps]).reshape(shape)
        buf.values[:] = np.array([s[3] for s in steps]).reshape(shape)
        buf.action_masks[:] = np.stack([s[4] for s in steps]).reshape(*shape, buf.mask_dims)
        buf.advantages[:] = np.array([s[5] for s in steps]).reshape(shape)
        buf.returns[:] = np.array([s[6] for s in steps]).reshape(shape)
        buf.pos, buf.full = buf.buffer_size, True
        callback.update_locals({"infos": []})
        callback.on_rollout_end()
        return True

    # ── GPU waves ────────────────────────────────────────────────────────────────────────────────────────────────
    CHUNK = int(__import__("os").environ.get("BRANCH_CHUNK", "1024"))   # largest inference batch (GPU memory)

    def _act(self, obs, masks):
        """Policy sample on a batch of any size. Batches are padded to a power of two (64..CHUNK) and larger ones run
        in CHUNK pieces, so the CUDA-graph cache of graph_net.run_graphed (one graph per batch shape) stays small."""
        n = len(obs)
        outs = []
        for i in range(0, n, self.CHUNK):
            o, m = obs[i:i + self.CHUNK], masks[i:i + self.CHUNK]
            k = len(o)
            b = max(64, 1 << (k - 1).bit_length())
            if b > k:
                o = th.cat([o, o[:1].expand(b - k, -1)])
                m = th.cat([m, m[:1].expand(b - k, -1)])
            with th.no_grad():
                a, v, lp = self.policy(o, action_masks=m)
            outs.append((a[:k], v.flatten()[:k], lp[:k]))
        return tuple(th.cat(x) for x in zip(*outs))

    def _collect_gpu(self, env, callback, buf, n_rollout_steps: int) -> bool:
        from paper_rl.torch_env import TorchPlacementBatch
        if not hasattr(self, "_tb"):
            self._tb = TorchPlacementBatch(env.envs[0].unwrapped, self.device)
            self._rng = np.random.default_rng(self.branch_seed)
        tb, K, M, dev = self._tb, self.branch_k, self._tb.M, self._tb.dev
        target = n_rollout_steps * env.num_envs
        self.policy.set_training_mode(False)
        callback.on_rollout_start()
        base = self.num_timesteps
        out = {k: [] for k in ("obs", "act", "logp", "val", "mask", "adv", "ret")}
        total = 0
        while total < target:
            G = self.branch_wave
            s = tb.reset(th.as_tensor(self._rng.integers(tb.n_inst, size=G), device=dev))
            snaps, O, MK, A, LP, V, LIVE, RW = [], [], [], [], [], [], [], []
            for t in range(M):                                  # main episodes, lockstep
                live = ~s["done"]
                if not live.any():
                    break
                o, mk = tb.obs(s), tb.masks(s)
                a, v, lp = self._act(o, mk)
                snaps.append(tb.take(s, th.arange(G, device=dev)))
                O.append(o); MK.append(mk); A.append(a); LP.append(lp); V.append(v); LIVE.append(live)
                r, _ = tb.step(s, a)
                RW.append(r)
                self.env_steps += int(live.sum())
            T = len(snaps)
            RW = th.stack(RW)                                   # T x G
            ret_main = RW.flip(0).cumsum(0).flip(0)             # return from step t on (gamma = 1)
            O, MK, A, LP, V, LIVE = (th.stack(x) for x in (O, MK, A, LP, V, LIVE))
            root = LIVE & (MK.sum(2) >= 2)                      # T x G
            ridx = th.nonzero(root.flatten()).squeeze(1)        # flat t * G + g
            nr = len(ridx)
            allst = TorchPlacementBatch.cat(snaps)
            bidx = ridx.repeat_interleave(K - 1)
            bs = TorchPlacementBatch.take(allst, bidx)
            o0, mk0 = O.flatten(0, 1)[bidx], MK.flatten(0, 1)[bidx]
            a0, v0, lp0 = self._act(o0, mk0)
            ret_b, _ = tb.step(bs, a0)
            self.env_steps += len(bidx)
            while not bs["done"].all():                         # branches, lockstep
                live = th.nonzero(~bs["done"]).squeeze(1)
                sub = TorchPlacementBatch.take(bs, live)
                a, _, _ = self._act(tb.obs(sub), tb.masks(sub))
                act = th.full((len(bidx),), tb.N, dtype=th.long, device=dev)
                act[live] = a
                r, _ = tb.step(bs, act)
                ret_b += r
                self.env_steps += len(live)
            Gs = th.cat([ret_main.flatten()[ridx].unsqueeze(1), ret_b.view(nr, K - 1)], 1)     # nr x K
            adv = Gs - (Gs.sum(1, keepdim=True) - Gs) / (K - 1)
            flat = lambda x: x.flatten(0, 1)[ridx].unsqueeze(1)
            cat = lambda m, b: th.cat([m, b.view(nr, K - 1, *b.shape[1:])], 1).flatten(0, 1)
            out["obs"].append(cat(flat(O), o0)); out["mask"].append(cat(flat(MK), mk0))
            out["act"].append(cat(flat(A), a0)); out["logp"].append(cat(flat(LP), lp0))
            out["val"].append(cat(flat(V), v0))
            out["adv"].append(adv.flatten()); out["ret"].append(Gs.flatten())
            total += nr * K
            ep_r = RW.sum(0).cpu().numpy()
            ar, valid, ex = tb._ar(s).cpu().numpy(), s["valid"].cpu().numpy(), s["exited"].cpu().numpy()
            dkm, ii = s["d_legal"].cpu().numpy(), s["inst"].cpu().numpy()
            infos = [{"episode": {"r": float(ep_r[g]), "l": T}, "ar": float(ar[g]), "d_km": float(dkm[g]), "valid_placed": int(valid[g]),
                      "inst_idx": int(ii[g]),
                      "capacity_violations": 0, "conflict_violations": 0, "exited": bool(ex[g]), "cost_ep": 0}
                     for g in range(G)]
            self.num_timesteps = base + min(total, target)
            callback.update_locals({"infos": infos})
            if not callback.on_step():
                return False
        keep = th.as_tensor(np.sort(self._rng.permutation(total)[:target]), device=dev)
        np_ = lambda k: th.cat(out[k])[keep].cpu().numpy()
        shape = (buf.buffer_size, buf.n_envs)
        buf.reset()
        buf.observations[:] = np_("obs").reshape(*shape, *buf.obs_shape)
        buf.actions[:] = np_("act").reshape(*shape, buf.action_dim)
        buf.log_probs[:] = np_("logp").reshape(shape)
        buf.values[:] = np_("val").reshape(shape)
        buf.action_masks[:] = np_("mask").reshape(*shape, buf.mask_dims)
        buf.advantages[:] = np_("adv").reshape(shape)
        buf.returns[:] = np_("ret").reshape(shape)
        buf.pos, buf.full = buf.buffer_size, True
        self.num_timesteps = base + target
        callback.update_locals({"infos": []})
        callback.on_rollout_end()
        return True
