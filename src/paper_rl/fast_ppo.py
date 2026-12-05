"""v6.2.0: opt-in speedups for Mask PPO training that leave the learning process unchanged.

- FastMaskableCategorical: MaskableCategorical without torch.distributions argument validation (local to
  this class: Distribution._validate_args is a class attribute, so the global default is untouched).
  The checks that matter are kept by GraphMaskablePolicy at rollout time (fast_checks): every state
  has a legal action, and the logits are finite.
- GpuMaskableRolloutBuffer: the rollout is still collected on the CPU; once it is complete (after the
  advantages), get() uploads the whole buffer to the policy device once and every epoch's minibatches
  are slices of those tensors instead of a fresh host->device copy per minibatch. The minibatch order
  uses np.random.permutation as the original does, so the RNG stream is the same.
"""
from __future__ import annotations

from typing import Generator, Optional

import numpy as np
import torch as th
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer, MaskableRolloutBufferSamples
from sb3_contrib.common.maskable.distributions import MaskableCategorical

_FIELDS = ("observations", "actions", "values", "log_probs", "advantages", "returns", "action_masks")


class FastMaskableCategorical(MaskableCategorical):
    _validate_args = False


class GpuMaskableRolloutBuffer(MaskableRolloutBuffer):
    def reset(self) -> None:
        super().reset()
        self._dev = None

    def get(self, batch_size: Optional[int] = None) -> Generator[MaskableRolloutBufferSamples, None, None]:
        assert self.full, ""
        total = self.buffer_size * self.n_envs
        indices = np.random.permutation(total)
        if not self.generator_ready:
            for name in _FIELDS:
                self.__dict__[name] = self.swap_and_flatten(self.__dict__[name])
            self.generator_ready = True
        if self._dev is None:
            d = {name: self.to_torch(self.__dict__[name]) for name in _FIELDS}
            for name in ("values", "log_probs", "advantages", "returns"):
                d[name] = d[name].flatten()
            d["action_masks"] = d["action_masks"].reshape(-1, self.mask_dims)
            self._dev = d
        idx = th.as_tensor(indices, device=self.device)
        batch_size = total if batch_size is None else batch_size
        for s in range(0, total, batch_size):
            b = idx[s:s + batch_size]
            yield MaskableRolloutBufferSamples(*(self._dev[name][b] for name in _FIELDS))
