"""
Reward-mode (intention) dynamics, matching SWIRL's comp_log_transP:

    log P(z' | z, x) = log_softmax_z'( log_Ps[z, z'] + MLP(onehot(x))[z'] ),  MLP = sigmoid(x W1 + b1) W2 + b2

where x is the abstract state at the current step. ``FixedMode`` keeps a single mode (K = 1 or ablations).
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class ModeModel:
    def __init__(self, logpi0, log_Ps, Rs):
        self.logpi0 = np.asarray(logpi0, np.float64)
        self.log_Ps = np.asarray(log_Ps, np.float64)
        self.W1, self.b1, self.W2, self.b2 = (np.asarray(r, np.float64) for r in Rs)
        self.K = self.log_Ps.shape[0]
        self.S = self.W1.shape[0]
        # the MLP input is one-hot, so x W1 is a row lookup: precompute the per-state drift (S, K)
        self._drift = _sigmoid(self.W1 + self.b1) @ self.W2 + self.b2

    def log_trans(self, state):
        """(n, K, K) log transition for integer abstract states (invalid -> no state drift)."""
        state = np.asarray(state, np.int64)
        ok = (state >= 0) & (state < self.S)
        d = np.where(ok[:, None], self._drift[np.clip(state, 0, self.S - 1)], 0.0)
        lp = self.log_Ps[None] + d[:, None, :]
        return lp - logsumexp(lp, axis=2, keepdims=True)

    def initial(self, n, rng):
        p = np.exp(self.logpi0 - logsumexp(self.logpi0))
        return rng.choice(self.K, size=n, p=p)

    def step(self, z, state, rng):
        P = np.exp(self.log_trans(state)[np.arange(len(z)), z])       # (n, K)
        u = rng.random(len(z))[:, None]
        return np.minimum((np.cumsum(P, 1) < u).sum(1), self.K - 1)


class FixedMode:
    def __init__(self, k=0, K=1):
        self.k, self.K = int(k), int(K)

    def initial(self, n, rng):
        return np.full(n, self.k, np.int64)

    def step(self, z, state, rng):
        return z
