"""
Ensemble rollouts on a lattice.

Each step: sample an action from ``policy.probs`` given (cell, mode, previous action), move ``n`` cells in that
direction (n from the empirical per-mode step-length distribution in lattice cells; default 1, matching the
sign-based action compression in grid_utils.compute_actions), then update the mode with the mode model at the new
abstract state. Moves into barriers / off the grid stop at the last free cell and are counted as ``blocked``.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from .modes import FixedMode


@dataclasses.dataclass
class Rollouts:
    cells: np.ndarray      # (n_traj, n_steps + 1)
    modes: np.ndarray      # (n_traj, n_steps + 1)
    actions: np.ndarray    # (n_traj, n_steps)
    blocked: np.ndarray    # (n_traj, n_steps) bool
    start_id: np.ndarray   # (n_traj,) index of the start this trajectory belongs to

    def save(self, path, **extra):
        np.savez_compressed(path, cells=self.cells, modes=self.modes, actions=self.actions, blocked=self.blocked,
                            start_id=self.start_id, **extra)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["cells"], z["modes"], z["actions"], z["blocked"], z["start_id"])


class StepLengths:
    """Empirical P(n cells | mode); ``from_steps`` takes Chebyshev cell displacements per observed step."""

    def __init__(self, probs_by_mode=None, max_n=None):
        self.p = probs_by_mode     # dict mode -> (max_n,) probabilities for n = 1..max_n, or None (always 1)

    @classmethod
    def from_steps(cls, cheb, modes=None, K=1, max_n=5):
        cheb = np.clip(np.asarray(cheb, np.int64), 1, max_n)
        modes = np.zeros(len(cheb), np.int64) if modes is None else np.asarray(modes)
        p = {}
        for k in range(K):
            c = np.bincount(cheb[modes == k] - 1, minlength=max_n).astype(float) + 1e-3
            p[k] = c / c.sum()
        return cls(p)

    def sample(self, mode, rng):
        if not self.p:
            return np.ones(len(mode), np.int64)
        out = np.ones(len(mode), np.int64)
        for k, pk in self.p.items():
            m = mode == k
            if m.any():
                out[m] = rng.choice(len(pk), size=int(m.sum()), p=pk) + 1
        return out


def simulate(lattice, policy, start_cells, n_steps, n_reps=50, mode_model=None, start_modes=None,
             step_lengths=None, prev_actions=None, seed=0):
    rng = np.random.default_rng(seed)
    start_cells = np.asarray(start_cells, np.int64)
    sid = np.repeat(np.arange(len(start_cells)), n_reps)
    n = len(sid)
    mm = mode_model or FixedMode()
    cell = start_cells[sid].copy()
    z = mm.initial(n, rng) if start_modes is None else np.asarray(start_modes)[sid].copy()
    pa = np.full(n, -1, np.int64) if prev_actions is None else np.asarray(prev_actions)[sid].copy()
    sl = step_lengths or StepLengths()
    C = np.empty((n, n_steps + 1), np.int64)
    Z = np.empty((n, n_steps + 1), np.int64)
    A = np.empty((n, n_steps), np.int64)
    B = np.zeros((n, n_steps), bool)
    C[:, 0], Z[:, 0] = cell, z
    for t in range(n_steps):
        P = policy.probs(lattice, cell, z, pa)
        u = rng.random(n)[:, None]
        a = np.minimum((np.cumsum(P, 1) < u).sum(1), P.shape[1] - 1)
        k = sl.sample(z, rng)
        nxt = cell.copy()
        for j in range(int(k.max()) if len(k) else 0):
            go = (j < k) & (a != 0)
            cand = lattice.nbr[nxt, a]
            hit = go & (cand == nxt)
            B[:, t] |= hit
            nxt = np.where(go, cand, nxt)
        cell = nxt
        z = mm.step(z, lattice.state[cell], rng)
        pa = a
        C[:, t + 1], Z[:, t + 1], A[:, t] = cell, z, a
    return Rollouts(C, Z, A, B, sid)
