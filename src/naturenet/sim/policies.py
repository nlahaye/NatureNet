"""
Lattice policies. Every policy returns action probabilities ``probs(cell, mode, prev_action) -> (n, 9)``.

* PersistenceRandomWalk  empirical P(a_t | a_{t-1}) from training actions (Laplace smoothed); the null model.
* AbstractStatePolicy    the fitted SWIRL emission pi_k(a | s) (soft VI on the abstract T), applied at the cell's
                         abstract state. This replays exactly what SWIRL scored; it ignores where moves lead.
* PlannedLatticePolicy   soft VI on the lattice with the lifted reward R[k, state(cell)] and temps[k]: the reward
                         is fixed, the dynamics are physical (barriers, boundaries, neighbours). Changing the lattice
                         (barrier / relabel scenarios) changes the plan but not the reward.
* ClogitLatticePolicy    P(a | cell) proportional to exp(beta . features(nbr[cell, a])): the step-selection baseline on
                         the same lattice (movement terms enter as per-action features).
Blocked moves (boundary / barrier self-loops) keep their probability mass on "stay" in every policy.
"""
from __future__ import annotations

import numpy as np

from naturenet.environment.grid_utils import N_ACTIONS

from .solver import lift_reward, soft_vi_dense, soft_vi_lattice


def _fold_blocked(P, lattice, cell):
    """Move the probability of blocked actions onto stay (a = 0)."""
    b = lattice.blocked_moves()[cell]
    P = P.copy()
    P[:, 0] += (P * b).sum(1)
    P[b] = 0.0
    return P


class PersistenceRandomWalk:
    name = "persistence_rw"

    def __init__(self, action_seqs, alpha=1.0):
        C = np.full((N_ACTIONS + 1, N_ACTIONS), alpha)          # last row: no previous action
        for a in action_seqs:
            a = np.asarray(a, np.int64)
            if len(a):
                C[N_ACTIONS, a[0]] += 1
                np.add.at(C, (a[:-1], a[1:]), 1)
        self.P = C / C.sum(1, keepdims=True)

    def probs(self, lattice, cell, mode, prev_action):
        pa = np.where(np.asarray(prev_action) < 0, N_ACTIONS, prev_action)
        return _fold_blocked(self.P[pa], lattice, cell)


class AbstractStatePolicy:
    name = "swirl_abstract"

    def __init__(self, T, reward, temps, gamma=0.95):
        R = np.asarray(reward)[:, 0, :] if np.ndim(reward) == 3 else np.asarray(reward)
        self.pi = np.stack([soft_vi_dense(T, R[k], float(temps[k]), gamma)[2] for k in range(R.shape[0])])  # (K,S,A)
        self.S = R.shape[1]

    def probs(self, lattice, cell, mode, prev_action):
        s = lattice.state[cell]
        ok = (s >= 0) & (s < self.S)
        P = np.full((len(cell), N_ACTIONS), 1.0 / N_ACTIONS)
        P[ok] = self.pi[np.asarray(mode)[ok], s[ok]]
        return _fold_blocked(P, lattice, cell)


class PlannedLatticePolicy:
    name = "swirl_planned"

    def __init__(self, lattice, reward, temps, gamma=0.95, n_iter=100, slip=0.0, invalid_reward=None):
        self.lattice_id = id(lattice)
        Rc = lift_reward(reward, lattice.state, invalid_reward)
        self.pi = np.stack([soft_vi_lattice(lattice.nbr, Rc[k], float(temps[k]), gamma, n_iter, slip)[2]
                            for k in range(Rc.shape[0])])           # (K, n_cells, A)

    def probs(self, lattice, cell, mode, prev_action):
        if id(lattice) != self.lattice_id:
            raise ValueError("PlannedLatticePolicy was solved on a different lattice; re-plan for the scenario")
        return _fold_blocked(self.pi[np.asarray(mode), cell], lattice, cell)


class ClogitLatticePolicy:
    name = "clogit"

    def __init__(self, cell_features, beta, feature_names, move_features=("is_stay", "is_diag"), mean=None, sd=None):
        """cell_features (n_cells, d) aligned with feature_names; beta covers feature_names + move_features."""
        self.F = np.asarray(cell_features, np.float64)
        if mean is not None:
            self.F = (self.F - np.asarray(mean)) / np.asarray(sd)
        self.F = np.nan_to_num(self.F)
        self.beta = np.asarray(beta, np.float64)
        self.d = self.F.shape[1]
        a = np.arange(N_ACTIONS)
        mv = {"is_stay": (a == 0).astype(float), "is_diag": np.isin(a, (1, 3, 5, 7)).astype(float)}
        self.M = np.stack([mv[m] for m in move_features], 1) if move_features else np.zeros((N_ACTIONS, 0))

    def probs(self, lattice, cell, mode, prev_action):
        nb = lattice.nbr[cell]                                    # (n, 9)
        u = self.F[nb] @ self.beta[:self.d] + (self.M @ self.beta[self.d:])[None]
        u -= u.max(1, keepdims=True)
        P = np.exp(u)
        P /= P.sum(1, keepdims=True)
        return _fold_blocked(P, lattice, cell)
