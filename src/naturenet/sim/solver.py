"""
Soft value iteration with exactly the NatureNet / SWIRL semantics (models.irl.swirl_training.jax_soft_find_policy_temp):

    v0 = 1;  repeat n_iter:  Q = r + gamma * E[v(s')];  v = temp * logsumexp(Q / temp)
    pi = exp((Q - v) / temp) + 1e-8, row-normalised

``soft_vi_dense`` takes an (S, A, S') transition (numpy or sparse.COO) and a state-only reward (S,) broadcast over
actions, as SWIRL's _rewards_sa. ``soft_vi_lattice`` is the same recursion on a deterministic lattice
(E[v(s')] = v[nbr]) so it scales to 1e5-1e6 cells. Both are numpy (float64) and need no JAX.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

GAMMA = 0.95
N_ITER = 100


def _finish(Q, v, temp):
    pi = np.exp((Q - v[:, None]) / temp) + 1e-8
    return pi / pi.sum(1, keepdims=True)


def soft_vi_dense(T, reward_s, temp=1.0, gamma=GAMMA, n_iter=N_ITER):
    """Returns (v (S,), Q (S, A), pi (S, A)) for state-only reward_s (S,) or (S, A)."""
    if hasattr(T, "todense"):
        T = T.todense()
    T = np.asarray(T, np.float64)
    S, A, _ = T.shape
    r = np.asarray(reward_s, np.float64)
    r_sa = r[:, None] * np.ones((1, A)) if r.ndim == 1 else r
    v = np.ones(S)
    Q = np.ones((S, A))
    for _ in range(n_iter):
        Q = r_sa + gamma * np.einsum("say,y->sa", T, v)
        v = temp * logsumexp(Q / temp, axis=1)
    return v, Q, _finish(Q, v, temp)


def soft_vi_lattice(nbr, reward_cell, temp=1.0, gamma=GAMMA, n_iter=N_ITER, slip=0.0):
    """
    Lattice soft VI. ``reward_cell`` (n_cells,); ``nbr`` (n_cells, A) next cell per action.
    ``slip`` > 0 mixes in a uniform random neighbour (stochastic dynamics): E[v'] = (1-slip) v[nbr] + slip mean(v[nbr]).
    """
    r = np.asarray(reward_cell, np.float64)[:, None]
    v = np.ones(nbr.shape[0])
    Q = np.ones(nbr.shape, np.float64)
    for _ in range(n_iter):
        vn = v[nbr]
        if slip:
            vn = (1 - slip) * vn + slip * vn.mean(1, keepdims=True)
        Q = r + gamma * vn
        v = temp * logsumexp(Q / temp, axis=1)
    return v, Q, _finish(Q, v, temp)


def lift_reward(reward_k_s, cell_state, invalid_reward=None):
    """R[k, state(cell)] -> (K, n_cells); cells without a state get ``invalid_reward`` (default: min reward - 1)."""
    R = np.asarray(reward_k_s, np.float64)
    if R.ndim == 3:            # SWIRL (K, 1, S)
        R = R[:, 0, :]
    fill = (R.min() - 1.0) if invalid_reward is None else float(invalid_reward)
    st = np.asarray(cell_state, np.int64)
    ok = (st >= 0) & (st < R.shape[1])
    out = np.full((R.shape[0], len(st)), fill)
    out[:, ok] = R[:, st[ok]]
    return out
