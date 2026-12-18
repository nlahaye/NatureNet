"""Synthetic checks for the grid SSF / HMM-SSF (no data files)."""
import numpy as np

from naturenet.models.ssf.grid_ssf import (ChoiceModel, HMMSSF, count_table, forward_ll, movement_table)


def _world(S=30, seed=0):
    rng = np.random.default_rng(seed)
    T = rng.dirichlet(np.ones(S) * 0.2, size=(S, 9))
    H = np.einsum("xay,yv->xav", T, rng.normal(size=(S, 2)))
    M, _ = movement_table(["stay", "turn"])
    return T, H, M, rng


def _simulate(cm, betas, P, T, N, L, rng, pad=0):
    S = T.shape[0]
    s = np.zeros((N, L), int); p = -np.ones((N, L), int); a = np.zeros((N, L), int); z = np.zeros((N, L), int)
    for n in range(N):
        x, prev, k = rng.integers(S), -1, rng.integers(len(betas))
        for t in range(L):
            if t:
                k = rng.choice(len(betas), p=P[k])
            lp = cm.logp(betas[k])[x, prev + 1]
            j = rng.choice(9, p=np.exp(lp))
            s[n, t], p[n, t], a[n, t], z[n, t] = x, prev, j, k
            prev, x = j, rng.choice(S, p=T[x, j])
    if pad:
        a[: N // 2, L - pad:] = -1
        p[: N // 2, L - pad:] = -1
    return s, p, a, z


def test_movement_table_geometry():
    M, n = movement_table(["stay", "turn", "reverse"])
    assert n == ["stay", "turn", "reverse"]
    assert M[0, 0, 0] == 1 and M[3, 2, 1] == 1.0          # prev N (2) -> N: cos 0
    assert np.isclose(M[3, 6, 1], -1) and M[3, 6, 2] == 1  # prev N -> S: reversal
    assert M[0, 2, 1] == 0                                 # unknown previous move


def test_clogit_recovers_beta():
    T, H, M, rng = _world()
    cm = ChoiceModel(H, M, 1e-6)
    beta = np.array([1.5, -1.0, 0.8, 1.2])
    s, p, a, _ = _simulate(cm, [beta], np.ones((1, 1)), T, 200, 60, rng)
    b = cm.fit(count_table(s, p, a, None, T.shape[0]))
    assert np.allclose(b, beta, atol=0.25), b
    se = cm.se(b, count_table(s, p, a, None, T.shape[0]))
    assert np.all(np.isfinite(se)) and np.all(se < 0.25)


def test_hmm_ssf_beats_ssf_and_handles_padding():
    T, H, M, rng = _world(seed=1)
    cm = ChoiceModel(H, M, 1e-4)
    betas = [np.array([2.0, 0.0, -2.0, 1.5]), np.array([-1.0, 1.5, 2.0, -0.5])]
    P = np.array([[0.95, 0.05], [0.05, 0.95]])
    s, p, a, z = _simulate(cm, betas, P, T, 120, 50, rng, pad=10)
    one = HMMSSF(1, cm).fit(s, p, a, max_iters=5)
    two = HMMSSF(2, cm, seed=3).fit(s, p, a, max_iters=100)
    n = (a >= 0).sum()
    l1, l2 = one.loglik_total(s, p, a) / n, two.loglik_total(s, p, a) / n
    assert l2 > l1 + 0.05, (l1, l2)
    h = np.asarray(two.history)
    assert np.all(np.diff(h) > -1e-6 * np.abs(h[1:]).max())   # EM monotone (ridge aside)
    zs = two.decode(s, p, a)
    m = a >= 0
    acc = max(np.mean(zs[m] == z[m]), np.mean(zs[m] == 1 - z[m]))
    assert acc > 0.8 and np.all(zs[~m] == -1)
    # padded tail does not change the likelihood
    s2, p2, a2 = s.copy(), p.copy(), a.copy()
    s2[~m] = 0
    assert np.isclose(two.loglik_total(s2, p2, a2), two.loglik_total(s, p, a))


def test_forward_matches_sum_for_one_state():
    T, H, M, rng = _world(seed=2)
    cm = ChoiceModel(H, M, 0.0)
    b = np.array([0.5, 0.5, 0.0, 0.3])
    s, p, a, _ = _simulate(cm, [b], np.ones((1, 1)), T, 10, 20, rng, pad=5)
    lp = cm.logp(b)
    m = a >= 0
    direct = lp[s[m], p[m] + 1, a[m]].sum()
    e = lp[s, p + 1, np.where(m, a, 0)][..., None]
    assert np.isclose(forward_ll(np.zeros(1), np.zeros((1, 1)), e, m), direct)
