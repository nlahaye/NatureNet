"""Checks of models.irl.cell_reward: kernel mass, gradient, and recovery of a known reward and planning horizon.

    python -m naturenet.models.irl.test_cell_reward
"""
import numpy as np
import torch

from naturenet.models.irl.cell_reward import CellReward, Grid, kernel, planning_kernel

TENT = dict(gamma_shape=1.6, gamma_scale=85.0, vm_kappa=1.4, vm_mu=0.0)


def make(n=6000, gamma=0.9, seed=0):
    ny, nx, res = 16, 24, 1.0
    rng = np.random.default_rng(seed)
    lat, lon = np.repeat(50 - (np.arange(ny) + .5), nx), np.tile(-160 + np.arange(nx) + .5, ny)
    g = Grid(lat, lon, (ny, nx), res, 50, -160, np.ones(ny * nx, bool), 350)
    K, M, pos = planning_kernel(g, TENT)
    M = M / 200
    T = 60
    X = torch.as_tensor(np.stack([np.stack([np.sin(lat / 3 + p) * np.cos(lon / 4 + q), np.cos(lon / 6 + p + q)], 1)
                                  for p, q in rng.uniform(0, 6, (T, 2))]), dtype=torch.float32)
    fs = lambda i: X[i]                                                                      # noqa: E731
    la, lo, hd = rng.uniform(38, 46, n), rng.uniform(-155, -141, n), rng.uniform(-np.pi, np.pi, n)
    c, lk, mv = kernel(g, la, lo, hd, [TENT])
    st = dict(cand=c, logK=lk[..., 0], move=mv / torch.tensor([200., 5., 1.]), obs=torch.zeros(n, dtype=torch.long),
              ctx=torch.as_tensor(rng.integers(0, T, n)), w=torch.ones(n))
    th = torch.tensor([.3, -.2, .4, 1.2, -.8])
    m = CellReward(K, M, fs, 2, st, gamma)
    x, _ = m.logits(th, 0, len(m.uctx))
    m.st["obs"] = torch.multinomial(x.softmax(1), 1, generator=torch.Generator().manual_seed(1))[:, 0]
    return g, m, th, (K, M, fs), (c, lk)


def main():
    g, m, th, (K, M, fs), (c, lk) = make()
    mass = torch.where(c >= 0, lk[..., 0].exp(), 0).sum(1)
    assert .85 < float(mass.median()) < 1.02, mass.median()
    t = th + .1
    _, gr = m.nll(t, True)
    for i in range(len(t)):
        e = torch.zeros(len(t))
        e[i] = .02
        num = float(m.nll(t + e)[0] - m.nll(t - e)[0]) / .04
        assert abs(num - float(gr[i])) < 2e-3, (i, num, gr[i])
    q = CellReward(K, M, fs, 2, dict(m.st), .9)                        # no reward: planning changes nothing
    flat = torch.cat([th[:3], torch.zeros(2)])
    assert abs(float(q.nll(flat)[0]) - float(CellReward(K, M, fs, 2, dict(m.st), 0.0).nll(flat)[0])) < 1e-4
    # nearly identical features: the fit still reaches the optimum of the well-behaved problem
    mix = torch.tensor([[1., 1.], [0., .02]])
    for gm in (0.0, .9):
        a = CellReward(K, M, fs, 2, dict(m.st), gm, l2=0).fit()[1]
        b = CellReward(K, M, lambda i: fs(i) @ mix, 2, dict(m.st), gm, l2=0).fit()[1]
        assert a["converged"] and b["converged"] and abs(a["nll"] - b["nll"]) < 1e-4, (gm, a, b)
    res = {}
    for gm in (0.0, .5, .9):
        q = CellReward(K, M, fs, 2, dict(m.st), gm)
        x, rep = q.fit()
        res[gm] = rep["nll"]
        if gm == .9:
            assert np.abs(x[3:] - th[3:].numpy()).max() < .15, x
        print(f"gamma {gm}: {-rep['nll']:.4f} per step, reward {np.round(x[3:], 2)}")
    assert res[.9] < res[.5] < res[0.0], res
    print("ok: kernel mass, gradient, reward and planning horizon recovered, correlated features converge")


if __name__ == "__main__":
    main()
