"""
Maximum-entropy inverse reinforcement learning on map cells, for tracked animals with known positions.

At each decision an animal at x (heading h) moves to cell s' with

    P(s' | x, h) ~ exp( log K(s' | x, h) + theta . m(x, h, s') + r(s') + gamma V(s') ),    r = beta . phi

K is the animal's movement kernel (gamma step length x von Mises turning angle) integrated over each cell from the real
position, m are distance, log distance and turning terms that correct it, phi are the reward features of the cell, and V
is the value of standing on s' for the next ``horizon`` moves on the map of the decision day:

    V_0 = 0,   V_h(s) = log sum_{s'} exp( log K0(s' | s) + theta . m0(s, s') + r(s') + gamma V_{h-1}(s') )

(K0: the kernel from a cell centre with no heading). Only information of the decision day is used. ``gamma = 0`` is a
step-selection model on cells: the animal values only the next stop. With gamma > 0 it also values what lies beyond.
Location-error copies of a track share the maps and values of the original and enter with weight 1 / copies, so a decision
counts once however many copies it has.
"""
from __future__ import annotations

import math

import numpy as np
import torch

R_KM = 6371.0088
FLOOR = 1e-30


class Grid:
    def __init__(self, lat, lon, shape, res, lat_max, lon_min, water, radius_km, device="cpu"):
        self.ny, self.nx = int(shape[0]), int(shape[1])
        self.res, self.lat_max, self.lon_min, self.radius = float(res), float(lat_max), float(lon_min), float(radius_km)
        self.water = np.asarray(water, bool)
        self.lat, self.lon = np.asarray(lat, float), np.asarray(lon, float)
        self.device = device
        lat_hi = np.abs(self.lat[self.water]).max()
        ry = int(np.ceil(self.radius / (111.2 * self.res)))
        rx = int(np.ceil(self.radius / (111.2 * self.res * np.cos(np.deg2rad(lat_hi)))))
        dy, dx = np.meshgrid(np.arange(-ry, ry + 1), np.arange(-rx, rx + 1), indexing="ij")
        self.off = np.stack([dy.ravel(), dx.ravel()], 1)

    def cell(self, lat, lon):
        r = np.floor((self.lat_max - np.asarray(lat, float)) / self.res).astype(np.int64)
        c = np.floor((np.asarray(lon, float) - self.lon_min) / self.res).astype(np.int64)
        ok = (r >= 0) & (r < self.ny) & (c >= 0) & (c < self.nx)
        return np.where(ok, r * self.nx + c, -1)


def kernel(grid, lat, lon, heading, params, q=5, dtype=torch.float32):
    """Movement kernel integrated over the cells around each start.

    ``heading`` in rad (NaN = none). ``params``: list of dicts (gamma_shape, gamma_scale, vm_kappa, vm_mu), one per
    movement state. Returns cand (N, K) cell ids (-1 = not usable), logK (N, K, states) and the cell means of distance
    (km), log distance and cos turning angle (N, K, 3)."""
    dev = grid.device
    la, lo, hd = (torch.as_tensor(np.array(v, np.float64), device=dev) for v in (lat, lon, heading))
    off = torch.as_tensor(grid.off, device=dev)
    r0 = torch.floor((grid.lat_max - la) / grid.res).long()
    c0 = torch.floor((lo - grid.lon_min) / grid.res).long()
    r, c = r0[:, None] + off[None, :, 0], c0[:, None] + off[None, :, 1]
    inside = (r >= 0) & (r < grid.ny) & (c >= 0) & (c < grid.nx)
    cand = torch.where(inside, r * grid.nx + c, torch.zeros_like(r))
    inside &= torch.as_tensor(grid.water, device=dev)[cand]
    clat = grid.lat_max - (r + .5) * grid.res
    clon = grid.lon_min + (c + .5) * grid.res
    d2r = np.pi / 180

    def polar(lat2, lon2, la1, lo1):
        a1, a2, dl = la1 * d2r, lat2 * d2r, (lon2 - lo1) * d2r
        h = torch.sin((a2 - a1) / 2) ** 2 + torch.cos(a1) * torch.cos(a2) * torch.sin(dl / 2) ** 2
        d = 2 * R_KM * torch.asin(torch.sqrt(h.clamp(0, 1)))
        b = torch.atan2(torch.sin(dl) * torch.cos(a2),
                        torch.cos(a1) * torch.sin(a2) - torch.sin(a1) * torch.cos(a2) * torch.cos(dl))
        return d, b

    inside &= polar(clat, clon, la[:, None], lo[:, None])[0] <= grid.radius
    u = (torch.arange(q, device=dev, dtype=torch.float64) + .5) / q - .5
    uy, ux = (v.reshape(-1) for v in torch.meshgrid(u, u, indexing="ij"))
    la2, lo2 = clat[..., None] + uy * grid.res, clon[..., None] + ux * grid.res
    d, b = polar(la2, lo2, la[:, None, None], lo[:, None, None])
    d = d.clamp_min(1.0)
    turn = b - torch.nan_to_num(hd)[:, None, None]
    has = torch.isfinite(hd)[:, None, None]
    area = (111.195 * grid.res) ** 2 * torch.cos(clat * d2r)
    logk = []
    for p in params:
        k, s, kap = float(p["gamma_shape"]), float(p["gamma_scale"]), float(p["vm_kappa"])
        lg = (k - 1) * torch.log(d) - d / s - math.lgamma(k) - k * np.log(s) - torch.log(d)
        i0 = torch.special.i0e(torch.tensor(kap, dtype=torch.float64)).item()
        lv = torch.where(has, kap * torch.cos(turn - float(p.get("vm_mu", 0.0))) - np.log(2 * np.pi * i0) - kap,
                         torch.full_like(turn, -np.log(2 * np.pi)))
        logk.append(torch.logsumexp(lg + lv, -1) - np.log(q * q) + torch.log(area))
    cos = torch.where(has, torch.cos(turn), torch.zeros_like(turn)).mean(-1)
    m = torch.stack([d.mean(-1), torch.log(d).mean(-1), cos], -1)
    return torch.where(inside, cand, torch.full_like(cand, -1)).to(torch.int32), torch.stack(logk, -1).to(dtype), m.to(dtype)


def planning_kernel(grid, tent, q=5):
    """Dense log K0 (cells x cells, water only) and distance terms (.., 2) for planning moves from cell centres."""
    w = np.flatnonzero(grid.water)
    cand, lk, m = kernel(grid, grid.lat[w], grid.lon[w], np.full(len(w), np.nan), [tent], q)
    pos = torch.full((grid.ny * grid.nx,), -1, dtype=torch.long, device=grid.device)
    pos[torch.as_tensor(w, device=grid.device)] = torch.arange(len(w), device=grid.device)
    K = torch.full((len(w), len(w)), -torch.inf, device=grid.device)
    M = torch.zeros((len(w), len(w), 2), device=grid.device)
    i, j = torch.nonzero(cand >= 0, as_tuple=True)
    c = pos[cand[i, j].long()]
    K[i, c], M[i, c] = lk[i, j, 0], m[i, j, :2]
    return K, M, pos


class CellReward:
    """Data on the device and the likelihood. ``steps``: dict of arrays cand (position among water cells, -1 = not usable),
    logK, move (N, K, Q) standardised movement terms, obs (column of the chosen cell), ctx (context of the step), w."""

    def __init__(self, K0, M0, features, n_reward, steps, gamma=0.0, horizon=8, batch=256, l2=1e-3):
        self.K0, self.M0, self.features = K0, M0, features          # features(ctx ids) -> (B, cells, n_reward)
        self.nr, self.st, self.gamma, self.H = n_reward, steps, float(gamma), int(horizon)
        self.nm, self.batch, self.l2 = steps["move"].shape[-1], int(batch), float(l2)
        self.dev = K0.device
        o = torch.argsort(steps["ctx"], stable=True)
        self.st = {k: v[o] for k, v in steps.items()}
        self.order = o
        self.uctx, self.cpos = torch.unique_consecutive(self.st["ctx"], return_inverse=True)
        self.first = torch.searchsorted(self.cpos, torch.arange(len(self.uctx) + 1, device=self.dev))

    def split(self, th):
        return th[:self.nm], th[self.nm:]

    def value(self, r, th_m):
        """V (cells, B) after ``horizon`` planning moves on reward r (cells, B)."""
        if self.gamma == 0:
            return torch.zeros_like(r)
        # distance terms only: no heading while planning. Rows sum to 1, so without a reward V is 0 everywhere and the
        # movement model is nested in every reward model
        P = torch.softmax(self.K0 + self.M0 @ th_m[:2], 1)
        V = torch.zeros_like(r)
        for _ in range(self.H):
            z = r + self.gamma * V
            top = z.amax(0, keepdim=True).detach()
            V = torch.log((P @ torch.exp(z - top)).clamp_min(FLOOR)) + top
        return V - V.mean(0, keepdim=True)

    def logits(self, th, a, b):
        """Unnormalised log probability of the candidate cells of all steps in contexts a..b."""
        th_m, beta = self.split(th)
        s = slice(int(self.first[a]), int(self.first[b]))
        r = (self.features(self.uctx[a:b]) @ beta).T                # (cells, B)
        u = r + self.gamma * self.value(r, th_m)
        c = self.st["cand"][s].long()
        x = self.st["logK"][s] + self.st["move"][s] @ th_m + u[c.clamp_min(0), (self.cpos[s] - a)[:, None]]
        return torch.where(c >= 0, x, torch.full_like(x, -torch.inf)), s

    def nll(self, th, grad=False):
        tot = torch.zeros((), dtype=torch.float64, device=self.dev)
        g = torch.zeros_like(th)
        W = self.st["w"].sum()
        for a in range(0, len(self.uctx), self.batch):
            t = th.detach().requires_grad_(grad)
            x, s = self.logits(t, a, min(a + self.batch, len(self.uctx)))
            lp = torch.log_softmax(x, 1).gather(1, self.st["obs"][s][:, None])[:, 0]
            loss = -(lp * self.st["w"][s]).sum() / W
            if grad:
                g += torch.autograd.grad(loss, t)[0]
            tot += loss.detach()
        return tot + .5 * self.l2 / float(W) * (th.double() ** 2).sum(), g + self.l2 / W * th

    @torch.no_grad()
    def fisher(self, th):
        """Curvature of the likelihood at theta when only the next cell counts (gamma 0): exact there, a scale otherwise."""
        th = torch.as_tensor(th, dtype=torch.float32, device=self.dev)
        n = self.nm + self.nr
        H, W = torch.zeros(n, n, dtype=torch.float64, device=self.dev), float(self.st["w"].sum())
        for a in range(0, len(self.uctx), self.batch):
            b = min(a + self.batch, len(self.uctx))
            s = slice(int(self.first[a]), int(self.first[b]))
            c = self.st["cand"][s].long()
            F = torch.cat([self.st["move"][s], self.features(self.uctx[a:b])[(self.cpos[s] - a)[:, None], c.clamp_min(0)]], 2)
            x = self.st["logK"][s] + F @ th
            q = torch.where(c >= 0, x, torch.full_like(x, -torch.inf)).softmax(1)
            F = F - (q[..., None] * F).sum(1, keepdim=True)
            F = (F * (q * self.st["w"][s][:, None]).sqrt()[..., None]).reshape(-1, n)
            H += (F.T @ F).double()
        H = H / W + self.l2 / W * torch.eye(n, dtype=torch.float64, device=self.dev)
        return H.cpu().numpy()

    def _nll(self, x, grad=True):
        v, g = self.nll(torch.as_tensor(x, dtype=torch.float32, device=self.dev), grad=grad)
        return float(v), g.double().cpu().numpy()

    def fit(self, th0=None, max_iter=200, tol=1e-7):
        """Returns theta and a report. gamma 0 is a convex problem, solved with Newton steps. With gamma > 0 L-BFGS runs in
        coordinates scaled by the curvature, from ``th0`` and from ``th0`` with the reward shrunk by 1 - gamma, and starts
        again where it stopped until nothing is gained; the better result is kept."""
        x0 = np.zeros(self.nm + self.nr) if th0 is None else np.asarray(th0, float)
        return self._newton(x0, max_iter, tol) if self.gamma == 0 else self._scaled(x0, max_iter, tol)

    def _newton(self, x, max_iter, tol):
        v, g = self._nll(x)
        ok, k = False, 0
        for k in range(1, max_iter + 1):
            d = -np.linalg.solve(self.fisher(x) + 1e-10 * np.eye(len(x)), g)
            if -(g @ d) / 2 < tol:                               # expected gain of the step
                ok = True
                break
            t = 1.0
            while t > 1e-4:
                w, h = self._nll(x + t * d)
                if w < v:
                    break
                t /= 2
            else:
                ok = -(g @ d) / 2 < 1e-5                         # no gain left at the precision of the sums
                break
            x, v, g = x + t * d, w, h
        return x, dict(converged=ok, iterations=k, nll=v, message="newton")

    def _scaled(self, x0, max_iter, tol):
        from scipy.optimize import minimize
        best = None
        for shrink in (1.0, 1.0 - self.gamma):
            x = np.r_[x0[:self.nm], x0[self.nm:] * shrink]
            v, n, ok = self._nll(x, False)[0], 0, False
            while n < max_iter:
                C = np.linalg.inv(np.linalg.cholesky(self.fisher(x) + 1e-8 * np.eye(len(x)))).T

                def f(z, x=x, C=C):
                    w, g = self._nll(x + C @ z)
                    return w, C.T @ g

                o = minimize(f, np.zeros(len(x)), jac=True, method="L-BFGS-B",
                             options=dict(maxiter=max_iter - n, gtol=1e-5, ftol=1e-9, maxcor=20))
                n += max(int(o.nit), 1)
                gain, x, v = v - float(o.fun), x + C @ o.x, float(o.fun)
                if gain < max(tol, 1e-6):
                    ok = True
                    break
            if best is None or v < best[1]["nll"]:
                best = x, dict(converged=ok, iterations=n, nll=v, message=f"scaled, start {shrink:g}")
        return best

    @torch.no_grad()
    def logp(self, th):
        """Log probability of the observed cell of every step, in the order the steps were given."""
        th = torch.as_tensor(th, dtype=torch.float32, device=self.dev)
        out = torch.zeros(len(self.order), device=self.dev)
        for a in range(0, len(self.uctx), self.batch):
            x, s = self.logits(th, a, min(a + self.batch, len(self.uctx)))
            out[self.order[s]] = torch.log_softmax(x, 1).gather(1, self.st["obs"][s][:, None])[:, 0]
        return out.cpu().numpy()

    @torch.no_grad()
    def maps(self, th, ctx):
        """Reward r and total attraction r + gamma V over the water cells, (B, cells) each."""
        th = torch.as_tensor(th, dtype=torch.float32, device=self.dev)
        th_m, beta = self.split(th)
        r = (self.features(torch.as_tensor(np.asarray(ctx), device=self.dev)) @ beta).T
        return r.T, (r + self.gamma * self.value(r, th_m)).T
