"""
Small SWIRL cases on map cells: hidden modes, each with its own reward for the cells an animal can move to.

    python -m naturenet.models.irl.map_swirl -y <config> --k 1            # fit, one hidden mode
    python -m naturenet.models.irl.map_swirl -y <config> --k 2            # two modes, started from the k = 1 fits
    python -m naturenet.models.irl.map_swirl -y <config> --published      # class-state SWIRL (swirl_ext) for reference
    python -m naturenet.models.irl.map_swirl -y <config> --summary        # comparison tables

Input: a ``ring_candidates`` table with features. In mode z the animal picks bin b (stay, or ring x sector) with

    log p(b | z)      = movement terms of b  +  log mean over the drawn cells of b of exp(reward_z(cell))  + constant
    log p(cell | b,z) = reward_z(used cell)  - log sum over the used and the drawn cells of b of exp(reward_z)

The reward is linear in measured variables and / or one value per class (SIT-FUSE class, child class; classes add up, so a
child value is a deviation from its parent). The mode at each step depends on the mode before and on the cell and time the
animal is in, as in SWIRL. It is a ONE-STEP reward: the animal values the next cell, not where it can go from there.

Scores are held-out log-probabilities per step for whole animals left out, each step predicted from the animal's earlier
steps only. ``bin`` = where to (comparable between all models), ``cell`` = which cell inside the bin, ``total`` = sum.
``stay_rate`` is a constant rate per distance ring with equal directions; ``movement`` adds persistence, night and season.

The strength of the ridge penalty on the reward (``l2_grid``) is chosen inside the training animals. Finished fits are kept
and reused while the config of the model and the table are the same.

Config::

    manifest: <reward table manifest>
    join: [{path: .../child.parquet, keys: [t, row, col]}]        # optional extra columns
    require: [state, elevation, ndvi]     # cells without these cannot be chosen (outside the mapped area)
    groups: {land: [ndvi, snow], season: {ndvi: [season_sin, season_cos]}}    # a dict lists products of two columns
    models:
      stay_rate: {move: [ring]}
      movement:  {move: [ring, persistence, time]}
      measured:  {move: [ring, persistence, time], reward: [land, season]}
      classes:   {move: [ring, persistence, time], classes: [state]}
    switching: [dark, season_sin, season_cos, elevation]          # what the mode change may depend on
    n_folds: 5, seed: 0, l2_grid: [1, 10, 100], n_starts: 3, max_iter: 300
    fold_by: block                        # column with the units left out and resampled; default: whole animals
    published: {classes: state, k: [1, 2], em_iters: 15}
    out_dir: ...

A model may also have ``move: [..., clock]`` (solar time of day and moonlight, columns of ``ssf.social_features``), its own
``switching``, ``slow_days: 10`` (the mode may change only at the borders of 10-day windows and carries over gaps, for lasting
behaviour such as resident / ranging instead of rest / travel) and ``order_by: <reward column>`` (mode 0 = lowest weight).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
import yaml

from naturenet.models.ssf.ring_candidates import N_SECTORS
from naturenet.models.ssf.run_choice_benchmark import group_folds, grouped_bootstrap_gain, join_tables, read_table

MIN_GAIN = 0.001
L2_MOVE = 0.01


# ---------------------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------------------

class Choices:
    """Padded arrays of a ring table: n steps, C = 1 + bins x slots cells (cell 0 = the used one)."""

    def __init__(self, tab, edges_km, require=()):
        tab = tab.copy()
        tab["uid"] = tab["uid"].astype(str)
        miss = [c for c in require if c not in tab]
        if miss:
            raise ValueError(f"the choice table lacks the required columns {miss}")
        good = tab[list(require)].notna().all(axis=1).to_numpy() if len(require) else np.ones(len(tab), bool)
        self.edges = np.asarray(edges_km, float)
        self.R = len(self.edges) - 1
        self.B = 1 + self.R * N_SECTORS
        self.m = int(tab["slot"].max()) + 1
        # steps whose used or current cell is not in the mapped area cannot be scored
        bad = np.unique(tab["stratum_id"].to_numpy()[~good & (tab["role"].to_numpy() < 2)])
        self.n_all, self.n_lost = tab["stratum_id"].nunique(), len(bad)
        keep = good & ~tab["stratum_id"].isin(bad).to_numpy()
        tab = tab[keep]
        # the used bin needs at least one drawn cell as well
        sid, pos = np.unique(tab["stratum_id"].to_numpy(), return_inverse=True)
        used = tab["role"].to_numpy() == 0
        ub = np.zeros(len(sid), int)
        ub[pos[used]] = tab["bin"].to_numpy()[used]
        has = np.zeros((len(sid), self.B), bool)
        has[pos[~used], tab["bin"].to_numpy()[~used]] = True
        fine = has[np.arange(len(sid)), ub]
        self.n_lost += int((~fine).sum())
        tab = tab[fine[pos]].sort_values(["stratum_id", "alt_id"], kind="stable").reset_index(drop=True)
        self.sid, pos = np.unique(tab["stratum_id"].to_numpy(), return_inverse=True)
        self.n, self.C = len(self.sid), 1 + self.B * self.m
        role, b, slot = (tab[c].to_numpy() for c in ("role", "bin", "slot"))
        self.row = np.full((self.n, self.C), -1, np.int64)
        self.row[pos, np.where(role == 0, 0, 1 + b * self.m + slot)] = np.arange(len(tab))
        self.tab = tab
        self.first = tab.iloc[self.row[:, 0]].reset_index(drop=True)
        self.stay_rows = self.row[:, 1]
        self.bin = self.first["bin"].to_numpy()
        self.uid = self.first["uid"].to_numpy()
        self.mask = self.row[:, 1:] >= 0
        self.open = self.mask.reshape(self.n, self.B, self.m).any(2)
        cell = tab["cell"].to_numpy()
        same = np.where(self.mask, cell[self.row[:, 1:]] == cell[self.row[:, :1]], False)
        binno = np.repeat(np.arange(self.B), self.m)
        self.rival = self.mask & (binno[None] == self.bin[:, None]) & ~same     # other cells of the used bin
        seq = self.first["seq_id"].to_numpy()
        gap = np.diff(self.sid, prepend=-9) != 1
        self.start = np.r_[True, seq[1:] != seq[:-1]] | gap
        self.fold = self.uid
        self.move, self.move_names = self._movement()

    def _movement(self):
        """{term: (n, B, p)} movement terms and their names."""
        ring = np.r_[-1, np.repeat(np.arange(self.R), N_SECTORS)]
        ang = np.r_[0, np.tile(np.arange(N_SECTORS) * 2 * np.pi / N_SECTORS, self.R)]
        go = (ring >= 0).astype(float)
        mid = np.r_[0, np.repeat(np.log((self.edges[:-1] + self.edges[1:]) / 2), N_SECTORS)]
        f = self.first
        out = {"ring": np.broadcast_to(np.stack([ring == r for r in range(self.R)], 1).astype(float), (self.n, self.B, self.R))}
        names = {"ring": [f"ring_{self.edges[r]:g}_{self.edges[r + 1]:g}km" for r in range(self.R)]}
        ps = f["prev_stay"].to_numpy(float)[:, None]
        lp = np.log(np.clip(f["prev_km"].to_numpy(float), 0.05, None))[:, None]
        da = ang[None] - f["prev_bearing"].to_numpy(float)[:, None]
        out["persistence"] = np.stack([np.cos(da) * go * (1 - ps), np.cos(2 * da) * go * (1 - ps), np.cos(da) * go * (1 - ps) * lp,
                                       (1 - go) * ps, (1 - go) * lp, mid * go * lp], 2)
        names["persistence"] = ["ahead", "axis", "ahead_x_prev", "stay_x_stayed", "stay_x_prev", "distance_x_prev"]
        tc = [c for c in ("dark", "season_sin", "season_cos") if c in f]
        out["time"] = np.stack([v * f[c].to_numpy(float)[:, None] for c in tc for v in ((1 - go)[None], (mid * go)[None])], 2) \
            if tc else np.zeros((self.n, self.B, 0))
        names["time"] = [f"{v}_x_{c}" for c in tc for v in ("stay", "distance")]
        cc = [c for c in ("solar_sin24", "solar_cos24", "solar_sin12", "solar_cos12", "moon_dark") if c in f]
        if cc:
            out["clock"] = np.stack([v * f[c].to_numpy(float)[:, None] for c in cc for v in ((1 - go)[None], (mid * go)[None])], 2)
            names["clock"] = [f"{v}_x_{c}" for c in cc for v in ("stay", "distance")]
        return {k: v.astype(np.float32) for k, v in out.items()}, names

    def slow(self, days):
        """(start, hold): sequences run through gaps; ``hold`` = the mode must stay as it was (same animal, same window)."""
        t = pd.DatetimeIndex(self.first["time_start"]).to_numpy("datetime64[s]").astype(float) / 86400
        w = np.floor(t / float(days))
        new = np.r_[True, self.uid[1:] != self.uid[:-1]]
        return new, np.r_[False, (self.uid[1:] == self.uid[:-1]) & (w[1:] == w[:-1])]

    def features(self, groups, use):
        """(names, column pairs) of the reward groups ``use``; groups with unknown columns are dropped with a warning."""
        cols, have = [], set(self.tab)
        for g in use or []:
            s = groups.get(g)
            if s is None:
                print(f"NOTE: group {g} is not in the config; left out")
                continue
            new = [(f, None) for f in s] if isinstance(s, (list, tuple)) else [(f, c) for f, cs in s.items() for c in cs]
            lost = sorted({x for p in new for x in p if x and x not in have})
            if lost:
                print(f"WARNING: group {g} dropped: no column {lost}")
                continue
            cols += [c for c in new if c not in cols]
        return cols

    def reward_array(self, cols, train):
        """(n, C, F) standardised with the training steps; missing values = the training mean. Also mean, sd, missing share."""
        X = np.zeros((self.n, self.C, len(cols)), np.float32)
        tr = self.mask[train]
        cache, stats = {}, []

        def base(c):
            if c not in cache:
                v = self.tab[c].to_numpy(np.float32)
                x = np.where(self.row >= 0, v[self.row], np.nan)
                y = x[train][:, 1:][tr]
                mu, sd = float(np.nanmean(y)) if np.isfinite(y).any() else 0.0, float(np.nanstd(y)) if np.isfinite(y).any() else 1.0
                cache[c] = (np.nan_to_num((x - mu) / (sd if sd > 1e-6 else 1.0)).astype(np.float32), mu, sd, float(np.isnan(y).mean()))
            return cache[c]
        for j, (f, c) in enumerate(cols):
            x, mu, sd, na = base(f)
            X[:, :, j] = x if c is None else x * base(c)[0]
            stats.append((mu, sd, na))
        return X, stats

    def class_array(self, names):
        """[(n, C) class index, 0 = none] and the class values per labelling."""
        out, vals = [], []
        for c in names or []:
            v = self.tab[c].to_numpy(float)
            u = np.unique(v[np.isfinite(v)])
            i = np.where(np.isfinite(v), np.searchsorted(u, np.nan_to_num(v)) + 1, 0)
            out.append(np.where(self.row >= 0, i[self.row], 0).astype(np.int32))
            vals.append(u)
        return out, vals

    def switching(self, names, train, stayed=True):
        """(n, p) standardised current cell and time, plus whether the animal stayed in the step before."""
        have = [c for c in names or [] if c in self.tab]
        x = self.tab[have].to_numpy(float)[self.stay_rows]
        mu, sd = np.nanmean(x[train], 0), np.nanstd(x[train], 0)
        x = np.nan_to_num((x - mu) / np.where(sd > 1e-6, sd, 1))
        ps = self.first["prev_stay"].to_numpy(float)
        return (np.c_[x, ps - ps.mean()], have + ["prev_stay"]) if stayed else (x, have)


# ---------------------------------------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------------------------------------

def _jax():
    import jax
    jax.config.update("jax_enable_x64", True)
    return jax, jax.numpy


def _parts(theta, sh):
    """Flat vector -> dict of arrays; sh = (K, P, F, class sizes, U)."""
    K, P, F, nc, U = sh
    out, i = {}, 0
    for k, s in [("move", (K, P)), ("w", (K, F))] + [(f"c{j}", (K, n)) for j, n in enumerate(nc)] + \
            ([("pi", (K,)), ("A", (K, K)), ("S", (K, U))] if K > 1 else []):
        n = int(np.prod(s))
        out[k] = theta[i:i + n].reshape(s)
        i += n
    return out, i


def n_params(sh):
    K, P, F, nc, U = sh
    return K * (P + F + sum(nc)) + ((K + K * K + K * U) if K > 1 else 0)


def _emissions(p, d, sh):
    """(n, K) log p(bin) and log p(cell | bin)."""
    jax, jnp = _jax()
    K, P, F, nc, U = sh
    n, B, m = d["open"].shape + (d["mask"].shape[1] // d["open"].shape[1],)
    eb, ec = [], []
    for k in range(K):
        r = jnp.zeros(d["mask"].shape[:1] + (d["mask"].shape[1] + 1,), jnp.float32)
        if F:
            r = r + d["X"] @ p["w"][k].astype(jnp.float32)
        for j in range(len(nc)):
            r = r + jnp.concatenate([jnp.zeros(1), p[f"c{j}"][k]]).astype(jnp.float32)[d["cls"][j]]
        neg = jnp.float32(-1e9)
        alt = jnp.where(d["mask"], r[:, 1:], neg).reshape(n, B, m)
        cnt = jnp.maximum(d["mask"].reshape(n, B, m).sum(2), 1)
        u = d["M"] @ p["move"][k].astype(jnp.float32) + jax.scipy.special.logsumexp(alt, axis=2) - jnp.log(cnt.astype(jnp.float32))
        u = jnp.where(d["open"], u, neg)
        eb.append(u[jnp.arange(n), d["bin"]] - jax.scipy.special.logsumexp(u, axis=1))
        riv = jnp.where(d["rival"], r[:, 1:], neg)
        ec.append(-jax.scipy.special.logsumexp(jnp.concatenate([jnp.zeros((n, 1), jnp.float32), riv - r[:, :1]], 1), axis=1))
    return jnp.stack(eb, 1).astype(jnp.float64), jnp.stack(ec, 1).astype(jnp.float64)


def _filter(p, eb, ec, d, K):
    """Predictive log p(bin), log p(bin, cell) per step from earlier steps, and the filtered mode probabilities."""
    jax, jnp = _jax()
    lse, lsm = jax.scipy.special.logsumexp, jax.nn.log_softmax
    if K == 1:
        return eb[:, 0], eb[:, 0] + ec[:, 0], jnp.zeros_like(eb)
    lpi = lsm(p["pi"])
    lT = lsm(p["A"][None] + (d["U"] @ p["S"].T)[:, None, :], axis=2)            # into step t, given the cell and time at t
    if "hold" in d:
        lT = jnp.where(d["hold"][:, None, None], jnp.where(jnp.eye(K) > 0, 0.0, -1e9), lT)

    def step(post, x):
        t, b, c, s = x
        pred = jnp.where(s, lpi, lse(post[:, None] + t, axis=0))
        tot = lse(pred + b + c)
        post = pred + b + c - tot
        return post, (lse(pred + b), tot, post)
    _, (lb, lt, post) = jax.lax.scan(step, lpi, (lT, eb, ec, d["start"]))
    return lb, lt, post


def _objective(theta, d, sh, l2):
    jax, jnp = _jax()
    p, _ = _parts(theta, sh)
    eb, ec = _emissions(p, d, sh)
    _, lt, _ = _filter(p, eb, ec, d, sh[0])
    pen = L2_MOVE * jnp.sum(p["move"] ** 2) + l2 * (jnp.sum(p["w"] ** 2) + sum(jnp.sum(p[f"c{j}"] ** 2) for j in range(len(sh[3]))))
    if sh[0] > 1:
        eye = jnp.eye(sh[0])
        pen = pen + jnp.sum(p["S"] ** 2) + 0.1 * jnp.sum((p["A"] - 3.0 * eye) ** 2) + 0.1 * jnp.sum(p["pi"] ** 2)
    return -jnp.sum(lt * d["weight"]) + 0.5 * pen


_VG = {}


def _value_grad():
    jax, _ = _jax()
    if not _VG:
        _VG["f"] = jax.jit(jax.value_and_grad(_objective), static_argnums=2)
        _VG["e"] = jax.jit(lambda th, d, sh: _filter(_parts(th, sh)[0], *_emissions(_parts(th, sh)[0], d, sh), d, sh[0]), static_argnums=2)
        _VG["m"] = jax.jit(lambda th, d, sh: _emissions(_parts(th, sh)[0], d, sh), static_argnums=2)
    return _VG


def minimise(theta0, d, sh, l2, max_iter):
    from scipy.optimize import minimize
    f = _value_grad()["f"]

    def vg(x):
        v, g = f(x, d, sh, float(l2))
        return float(v), np.asarray(g, float)
    r = minimize(vg, theta0, jac=True, method="L-BFGS-B", options=dict(maxiter=int(max_iter), maxcor=20, ftol=1e-8, gtol=1e-3))
    return r.x, float(r.fun)


class Problem:
    """One model on one training set: arrays, shapes, fitting and scoring."""

    def __init__(self, ch, spec, cfg, train, K):
        _, jnp = _jax()
        self.ch, self.K = ch, K
        self.cols = ch.features(cfg.get("groups") or {}, spec.get("reward"))
        cn = [c for c in spec.get("classes") or []]
        X, self.stats = ch.reward_array(self.cols, train)
        cls, self.vals = ch.class_array(cn)
        M = np.concatenate([ch.move[t] for t in spec["move"]], 2)
        U, self.switch_names = ch.switching(spec.get("switching", cfg.get("switching")), train, not spec.get("slow_days"))
        self.lead = next((j for j, (f, c) in enumerate(self.cols) if f == spec.get("order_by") and c is None), None)
        self.d = dict(X=jnp.asarray(X), cls=[jnp.asarray(c) for c in cls], M=jnp.asarray(M), U=jnp.asarray(U), mask=jnp.asarray(ch.mask),
                      open=jnp.asarray(ch.open), rival=jnp.asarray(ch.rival), bin=jnp.asarray(ch.bin), start=jnp.asarray(ch.start))
        self.sh = (K, M.shape[2], len(self.cols), tuple(len(v) for v in self.vals), U.shape[1])
        if spec.get("slow_days"):
            st, hold = ch.slow(spec["slow_days"])
            self.d.update(start=jnp.asarray(st), hold=jnp.asarray(hold))
        self.move_names = sum((ch.move_names[t] for t in spec["move"]), [])
        self.has_reward = bool(self.cols or cn)

    def fit(self, train, l2, theta0, max_iter):
        d = dict(self.d, weight=np.asarray(train, float))
        return minimise(theta0, d, self.sh, l2, max_iter)

    def score(self, theta):
        """(n,) log p(bin), log p(bin, cell), and (n, K) mode probabilities (each step from the past and that step)."""
        b, t, q = _value_grad()["e"](theta, self.d, self.sh)
        return np.asarray(b), np.asarray(t), np.exp(np.asarray(q))

    def start_from_one(self, theta1, seed):
        """Two or more modes from a one-mode fit: same reward plus noise, the first mode stays more and the last less."""
        rng = np.random.default_rng(seed)
        K, P, F, nc, U = self.sh
        p1, _ = _parts(np.asarray(theta1), (1,) + self.sh[1:])
        out = []
        for k in ["move", "w"] + [f"c{j}" for j in range(len(nc))]:
            x = np.repeat(p1[k], K, 0)
            if k == "move":
                nr = self.ch.R
                x[:, :nr] += np.linspace(-1, 1, K)[:, None]
                x += rng.normal(0, 0.1, x.shape)
            else:
                x = x * (1 + rng.normal(0, 0.5, x.shape)) + rng.normal(0, 0.05, x.shape)
                if k == "w" and self.lead is not None:
                    x[:, self.lead] = p1[k][0, self.lead] * np.linspace(2, 0, K)
            out.append(x.ravel())
        return np.concatenate(out + [np.zeros(K), (3.0 * np.eye(K)).ravel(), np.zeros(K * U)])

    def order(self, theta, train):
        """Sort the modes by how often they stay (first = most), or by the weight of ``order_by`` (first = lowest)."""
        if self.K == 1:
            return theta
        p, _ = _parts(np.asarray(theta), self.sh)
        stay = [] if self.lead is None else list(-p["w"][:, self.lead])
        for k in range(self.K if self.lead is None else 0):
            q = {a: (b[k:k + 1] if a not in ("A", "S", "pi") else b) for a, b in p.items()}
            sh1 = (1,) + self.sh[1:]
            th = np.concatenate([q[a].ravel() for a in ["move", "w"] + [f"c{j}" for j in range(len(self.sh[3]))]])
            d0 = dict(self.d, bin=np.zeros(self.ch.n, int))
            stay.append(float(np.exp(np.asarray(_value_grad()["m"](th, d0, sh1)[0]))[train].mean()))
        o = np.argsort(stay)[::-1]
        q = {a: b[o] for a, b in p.items()}
        q.update(A=p["A"][o][:, o]) if self.K > 1 else None
        return np.concatenate([q[a].ravel() for a in p])


def folds_of(ch, cfg):
    fs = group_folds(pd.Series(ch.fold), int(cfg.get("n_folds", 5)), int(cfg.get("seed", 0)))
    return [np.isin(ch.fold, list(f)) for f in fs]


def fit_fold(ch, spec, cfg, test, K, one=None):
    """Fit on the steps outside ``test``. ``one`` = the k = 1 result of the same fold (needed for K > 1)."""
    train = ~test
    grid = [float(x) for x in cfg.get("l2_grid", [1, 10, 100])]
    it = int(cfg.get("max_iter", 300))
    pr = Problem(ch, spec, cfg, train, K)
    if K == 1:
        l2, inner = grid[0], {}
        if pr.has_reward and len(grid) > 1:
            u = sorted(set(ch.fold[train]))
            hold = np.isin(ch.fold, list(np.random.default_rng(int(cfg.get("seed", 0)) + 1).permutation(u)[:max(1, len(u) // 4)]))
            th = np.zeros(n_params(pr.sh))
            for g in sorted(grid, reverse=True):                          # strong to weak, each started from the one before
                th, _ = pr.fit(train & ~hold, g, th, it)
                inner[g] = float(pr.score(th)[1][train & hold].mean())
            l2 = max(inner, key=inner.get)
        th, obj = pr.fit(train, l2, np.zeros(n_params(pr.sh)), it)
        res = dict(l2=l2, inner=inner)
    else:
        l2, best = float(one["l2"]), (None, np.inf)
        for s in range(int(cfg.get("n_starts", 3))):
            c = pr.fit(train, l2, pr.start_from_one(one["theta"], 100 * int(cfg.get("seed", 0)) + s), it)
            best = c if c[1] < best[1] else best
        th, obj = pr.order(best[0], train), best[1]
        res = dict(l2=l2)
    b, t, q = pr.score(th)
    return dict(res, theta=th, objective=obj, logp_bin=b, logp_total=t, modes=q, test=test, problem=pr)


# ---------------------------------------------------------------------------------------------------------------------------
# Class-state SWIRL, as published: the state is the class of the current cell, the reward belongs to that class
# ---------------------------------------------------------------------------------------------------------------------------

def published_fold(ch, cfg, test, K):
    """swirl_ext EM on the same steps; actions = bins. Transitions between classes come from the training animals' drawn cells."""
    _, jnp = _jax()
    from naturenet.models.irl.swirl_ext import em_train_ext, swirl_eval
    from naturenet.models.irl.swirl_multiagent import sticky_init
    opt = cfg.get("published") or {}
    (cls,), _ = ch.class_array([opt.get("classes", "state")])
    train = ~test
    s0, alt = cls[:, 1], cls[:, 1:].reshape(ch.n, ch.B, ch.m)
    seen = np.unique(np.r_[s0, alt[ch.mask.reshape(alt.shape)]])
    new = np.zeros(int(cls.max()) + 1, int)
    new[seen] = np.arange(len(seen))
    s0, alt, S = new[s0], new[alt], len(seen)
    T = np.zeros((S, ch.B, S))
    i, b, j = np.nonzero(ch.mask.reshape(alt.shape) & train[:, None, None])
    np.add.at(T, (s0[i], b, alt[i, b, j]), 1)
    back = T.sum(0) + 1e-3                                              # rare (class, bin) pairs fall back on the bin average
    T += 5 * back / back.sum(1, keepdims=True)
    T[:, 0] = np.eye(S)
    T /= T.sum(2, keepdims=True)
    q = np.cumsum(ch.start) - 1
    pos = np.arange(ch.n) - np.flatnonzero(ch.start)[q]
    N, L = q[-1] + 1, pos.max() + 1
    xo, ao = np.zeros((N, L, 1, S)), np.zeros((N, L, 1, ch.B))
    xo[q, pos, 0, s0], ao[q, pos, 0, ch.bin] = 1, 1
    trs = np.array([train[np.flatnonzero(q == k)[0]] for k in range(N)])
    logpi0, log_Ps, Rs = sticky_init(K, S, int(cfg.get("seed", 0)))[:3]
    R0 = np.random.default_rng(int(cfg.get("seed", 0))).normal(0, 0.1 if K > 1 else 0, (K, 1, S))
    r = em_train_ext(logpi0, log_Ps, Rs, jnp.asarray(R0), T, xo[trs], ao[trs], iters=int(opt.get("em_iters", 15)) if K > 1 else 2,
                     trans=K > 1, tol=1e-5, num_iters=int(opt.get("mstep_iters", 50)) * (1 if K > 1 else 4))
    e = swirl_eval(r, T, xo, ao, paths=False)
    return dict(logp_bin=np.asarray(e["step_ll"])[q, pos], modes=np.asarray(e["gamma"])[q, pos], l2=np.nan, n_classes=S)


# ---------------------------------------------------------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------------------------------------------------------

def load(cfg):
    man = json.load(open(cfg["manifest"]))
    tab = join_tables(read_table(cfg.get("choices") or man["choices"]), cfg.get("join"))
    rc = man["ring_candidates"]
    req = cfg.get("require") or []
    lost = [c for c in req if c not in tab]
    if lost:
        print(f"WARNING: required columns not in the table, ignored: {lost}")
    ch = Choices(tab, rc["ring_edges_km"], [c for c in req if c in tab])
    if cfg.get("fold_by"):
        ch.fold = ch.first[cfg["fold_by"]].astype(str).to_numpy()
    print(f"{ch.n} steps of {len(set(ch.uid))} animals, {ch.B} bins; {ch.n_lost} of {ch.n_all} steps left out (not on mapped cells)")
    return ch


def usable_models(ch, cfg):
    out = {}
    for name, s in cfg["models"].items():
        lost = [c for c in s.get("classes") or [] if c not in ch.tab or not ch.tab[c].notna().any()]
        if lost:
            print(f"WARNING: model {name} skipped: no column {lost}")
            continue
        out[name] = s
    return out


def _key(ch, spec, cfg, extra):
    g = {k: (cfg.get("groups") or {}).get(k) for k in spec.get("reward") or []}
    x = ch.first[["stratum_id", "cell"]].to_numpy().sum(0).tolist()
    s = json.dumps([spec, g, extra, x, ch.n, cfg.get("switching"), cfg.get("n_folds"), cfg.get("seed"), cfg.get("l2_grid"), cfg.get("n_starts"),
                    cfg.get("max_iter"), sorted(cfg.get("require") or [])] + ([cfg["fold_by"]] if cfg.get("fold_by") else []), sort_keys=True, default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def _read(p, key):
    if not os.path.exists(p):
        return None
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files} if str(z["key"]) == key else None


def fit_all(cfg, K, force=False, ch=None, published=False):
    ch = ch or load(cfg)
    od = os.path.join(cfg["out_dir"], "fits")
    os.makedirs(od, exist_ok=True)
    models = {"published_swirl": dict(cfg.get("published") or {})} if published else usable_models(ch, cfg)
    if published and models["published_swirl"].get("classes", "state") not in ch.tab:
        print("WARNING: no class column; class-state SWIRL skipped")
        return
    for name, spec in models.items():
        for f, test in enumerate(folds_of(ch, cfg)):
            p = os.path.join(od, f"{name}_k{K}_f{f}.npz")
            key = _key(ch, spec, cfg, K)
            if not force and _read(p, key) is not None:
                continue
            if published:
                r = published_fold(ch, cfg, test, K)
            else:
                one = None
                if K > 1:
                    one = _read(os.path.join(od, f"{name}_k1_f{f}.npz"), _key(ch, spec, cfg, 1))
                    if one is None:
                        print(f"WARNING: {name}, fold {f}: no k = 1 fit; fitting it now")
                        one = fit_fold(ch, spec, cfg, test, 1)
                r = fit_fold(ch, spec, cfg, test, K, one)
            np.savez_compressed(p + ".tmp.npz", key=key, stratum_id=ch.sid, uid=ch.uid.astype(str), test=test,
                                **{k: np.asarray(v) for k, v in r.items() if k not in ("problem", "test", "inner", "stratum_id")})
            os.replace(p + ".tmp.npz", p)
            print(f"{name} k={K} fold {f}: held-out log p(bin) {r['logp_bin'][test].mean():.4f}  l2 {r['l2']}", flush=True)


def collect_scores(ch, cfg):
    """Long table of held-out scores and, per model, the filtered modes of every fold's fit on all steps."""
    od, folds = os.path.join(cfg["out_dir"], "fits"), folds_of(ch, cfg)
    specs = {**{m: (s, K) for m, s in usable_models(ch, cfg).items() for K in (0,)}, "published_swirl": (dict(cfg.get("published") or {}), 0)}
    rows, modes, l2 = [], {}, {}
    chance = -np.log1p(ch.rival.sum(1))
    for name, (spec, _) in specs.items():
        for K in cfg.get("k", [1, 2]):
            rs = [_read(os.path.join(od, f"{name}_k{K}_f{f}.npz"), _key(ch, spec, cfg, K)) for f in range(len(folds))]
            if any(r is None for r in rs):
                print(f"WARNING: {name} k={K}: {sum(r is None for r in rs)} of {len(folds)} folds missing; left out of the summary")
                continue
            b, t = np.full(ch.n, np.nan), np.full(ch.n, np.nan)
            for r, test in zip(rs, folds):
                b[test] = r["logp_bin"][test]
                t[test] = r["logp_total"][test] if "logp_total" in r else (r["logp_bin"] + chance)[test]
            rows.append(pd.DataFrame(dict(stratum_id=ch.sid, group=ch.fold, model=f"{name}_k{K}", bin=b, total=t, cell=t - b)))
            modes[f"{name}_k{K}"], l2[f"{name}_k{K}"] = [r["modes"] for r in rs], [float(r["l2"]) for r in rs]
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), modes, l2


def summarise(cfg, ch=None):
    ch = ch or load(cfg)
    sc, modes, l2 = collect_scores(ch, cfg)
    if sc.empty:
        print("WARNING: no finished fits; nothing to summarise")
        return None
    bt = cfg.get("bootstrap") or {}
    have = list(sc["model"].unique())
    folds = folds_of(ch, cfg)

    def gain(a, b, part):
        return grouped_bootstrap_gain(sc.rename(columns={part: "logp"}), a, b, int(bt.get("n", 1000)), int(bt.get("seed", 0)))
    models = {}
    for m in have:
        x = sc[sc["model"] == m]
        name, K = m.rsplit("_k", 1)
        e = dict(k=int(K), logp_bin=float(x["bin"].mean()), logp_cell=float(x["cell"].mean()), logp_total=float(x["total"].mean()), l2=l2[m])
        if int(K) > 1:
            q = np.stack(modes[m])                                     # (fold, step, mode)
            hard = q.argmax(2)
            own = np.zeros(ch.n, int)
            for f, t in enumerate(folds):
                own[t] = hard[f][t]
            cont = ~ch.start[1:]
            e.update(mode_share=[float((own == k).mean()) for k in range(int(K))],
                     mode_stay=[float((ch.bin[own == k] == 0).mean()) if (own == k).any() else np.nan for k in range(int(K))],
                     mode_change_rate=float((own[1:] != own[:-1])[cont].mean()) if cont.any() else np.nan,
                     fold_agreement=float(np.mean([(hard[a] == hard[b]).mean() for a in range(len(q)) for b in range(a)])))
        models[m] = e
    comp = {}

    def add(a, b):
        if a in have and b in have and a != b and f"{a}_vs_{b}" not in comp:
            g = {p: gain(a, b, p) for p in ("bin", "total")}
            t = g["total"] if "published_swirl" not in a else g["bin"]
            comp[f"{a}_vs_{b}"] = dict(gain_bin=g["bin"]["gain"], ci95_bin=g["bin"]["ci95"], gain_total=g["total"]["gain"],
                                       ci95_total=g["total"]["ci95"], passes=bool(t["ci95"][0] > 0 and t["gain"] >= MIN_GAIN),
                                       n_groups=t["n_groups"], n_strata=t["n_strata"])
    for m in have:
        name, K = m.rsplit("_k", 1)
        add(m, "stay_rate_k1")
        add(m, f"movement_k{K}")
        add(m, "movement_k1")
        if int(K) > 1:
            add(m, f"{name}_k1")
    for a, b in cfg.get("comparisons") or []:
        for K in cfg.get("k", [1, 2]):
            add(f"{a}_k{K}", f"{b}_k{K}")
    s = dict(n_steps=ch.n, n_steps_left_out=ch.n_lost, n_animals=len(set(ch.uid)), n_bins=ch.B, stay_share=float((ch.bin == 0).mean()),
             rule=f"passes = interval above 0 and gain of at least {MIN_GAIN} per step (total score; bin score for class-state SWIRL)",
             models=models, comparisons=comp)
    od = cfg["out_dir"]
    sc.to_parquet(os.path.join(od, "scores.parquet"), index=False)
    s["coefficients"] = coefficients(ch, cfg, od)
    with open(os.path.join(od, "small_swirl_summary.json.tmp"), "w") as f:
        json.dump(s, f, indent=1, default=float)
    os.replace(os.path.join(od, "small_swirl_summary.json.tmp"), os.path.join(od, "small_swirl_summary.json"))
    return s


def coefficients(ch, cfg, od):
    """coefficients.csv: movement, reward (per standard deviation) and switching terms per mode, mean and range over folds."""
    rows, folds = [], folds_of(ch, cfg)
    for name, spec in usable_models(ch, cfg).items():
        cols = ch.features(cfg.get("groups") or {}, spec.get("reward"))
        mv = sum((ch.move_names[t] for t in spec["move"]), [])
        _, vals = ch.class_array(spec.get("classes"))
        sw = [c for c in spec.get("switching", cfg.get("switching")) or [] if c in ch.tab] + ([] if spec.get("slow_days") else ["prev_stay"])
        for K in cfg.get("k", [1, 2]):
            rs = [_read(os.path.join(od, "fits", f"{name}_k{K}_f{f}.npz"), _key(ch, spec, cfg, K)) for f in range(len(folds))]
            if any(r is None for r in rs):
                continue
            ps = [_parts(r["theta"], (K, len(mv), len(cols), tuple(len(v) for v in vals), len(sw)))[0] for r in rs]
            for part, names in (("move", mv), ("w", [f if c is None else f"{f}_x_{c}" for f, c in cols])) + ((("S", sw),) if K > 1 else ()):
                v = np.stack([p[part] for p in ps])
                rows += [dict(model=name, k=K, mode=k, part={"move": "movement", "w": "reward", "S": "switch_into"}[part], term=n,
                              mean=v[:, k, j].mean(), low=v[:, k, j].min(), high=v[:, k, j].max()) for k in range(K) for j, n in enumerate(names)]
    p = os.path.join(od, "coefficients.csv")
    pd.DataFrame(rows).to_csv(p, index=False, float_format="%.4f")
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--k", type=int, action="append", default=[])
    ap.add_argument("--published", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    if not os.path.exists(cfg["manifest"]):
        raise SystemExit(f"no choice table: {cfg['manifest']}")
    ch = load(cfg)
    if a.published:
        for K in (cfg.get("published") or {}).get("k", [1, 2]):
            fit_all(cfg, K, a.force, ch, published=True)
    for K in a.k:
        fit_all(cfg, K, a.force, ch)
    if a.summary and summarise(cfg, ch) is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
