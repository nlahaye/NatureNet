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

More modes, and what they are for (plan 16)::

    measured_shared: {<as measured>, share_reward: measured}   # K modes that move differently but share ONE habitat reward;
                                          # its one-mode fit is that of the model named here. measured against measured_shared
                                          # at the same K = do the modes want different habitat?
    grow: true                            # K > 2: one more start, the K - 1 fit with its most used mode split in two
    max_iter_more: 600                    # iterations for K > 2
    reuse_from: <fits folder>             # or a list; finished fits with the same settings are copied instead of refitted
    k_of: {stay_rate: [1]}                # models with their own list instead of ``k``
    new_animals: <manifest>               # a second table with other animals: fit on all of ``manifest``, score only these

Variables added later (plan 17)::

    own_join: [layers_forest.parquet]     # files next to each choice table (keys stratum_id, alt_id), joined to that table
    added_groups: [forest]                # a model that uses one of these is skipped while its columns are missing, and is
                                          # fitted again when their values change; other fits are not touched

Terms for reading model types as lenses (plan 21)::

    constant_switching: true              # fixed switching rates (HMM step selection)
    start_from: measured                  # two modes from that one-mode fit, each with its own reward
    switching: [dark, ..., sn_here]       # this model's own switching columns
    plan: {discount: 0.5, steps: 3, neighbours: 12, reach_km: auto}   # plus the value of the next moves among the drawn cells,
                                          # weighted by the mode's own distance, turn (heading into the cell) and time terms;
                                          # kernel: false = every neighbour the same and no heading (the older flat look-ahead)
    actions: {places: 8}                  # map-free values per direction and staying, per place and season
    net: {hidden: 16}                     # a small network on the measured variables, added to the linear reward
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil

import numpy as np
import pandas as pd
import yaml

from naturenet.models.ssf.ring_candidates import KM_PER_DEG, N_SECTORS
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
        self.fold, self.new = self.uid, None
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
        if "kind_b" in f:                                     # two kinds of animals in one table (``pool``): own movement for the second
            b = f["kind_b"].to_numpy(float)[:, None, None]
            for k in list(out):
                out[f"{k}_by"], names[f"{k}_by"] = out[k] * b, [f"{n}_x_kind_b" for n in names[k]]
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


def _extra(sh):
    """((name, shape per mode), ...) of the optional terms, and (steps, discount) of planning or None."""
    return (sh[5] if len(sh) > 5 else ()), (sh[6] if len(sh) > 6 else None)


def mode_keys(sh):
    """Names of the parameter blocks that belong to each mode, in their order in the flat vector."""
    return ["move", "w"] + [f"c{j}" for j in range(len(sh[3]))] + [n for n, _ in _extra(sh)[0]]


def _parts(theta, sh):
    """Flat vector -> dict of arrays; sh = (K, P, F, class sizes, U[, extra terms, planning])."""
    K, P, F, nc, U = sh[:5]
    out, i = {}, 0
    for k, s in [("move", (K, P)), ("w", (K, F))] + [(f"c{j}", (K, n)) for j, n in enumerate(nc)] + \
            [(n, (K,) + tuple(e)) for n, e in _extra(sh)[0]] + \
            ([("pi", (K,)), ("A", (K, K)), ("S", (K, U))] if K > 1 else []):
        n = int(np.prod(s))
        out[k] = theta[i:i + n].reshape(s)
        i += n
    return out, i


def n_params(sh):
    K, P, F, nc, U = sh[:5]
    ex = sum(int(np.prod(e)) for _, e in _extra(sh)[0])
    return K * (P + F + sum(nc) + ex) + ((K + K * K + K * U) if K > 1 else 0)


def _emissions(p, d, sh):
    """(n, K) log p(bin) and log p(cell | bin)."""
    jax, jnp = _jax()
    K, P, F, nc, U = sh[:5]
    extra, plan = _extra(sh)
    n, B, m = d["open"].shape + (d["mask"].shape[1] // d["open"].shape[1],)
    eb, ec = [], []
    lse = jax.scipy.special.logsumexp
    for k in range(K):
        r = jnp.zeros(d["mask"].shape[:1] + (d["mask"].shape[1] + 1,), jnp.float32)
        if F:
            r = r + d["X"] @ p["w"][k].astype(jnp.float32)
        if "net_in" in p:                                   # flexible reward: a small network on the same variables, added
            h = jnp.tanh(d["X"] @ p["net_in"][k].astype(jnp.float32) + p["net_bias"][k].astype(jnp.float32))
            r = r + h @ p["net_out"][k].astype(jnp.float32)
        for j in range(len(nc)):
            r = r + jnp.concatenate([jnp.zeros(1), p[f"c{j}"][k]]).astype(jnp.float32)[d["cls"][j]]
        neg = jnp.float32(-1e9)
        if plan is not None:                                # value of the moves after this one, over the drawn cells around each cell
            steps, g = plan[:2]
            nb, ok = d["nb"], d["nb_ok"]
            ii = jnp.arange(r.shape[0])[:, None, None]
            if len(plan) > 2 and plan[2]:                   # next moves weighted by this mode's movement terms (with heading)
                lw = jnp.where(ok, _next_logw(p["move"][k].astype(jnp.float32), d, plan[2]), neg)
                lw = lw - lse(lw, axis=2, keepdims=True)
            else:                                           # flat: every neighbour the same, no heading
                lw = jnp.broadcast_to(-jnp.log(jnp.maximum(ok.sum(2), 1).astype(jnp.float32))[:, :, None], ok.shape)
            V = jnp.zeros_like(r)
            for _ in range(int(steps)):
                z = jnp.where(ok, (r + jnp.float32(g) * V)[ii, nb] + lw, neg)
                V = jnp.where(ok.any(2), lse(z, axis=2), 0.0)
            r = r + jnp.float32(g) * V
        alt = jnp.where(d["mask"], r[:, 1:], neg).reshape(n, B, m)
        cnt = jnp.maximum(d["mask"].reshape(n, B, m).sum(2), 1)
        u = d["M"] @ p["move"][k].astype(jnp.float32) + jax.scipy.special.logsumexp(alt, axis=2) - jnp.log(cnt.astype(jnp.float32))
        if "act" in p:                                      # map-free action values by place and season (HIQL-style)
            u = u + p["act"][k].astype(jnp.float32)[d["act_i"]][:, d["act_dir"]]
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
    pen = L2_MOVE * jnp.sum(p["move"] ** 2) + l2 * (jnp.sum(p["w"] ** 2) + sum(jnp.sum(p[f"c{j}"] ** 2) for j in range(len(sh[3])))
                                                   + sum(jnp.sum(p[n] ** 2) for n, _ in _extra(sh)[0]))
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


def tie_index(sh):
    """Position of every parameter in the vector of free ones when all modes share the reward (measured and class terms)."""
    K, P, F, nc, _ = sh[:5]
    ix, i, free = np.arange(n_params(sh)), K * P, K * P
    for n in (F, *nc):
        ix[i:i + K * n] = np.tile(np.arange(free, free + n), K)
        i, free = i + K * n, free + n
    ix[i:] = np.arange(free, free + len(ix) - i)
    return ix


def minimise(theta0, d, sh, l2, max_iter, tied=None):
    from scipy.optimize import minimize
    f = _value_grad()["f"]
    ix = np.arange(len(theta0)) if tied is None else tied

    def vg(x):
        v, g = f(x[ix], d, sh, float(l2))
        return float(v), np.bincount(ix, np.asarray(g, float))
    x0 = np.bincount(ix, theta0) / np.bincount(ix)
    r = minimize(vg, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=int(max_iter), maxcor=20, ftol=1e-8, gtol=1e-3))
    return r.x[ix], float(r.fun)


def switch_spec(spec, cfg):
    """(columns, use prev_stay) that move the switching. ``constant_switching``: none (fixed switching rates, as an HMM step selection)."""
    if spec.get("constant_switching"):
        return [], False
    return spec.get("switching", cfg.get("switching")), not spec.get("slow_days")


def extra_shapes(spec, F):
    """Shapes of the optional terms per mode: map-free action values (``actions``) and a small network (``net``)."""
    out = []
    if spec.get("actions"):
        out.append(("act", (int(spec["actions"].get("places", 8)) * 4, 1 + N_SECTORS)))
    if spec.get("net") and F:
        h = int(spec["net"].get("hidden", 16))
        out += [("net_in", (F, h)), ("net_bias", (h,)), ("net_out", (h,))]
    return tuple(out)


def plan_of(spec):
    """(steps, discount, movement terms) of looking ahead, or None. Discount 0 is the one-step reward. The next moves are weighted
    by the mode's own movement terms (distance ring, turn from the heading into the cell, time), unless ``kernel: false``: then all
    neighbours count the same and the look-ahead has no heading (the older, flat version, kept as a contrast)."""
    p = spec.get("plan")
    if not p or not float(p.get("discount", 0)):
        return None
    return int(p.get("steps", 3)), float(p["discount"]), (tuple(spec.get("move") or ()) if p.get("kernel", True) else ())


def actions(ch, opt, train):
    """(n,) place-season of each step and (B,) direction of each bin (0 = stay, then the sectors). Places: k-means of the training starts."""
    from scipy.cluster.vq import kmeans2
    f = ch.first
    xy = np.c_[f["lat_start"].to_numpy(float), f["lon_start"].to_numpy(float) * np.cos(np.deg2rad(f["lat_start"].to_numpy(float)))]
    P = int(opt.get("places", 8))
    tr = xy[train]
    cen, _ = kmeans2(tr[np.random.default_rng(int(opt.get("seed", 0))).permutation(len(tr))], P, minit="++", seed=int(opt.get("seed", 0)))
    place = np.argmin(((xy[:, None] - cen[None]) ** 2).sum(2), 1)
    season = (pd.DatetimeIndex(f["time_start"]).month.to_numpy() % 12) // 3              # DJF, MAM, JJA, SON
    return (place * 4 + season).astype(np.int32), np.r_[0, np.tile(np.arange(N_SECTORS) + 1, ch.R)].astype(np.int32)


def _cell_km(ch):
    """(n, C, 2) km north and east of every drawn cell and (n, 2) of the start of each step, around the start latitude."""
    km = lambda la, lo, la0: np.stack([la * KM_PER_DEG, lo * KM_PER_DEG * np.cos(np.deg2rad(la0))], -1)
    la, lo = ch.tab["latitude"].to_numpy(float), ch.tab["longitude"].to_numpy(float)
    la0 = ch.first["lat_start"].to_numpy(float)
    P = np.where((ch.row >= 0)[..., None], km(la[ch.row], lo[ch.row], la0[:, None]), np.nan)
    return P, km(la0, ch.first["lon_start"].to_numpy(float), la0)


NEXT_TERMS = ("ring", "persistence", "time", "clock")


def next_moves(ch, nb, terms):
    """Geometry of the move from each drawn cell to each of its neighbours, in the layout of ``Choices._movement``: distance ring
    (-1 = the same cell), cosines of the turn from the heading into the cell, and per cell whether it is the start cell (a stay)
    and log km from the start. Later moves keep the heading of the first (from the start), an approximation."""
    bad = set(terms) - set(NEXT_TERMS)
    if bad:
        raise ValueError(f"looking ahead with the movement terms: unknown terms {sorted(bad)}")
    P, S = _cell_km(ch)
    cell = ch.tab["cell"].to_numpy()
    cl = np.where(ch.row >= 0, cell[np.maximum(ch.row, 0)], -1)
    v = P - S[:, None]
    stay = cl == cl[:, 1:2]                                                  # column 1 is the stay alternative (start cell)
    head = np.arctan2(v[..., 1], v[..., 0])
    ii = np.arange(ch.n)[:, None, None]
    w = P[ii, nb] - P[:, :, None]
    dist = np.hypot(w[..., 0], w[..., 1])
    go = cl[ii, nb] != cl[:, :, None]
    ring = np.clip(np.searchsorted(ch.edges, np.nan_to_num(dist), side="right") - 1, 0, ch.R - 1)
    da = np.arctan2(w[..., 1], w[..., 0]) - head[:, :, None]
    f = ch.first
    out = dict(nm_ring=np.where(go, ring, -1).astype(np.int32), nm_cos=np.nan_to_num(np.cos(da)).astype(np.float32),
               nm_cos2=np.nan_to_num(np.cos(2 * da)).astype(np.float32), nm_ps=stay.astype(np.float32),
               nm_lp=np.log(np.clip(np.nan_to_num(np.hypot(v[..., 0], v[..., 1])), 0.05, None)).astype(np.float32),
               nm_mid=np.log((ch.edges[:-1] + ch.edges[1:]) / 2).astype(np.float32))
    for t, cs in (("time", ("dark", "season_sin", "season_cos")), ("clock", ("solar_sin24", "solar_cos24", "solar_sin12", "solar_cos12", "moon_dark"))):
        c = [x for x in cs if x in f]
        out[f"nm_{t}"] = np.stack([f[x].to_numpy(float) for x in c], 1).astype(np.float32) if c else np.zeros((ch.n, 0), np.float32)
    return out


def _next_logw(th, d, terms):
    """(n, C, J) log weight of each next move under one mode's movement parameters ``th`` (the terms of ``next_moves``)."""
    _, jnp = _jax()
    go = (d["nm_ring"] >= 0).astype(jnp.float32)
    st = 1 - go
    r = jnp.maximum(d["nm_ring"], 0)
    mid = d["nm_mid"][r] * go
    ps, lp = d["nm_ps"][:, :, None], d["nm_lp"][:, :, None]
    out, i = jnp.zeros(d["nm_ring"].shape, jnp.float32), 0
    for t in terms:
        if t == "ring":
            R = d["nm_mid"].shape[0]
            out, i = out + th[i:i + R][r] * go, i + R
        elif t == "persistence":
            a = d["nm_cos"] * go * (1 - ps)
            out = out + th[i] * a + th[i + 1] * d["nm_cos2"] * go * (1 - ps) + th[i + 2] * a * lp + th[i + 3] * st * ps + th[i + 4] * st * lp \
                + th[i + 5] * mid * lp
            i += 6
        else:
            x = d[f"nm_{t}"]
            for q in range(x.shape[1]):
                out, i = out + (th[i] * st + th[i + 1] * mid) * x[:, q][:, None, None], i + 2
    return out


def neighbours(ch, opt, train):
    """(n, C, J) the drawn cells of the same step that are nearest each cell and within reach (itself included), and the reach in km.
    Looking ahead uses only these cells: an approximation of the next move from each cell, not a full map."""
    J = int(opt.get("neighbours", 12))
    ok = ch.row >= 0
    P, S0 = _cell_km(ch)
    reach = opt.get("reach_km", "auto")
    if reach == "auto":                                                   # the median used step that moved
        s = np.hypot(*(P[:, 0] - S0).T)
        s = s[train & (s > 1e-3)]
        reach = float(np.median(s)) if len(s) else float(ch.edges[-1])
    J = min(J, ch.C)
    nb, good = np.zeros((ch.n, ch.C, J), np.int32), np.zeros((ch.n, ch.C, J), bool)
    for a in range(0, ch.n, 256):
        q = P[a:a + 256]
        d = np.sqrt(((q[:, :, None] - q[:, None]) ** 2).sum(-1))
        d = np.where(np.isfinite(d), d, np.inf)
        i = np.argsort(d, 2, kind="stable")[:, :, :J]
        nb[a:a + 256], good[a:a + 256] = i, np.take_along_axis(d, i, 2) <= reach
    good &= ok[..., None]
    return nb, good, float(reach)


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
        sw_names, stayed = switch_spec(spec, cfg)
        U, self.switch_names = ch.switching(sw_names, train, stayed)
        self.lead = next((j for j, (f, c) in enumerate(self.cols) if f == spec.get("order_by") and c is None), None)
        self.d = dict(X=jnp.asarray(X), cls=[jnp.asarray(c) for c in cls], M=jnp.asarray(M), U=jnp.asarray(U), mask=jnp.asarray(ch.mask),
                      open=jnp.asarray(ch.open), rival=jnp.asarray(ch.rival), bin=jnp.asarray(ch.bin), start=jnp.asarray(ch.start))
        self.sh = (K, M.shape[2], len(self.cols), tuple(len(v) for v in self.vals), U.shape[1])
        ex, plan = extra_shapes(spec, len(self.cols)), plan_of(spec)
        if ex or plan:
            self.sh = self.sh + (ex, plan)
        if spec.get("actions"):
            ai, ad = actions(ch, spec["actions"], train)
            self.d.update(act_i=jnp.asarray(ai), act_dir=jnp.asarray(ad))
        if plan:
            nb, ok, self.reach_km = neighbours(ch, spec["plan"], train)
            self.d.update(nb=jnp.asarray(nb), nb_ok=jnp.asarray(ok))
            if plan[2]:
                self.d.update({k: jnp.asarray(v) for k, v in next_moves(ch, nb, plan[2]).items()})
        if spec.get("slow_days"):
            st, hold = ch.slow(spec["slow_days"])
            self.d.update(start=jnp.asarray(st), hold=jnp.asarray(hold))
        self.move_names = sum((ch.move_names[t] for t in spec["move"]), [])
        self.has_reward = bool(self.cols or cn or ex)
        self.tied = tie_index(self.sh) if spec.get("share_reward") and K > 1 else None

    def zeros(self, seed=0):
        """Starting vector: zeros, except the input weights of a network (with zeros it would never move)."""
        th = np.zeros(n_params(self.sh))
        if "net_in" in dict(_extra(self.sh)[0]):
            p, _ = _parts(th, self.sh)
            p["net_in"] = np.random.default_rng(seed).normal(0, 0.5 / np.sqrt(max(self.sh[2], 1)), p["net_in"].shape)
            th = np.concatenate([np.asarray(p[a]).ravel() for a in p])
        return th

    def fit(self, train, l2, theta0, max_iter):
        d = dict(self.d, weight=np.asarray(train, float))
        if self.tied is None:
            return minimise(theta0, d, self.sh, l2, max_iter)
        # one reward for all modes: its K copies move together and are penalised once
        return minimise(theta0, d, self.sh, l2 / self.K, max_iter, self.tied)

    def score(self, theta):
        """(n,) log p(bin), log p(bin, cell), and (n, K) mode probabilities (each step from the past and that step)."""
        b, t, q = _value_grad()["e"](theta, self.d, self.sh)
        return np.asarray(b), np.asarray(t), np.exp(np.asarray(q))

    def start_from_one(self, theta1, seed):
        """Two or more modes from a one-mode fit: same reward plus noise, the first mode stays more and the last less."""
        rng = np.random.default_rng(seed)
        K, P, F, nc, U = self.sh[:5]
        p1, _ = _parts(np.asarray(theta1), (1,) + self.sh[1:])
        out = []
        for k in mode_keys(self.sh):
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

    def start_from_fewer(self, theta, used, seed):
        """K modes from a K - 1 fit: the most used mode is split into one that stays more and one that stays less."""
        rng = np.random.default_rng(seed)
        p, _ = _parts(np.asarray(theta), (self.K - 1,) + self.sh[1:])
        j = int(np.argmax(used))
        o = np.r_[np.arange(self.K - 1), j]
        q = {a: b[o].copy() for a, b in p.items()}
        q["A"] = q["A"][:, o]
        q["A"][[j, -1], [-1, j]] -= 2.0
        nr = self.ch.R
        for i, s in ((j, -0.5), (self.K - 1, 0.5)):
            q["move"][i, :nr] += s
            for a in q:
                if a == "w" or (a[0] == "c" and a[1:].isdigit()) or a in dict(_extra(self.sh)[0]):
                    q[a][i] = q[a][i] * (1 + rng.normal(0, 0.3, q[a][i].shape)) + rng.normal(0, 0.05, q[a][i].shape)
        return np.concatenate([q[a].ravel() for a in p])

    def order(self, theta, train):
        """Sort the modes by how often they stay (first = most), or by the weight of ``order_by`` (first = lowest)."""
        if self.K == 1:
            return theta
        p, _ = _parts(np.asarray(theta), self.sh)
        stay = [] if self.lead is None else list(-p["w"][:, self.lead])
        for k in range(self.K if self.lead is None else 0):
            q = {a: (b[k:k + 1] if a not in ("A", "S", "pi") else b) for a, b in p.items()}
            sh1 = (1,) + self.sh[1:]
            th = np.concatenate([q[a].ravel() for a in mode_keys(self.sh)])
            d0 = dict(self.d, bin=np.zeros(self.ch.n, int))
            stay.append(float(np.exp(np.asarray(_value_grad()["m"](th, d0, sh1)[0]))[train].mean()))
        o = np.argsort(stay)[::-1]
        q = {a: b[o] for a, b in p.items()}
        q.update(A=p["A"][o][:, o]) if self.K > 1 else None
        return np.concatenate([q[a].ravel() for a in p])


def folds_of(ch, cfg):
    if ch.new is not None:                                                # other animals: one fit on all the first ones
        return [ch.new]
    fs = group_folds(pd.Series(ch.fold), int(cfg.get("n_folds", 5)), int(cfg.get("seed", 0)))
    return [np.isin(ch.fold, list(f)) for f in fs]


def fit_fold(ch, spec, cfg, test, K, one=None, fewer=None):
    """Fit on the steps outside ``test``. ``one`` = the k = 1 result of the same fold (needed for K > 1), ``fewer`` = that of K - 1."""
    train = ~test
    grid = [float(x) for x in cfg.get("l2_grid", [1, 10, 100])]
    it = int(cfg.get("max_iter", 300))
    pr = Problem(ch, spec, cfg, train, K)
    if K == 1:
        l2, inner = grid[0], {}
        if pr.has_reward and len(grid) > 1:
            u = sorted(set(ch.fold[train]))
            hold = np.isin(ch.fold, list(np.random.default_rng(int(cfg.get("seed", 0)) + 1).permutation(u)[:max(1, len(u) // 4)]))
            th = pr.zeros(int(cfg.get("seed", 0)))
            for g in sorted(grid, reverse=True):                          # strong to weak, each started from the one before
                th, _ = pr.fit(train & ~hold, g, th, it)
                inner[g] = float(pr.score(th)[1][train & hold].mean())
            l2 = max(inner, key=inner.get)
        th, obj = pr.fit(train, l2, pr.zeros(int(cfg.get("seed", 0))), it)
        res = dict(l2=l2, inner=inner)
    else:
        l2, best, seed = float(one["l2"]), (None, np.inf), 100 * int(cfg.get("seed", 0))
        it = int(cfg.get("max_iter_more", it)) if K > 2 else it
        starts = [pr.start_from_one(one["theta"], seed + s) for s in range(int(cfg.get("n_starts", 3)))]
        if fewer is not None:
            starts.append(pr.start_from_fewer(fewer["theta"], fewer["modes"][train].mean(0), seed + 50))
        for x in starts:
            c = pr.fit(train, l2, x, it)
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

def join_own(tab, manifest, files):
    """Columns from the files next to a choice table (keys stratum_id, alt_id)."""
    d = os.path.dirname(manifest)
    return join_tables(tab, [dict(path=os.path.join(d, f), keys=["stratum_id", "alt_id"]) for f in files or []])


def add_animals(tab, manifest, edges_km, own=()):
    """The table with those of a second one below it, and the names of the added animals."""
    man = json.load(open(manifest))
    if list(man["ring_candidates"]["ring_edges_km"]) != list(edges_km):
        raise ValueError(f"{manifest} has other distance rings than the first table")
    x = join_own(read_table(man["choices"]), manifest, own)
    uids = set(x["uid"].astype(str))
    both = uids & set(tab["uid"].astype(str))
    if both:
        raise ValueError(f"{len(both)} animals are in both tables, e.g. {sorted(both)[:3]}; they would not be new")
    for c in ("stratum_id", "seq_id"):
        x[c] += int(tab[c].max()) + 2                                     # a free number in between: no run crosses the border
    return pd.concat([tab, x], ignore_index=True), uids


def load(cfg):
    """Optional: ``new_animals`` (a second table, scored but not fitted), ``new_uids`` (the same from one table: animals whose name matches
    this pattern are scored, all others fitted), ``pool`` (a second table fitted together with the first; columns kind_a / kind_b mark
    the first / second, and the movement terms get a ``_by`` version of their own for the second)."""
    man = json.load(open(cfg["manifest"]))
    tab = read_table(cfg.get("choices") or man["choices"])
    tab = join_own(tab, cfg["manifest"], cfg.get("own_join"))
    rc, uids = man["ring_candidates"], None
    if cfg.get("pool"):
        tab, second = add_animals(tab, cfg["pool"], rc["ring_edges_km"], cfg.get("own_join"))
        tab["kind_b"] = tab["uid"].astype(str).isin(second).astype(np.float32)
        tab["kind_a"] = 1 - tab["kind_b"]
    if cfg.get("new_animals"):
        tab, uids = add_animals(tab, cfg["new_animals"], rc["ring_edges_km"], cfg.get("own_join"))
    if cfg.get("new_uids"):
        if uids:
            raise ValueError("give new_animals or new_uids, not both")
        every = tab["uid"].astype(str).unique()
        uids = {u for u in every if re.search(cfg["new_uids"], u)}
        if not uids or len(uids) == len(every):
            raise ValueError(f"new_uids {cfg['new_uids']!r} matches {len(uids)} of {len(every)} animals")
    tab = join_tables(tab, cfg.get("join"))
    req = cfg.get("require") or []
    lost = [c for c in req if c not in tab]
    if lost:
        print(f"WARNING: required columns not in the table, ignored: {lost}")
    ch = Choices(tab, rc["ring_edges_km"], [c for c in req if c in tab])
    if cfg.get("fold_by"):
        ch.fold = ch.first[cfg["fold_by"]].astype(str).to_numpy()
    if uids is not None:
        ch.new = np.isin(ch.uid, sorted(uids))
        print(f"fitted on {len(set(ch.uid[~ch.new]))} animals, scored on {len(set(ch.uid[ch.new]))} others")
    print(f"{ch.n} steps of {len(set(ch.uid))} animals, {ch.B} bins; {ch.n_lost} of {ch.n_all} steps left out (not on mapped cells)")
    return ch


def added_columns(spec, cfg):
    """Columns of the ``added_groups`` a model uses."""
    out = set()
    for g in set(cfg.get("added_groups") or []) & set(spec.get("reward") or []):
        s = (cfg.get("groups") or {}).get(g) or []
        out |= set(s) | (set(sum(map(list, s.values()), [])) if isinstance(s, dict) else set())
    return sorted(out)


def usable_models(ch, cfg):
    out = {}
    for name, s in cfg["models"].items():
        lost = [c for c in added_columns(s, cfg) if c not in ch.tab or not ch.tab[c].notna().any()]
        if lost:
            print(f"WARNING: model {name} skipped: no values for {lost}")
            continue
        lost = [c for c in s.get("classes") or [] if c not in ch.tab or not ch.tab[c].notna().any()]
        if lost:
            print(f"WARNING: model {name} skipped: no column {lost}")
            continue
        out[name] = s
    return out


def _content(ch, cols):
    """Sums of the added columns, so a fit is not reused after their values changed."""
    if not cols:
        return []
    if not hasattr(ch, "sums"):
        ch.sums = {}
    for c in cols:
        if c not in ch.sums:
            v = ch.tab[c].to_numpy(float) if c in ch.tab else np.zeros(0)
            f = np.isfinite(v)
            ch.sums[c] = [int(f.sum()), f"{np.sum(v[f] * (1 + np.flatnonzero(f) % 97)):.6g}"]
    return [[c, ch.sums[c]] for c in cols]


def _key(ch, spec, cfg, extra):
    g = {k: (cfg.get("groups") or {}).get(k) for k in spec.get("reward") or []}
    x = ch.first[["stratum_id", "cell"]].to_numpy().sum(0).tolist()
    s = json.dumps([spec, g, extra, x, ch.n, cfg.get("switching"), cfg.get("n_folds"), cfg.get("seed"), cfg.get("l2_grid"), cfg.get("n_starts"),
                    cfg.get("max_iter"), sorted(cfg.get("require") or [])] + ([cfg["fold_by"]] if cfg.get("fold_by") else [])
                   + ([bool(cfg.get("grow")), cfg.get("max_iter_more")] if extra > 2 and (cfg.get("grow") or cfg.get("max_iter_more")) else [])
                   + (["new_animals"] if cfg.get("new_animals") else []) + ([f"new_uids {cfg['new_uids']}"] if cfg.get("new_uids") else [])
                   + (["pool"] if cfg.get("pool") else []) + _content(ch, added_columns(spec, cfg)), sort_keys=True, default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def _read(p, key):
    if not os.path.exists(p):
        return None
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files} if str(z["key"]) == key else None


def ks_of(cfg, name, spec, ks=None):
    """Numbers of modes of one model: ``k``, or its own list in ``k_of``. One mode with a shared reward is the plain model."""
    ks = (cfg.get("k_of") or {}).get(name) or ks or cfg.get("k", [1, 2])
    return [k for k in ks if k > 1 or not (spec.get("share_reward") or spec.get("start_from"))]


def one_mode_name(cfg, name, spec):
    """(name, spec) of the model whose one-mode fit starts this one: itself, or the one it shares the reward design with
    (``share_reward``), or the one-mode model it only starts from, each mode then with its own reward (``start_from``)."""
    b = spec.get("share_reward") or spec.get("start_from")
    if not b:
        return name, spec
    skip = ("share_reward", "start_from", "switching", "constant_switching")   # how modes switch does not matter with one mode
    if b not in cfg["models"] or {k: v for k, v in spec.items() if k not in skip} != {k: v for k, v in cfg["models"][b].items() if k not in skip[2:]}:
        raise ValueError(f"model {name}: share_reward / start_from must name a model with the same terms")
    return b, cfg["models"][b]


def fit_all(cfg, K, force=False, ch=None, published=False, only=(), only_folds=()):
    ch = ch or load(cfg)
    od = os.path.join(cfg["out_dir"], "fits")
    os.makedirs(od, exist_ok=True)
    models = {"published_swirl": dict(cfg.get("published") or {})} if published else usable_models(ch, cfg)
    if published and models["published_swirl"].get("classes", "state") not in ch.tab:
        print("WARNING: no class column; class-state SWIRL skipped")
        return
    if set(only) - set(models):
        print(f"WARNING: no such model: {sorted(set(only) - set(models))}")
    for name, spec in models.items():
        if (only and name not in only) or (not published and K not in ks_of(cfg, name, spec, [K])):
            continue
        for f, test in enumerate(folds_of(ch, cfg)):
            if only_folds and f not in only_folds:
                continue
            p = os.path.join(od, f"{name}_k{K}_f{f}.npz")
            key = _key(ch, spec, cfg, K)
            if not force and _read(p, key) is not None:
                continue
            src = cfg.get("reuse_from") or []
            olds = [os.path.join(d, os.path.basename(p)) for d in ([src] if isinstance(src, str) else src)]
            old = None if force else next((o for o in olds if _read(o, key) is not None), None)
            if old:
                shutil.copyfile(old, p + ".tmp")
                os.replace(p + ".tmp", p)
                print(f"{name} k={K} fold {f}: copied from {old}")
                continue
            if published:
                r = published_fold(ch, cfg, test, K)
            else:
                one = fewer = None
                if K > 1:
                    n1, s1 = one_mode_name(cfg, name, spec)
                    one = _read(os.path.join(od, f"{n1}_k1_f{f}.npz"), _key(ch, s1, cfg, 1))
                    if one is None:
                        print(f"WARNING: {name}, fold {f}: no k = 1 fit; fitting it now")
                        one = fit_fold(ch, s1, cfg, test, 1)
                if K > 2 and cfg.get("grow"):
                    fewer = _read(os.path.join(od, f"{name}_k{K - 1}_f{f}.npz"), _key(ch, spec, cfg, K - 1))
                    if fewer is None:
                        print(f"WARNING: {name}, fold {f}: no k = {K - 1} fit to start from")
                r = fit_fold(ch, spec, cfg, test, K, one, fewer)
            np.savez_compressed(p + ".tmp.npz", key=key, stratum_id=ch.sid, uid=ch.uid.astype(str), test=test,
                                **{k: np.asarray(v) for k, v in r.items() if k not in ("problem", "test", "inner", "stratum_id")})
            os.replace(p + ".tmp.npz", p)
            print(f"{name} k={K} fold {f}: held-out log p(bin) {r['logp_bin'][test].mean():.4f}  l2 {r['l2']}", flush=True)


def collect_scores(ch, cfg):
    """Long table of held-out scores and, per model, the filtered modes of every fold's fit on all steps."""
    od, folds = os.path.join(cfg["out_dir"], "fits"), folds_of(ch, cfg)
    specs = {m: (s, 0) for m, s in usable_models(ch, cfg).items()}
    if cfg.get("published"):
        specs["published_swirl"] = (dict(cfg["published"]), 0)
    rows, modes, l2 = [], {}, {}
    chance = -np.log1p(ch.rival.sum(1))
    for name, (spec, _) in specs.items():
        for K in ks_of(cfg, name, spec) if name != "published_swirl" else cfg.get("k", [1, 2]):
            rs = [_read(os.path.join(od, f"{name}_k{K}_f{f}.npz"), _key(ch, spec, cfg, K)) for f in range(len(folds))]
            if any(r is None for r in rs):
                print(f"WARNING: {name} k={K}: {sum(r is None for r in rs)} of {len(folds)} folds missing; left out of the summary")
                continue
            b, t = np.full(ch.n, np.nan), np.full(ch.n, np.nan)
            for r, test in zip(rs, folds):
                b[test] = r["logp_bin"][test]
                t[test] = r["logp_total"][test] if "logp_total" in r else (r["logp_bin"] + chance)[test]
            d = pd.DataFrame(dict(stratum_id=ch.sid, group=ch.fold, model=f"{name}_k{K}", bin=b, total=t, cell=t - b))
            rows.append(d if ch.new is None else d[ch.new])
            modes[f"{name}_k{K}"], l2[f"{name}_k{K}"] = [r["modes"] for r in rs], [float(r["l2"]) for r in rs]
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), modes, l2


def same_mode(a, b, K):
    """Share of steps two fits put in the same mode; with more than two modes the numbering is matched first."""
    if K <= 2:
        return float((a == b).mean())
    from scipy.optimize import linear_sum_assignment
    c = np.zeros((K, K))
    np.add.at(c, (a, b), 1)
    i, j = linear_sum_assignment(-c)
    return float(c[i, j].sum() / len(a))


def choose_k(gain, ks):
    """Go through K from low to high; a larger K replaces the chosen one only when it passes the keep rule against it."""
    ks = sorted(ks)
    best, steps = ks[0], {}
    for K in ks[1:]:
        g = gain(K, best)
        ok = bool(g["ci95"][0] > 0 and g["gain"] >= MIN_GAIN)
        steps[f"{K}_vs_{best}"] = dict(gain_total=g["gain"], ci95_total=g["ci95"], passes=ok)
        best = K if ok else best
    return dict(chosen_k=best, highest_k_tried=ks[-1], still_rising=bool(best == ks[-1]), steps=steps)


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
    models, ok = {}, np.ones(ch.n, bool) if ch.new is None else ch.new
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
            cont = ~ch.start[1:] & ok[1:]
            e.update(mode_share=[float((own[ok] == k).mean()) for k in range(int(K))],
                     mode_stay=[float((ch.bin[ok & (own == k)] == 0).mean()) if (ok & (own == k)).any() else np.nan for k in range(int(K))],
                     mode_change_rate=float((own[1:] != own[:-1])[cont].mean()) if cont.any() else np.nan,
                     fold_agreement=float(np.mean([same_mode(hard[a], hard[b], int(K)) for a in range(len(q)) for b in range(a)]))
                     if len(q) > 1 else np.nan)
            e["smallest_mode_share"] = min(e["mode_share"])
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
            add(m, f"{name}_k{int(K) - 1}")
    for a, b in cfg.get("comparisons") or []:
        for K in cfg.get("k", [1, 2]):
            add(f"{a}_k{K}", f"{b}_k{K}")
    s = dict(n_steps=ch.n, n_steps_left_out=ch.n_lost, n_animals=len(set(ch.uid)), n_bins=ch.B, stay_share=float((ch.bin == 0).mean()),
             rule=f"passes = interval above 0 and gain of at least {MIN_GAIN} per step (total score; bin score for class-state SWIRL)",
             models=models, comparisons=comp)
    ks = {n: [int(m.rsplit("_k", 1)[1]) for m in have if m.rsplit("_k", 1)[0] == n] for n in dict.fromkeys(m.rsplit("_k", 1)[0] for m in have)}
    s["choice_of_k"] = {n: choose_k(lambda a, b, n=n: gain(f"{n}_k{a}", f"{n}_k{b}", "total"), v) for n, v in ks.items() if len(v) > 1}
    if ch.new is not None:
        g = ch.first["group_id"].astype(str).to_numpy() if "group_id" in ch.first else np.full(ch.n, "")
        s.update(n_steps=int(ok.sum()), n_animals=len(set(ch.uid[ok])), stay_share=float((ch.bin[ok] == 0).mean()), n_animals_fitted=len(set(ch.uid[~ok])),
                 n_animals_from_fitted_groups=len(set(ch.uid[ok & np.isin(g, np.unique(g[~ok]))])) if "group_id" in ch.first else None)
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
        names, stayed = switch_spec(spec, cfg)
        sw = [c for c in names or [] if c in ch.tab] + (["prev_stay"] if stayed else [])
        for K in ks_of(cfg, name, spec):
            rs = [_read(os.path.join(od, "fits", f"{name}_k{K}_f{f}.npz"), _key(ch, spec, cfg, K)) for f in range(len(folds))]
            if any(r is None for r in rs):
                continue
            sh = (K, len(mv), len(cols), tuple(len(v) for v in vals), len(sw))
            ex, plan = extra_shapes(spec, len(cols)), plan_of(spec)
            ps = [_parts(r["theta"], sh + ((ex, plan) if ex or plan else ()))[0] for r in rs]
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
    ap.add_argument("--model", action="append", default=[], help="fit only these models (default: all)")
    ap.add_argument("--fold", type=int, action="append", default=[], help="fit only these folds, to run folds side by side")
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
        fit_all(cfg, K, a.force, ch, only=a.model, only_folds=a.fold)
    if a.summary and summarise(cfg, ch) is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
