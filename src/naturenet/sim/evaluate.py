"""
Forecast-style evaluation of simulated ensembles against held-out trajectories on the lattice.

Per start (observed window) and horizon h (steps):
    endpoint_km     mean distance between simulated and observed positions at h
    mean_endpoint_km distance between the ensemble mean position and the observation
    energy_km       energy score  E|X - y| - 0.5 E|X - X'|  (proper multivariate score; lower is better)
    cover50 / cover90  observation inside the 50 / 90 % radial quantile of the ensemble around its mean
Pooled per horizon:
    disp_ks         KS statistic, observed vs simulated net displacement |x_h - x_0|
    occupancy_js    Jensen-Shannon divergence of lattice-cell occupancy (steps 1..h)
    cluster_js      Jensen-Shannon divergence of abstract-state occupancy (steps 1..h)
    blocked_rate    fraction of simulated steps that hit a boundary / barrier
    trapped_frac    fraction of simulated trajectories that do not move over their last min(h, 6) steps
``grouped_bootstrap`` resamples animals (groups) for per-start metrics and paired policy differences.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

DEFAULT_HORIZONS = (1, 6, 12, 24)


def js_divergence(p, q, eps=1e-12):
    p = np.asarray(p, float) + eps
    q = np.asarray(q, float) + eps
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def observed_windows(lattice, tracks, horizon, stride=None, min_len=2):
    """Lattice windows from regular tracks: (cells (n, H+1) with -1 padding, uid, group, start time)."""
    H = int(horizon)
    stride = stride or H
    rows, meta = [], []
    for uid, g in tracks.sort_values("timestamp").groupby("uid", sort=False):
        c = lattice.cell_of(g["latitude"].to_numpy(), g["longitude"].to_numpy())
        grp = g["group_id"].iloc[0] if "group_id" in g and pd.notna(g["group_id"].iloc[0]) else uid
        for i in range(0, max(len(c) - min_len + 1, 0), stride):
            w = c[i:i + H + 1]
            if len(w) < min_len or w[0] < 0:
                continue
            # stop at the first off-lattice fix
            bad = np.flatnonzero(w < 0)
            if len(bad):
                w = w[:bad[0]]
            if len(w) < min_len:
                continue
            rows.append(np.r_[w, np.full(H + 1 - len(w), -1)])
            meta.append((uid, str(grp), g["timestamp"].iloc[i]))
    if not rows:
        return np.zeros((0, H + 1), np.int64), pd.DataFrame(columns=["uid", "group", "t0"])
    return np.asarray(rows, np.int64), pd.DataFrame(meta, columns=["uid", "group", "t0"])


def energy_score(X, y):
    X = np.asarray(X, float)
    d1 = np.linalg.norm(X - y[None], axis=1).mean()
    d2 = np.linalg.norm(X[:, None] - X[None], axis=2).mean()
    return d1 - 0.5 * d2


def evaluate(lattice, rollouts, obs_cells, obs_meta, horizons=DEFAULT_HORIZONS, n_states=None):
    xy_all = lattice.xy_km
    per_start, pooled = [], []
    sims = rollouts.cells
    sid = rollouts.start_id
    n_states = n_states or int(max(lattice.state.max() + 1, 1))
    for h in horizons:
        if h >= sims.shape[1]:
            continue
        ok = obs_cells[:, h] >= 0
        disp_o, disp_s = [], []
        occ_o, occ_s = np.zeros(lattice.n_cells), np.zeros(lattice.n_cells)
        st_o, st_s = np.zeros(n_states), np.zeros(n_states)
        for i in np.flatnonzero(ok):
            S = sims[sid == i]
            if not len(S):
                continue
            y = xy_all(obs_cells[i, h])
            y0 = xy_all(obs_cells[i, 0])
            X = xy_all(S[:, h])
            mu = X.mean(0)
            r = np.linalg.norm(X - mu, axis=1)
            dy = np.linalg.norm(y - mu)
            per_start.append(dict(start=int(i), h=int(h), uid=obs_meta["uid"].iat[i], group=obs_meta["group"].iat[i],
                                  endpoint_km=float(np.linalg.norm(X - y, axis=1).mean()),
                                  mean_endpoint_km=float(dy), energy_km=float(energy_score(X, y)),
                                  cover50=bool(dy <= np.quantile(r, .5)), cover90=bool(dy <= np.quantile(r, .9))))
            disp_o.append(np.linalg.norm(y - y0))
            disp_s.extend(np.linalg.norm(X - y0, axis=1))
            oc = obs_cells[i, 1:h + 1]
            np.add.at(occ_o, oc[oc >= 0], 1.0)
            np.add.at(occ_s, S[:, 1:h + 1].ravel(), 1.0 / len(S))
            so = lattice.state[oc[oc >= 0]]
            np.add.at(st_o, so[(so >= 0) & (so < n_states)], 1.0)
            ss = lattice.state[S[:, 1:h + 1].ravel()]
            np.add.at(st_s, ss[(ss >= 0) & (ss < n_states)], 1.0 / len(S))
        m = min(h, 6)
        trapped = (sims[:, h - m + 1:h + 1] == sims[:, [h - m]]).all(1) if h >= 1 else np.zeros(len(sims), bool)
        pooled.append(dict(h=int(h), n_starts=int(len(disp_o)),
                           disp_ks=float(ks_2samp(disp_o, disp_s).statistic) if len(disp_o) > 1 else np.nan,
                           occupancy_js=js_divergence(occ_o, occ_s) if occ_o.sum() else np.nan,
                           cluster_js=js_divergence(st_o, st_s) if st_o.sum() else np.nan,
                           blocked_rate=float(rollouts.blocked[:, :h].mean()),
                           trapped_frac=float(trapped.mean())))
    return pd.DataFrame(per_start), pd.DataFrame(pooled)


def grouped_bootstrap(per_start, metric, n=1000, seed=0, by=("h",)):
    """Mean metric with a 95 % interval, resampling groups (animals / packs) with replacement."""
    rng = np.random.default_rng(seed)
    out = []
    for key, d in per_start.groupby(list(by)):
        g = d.groupby("group")[metric].agg(["sum", "size"])
        idx = rng.integers(0, len(g), size=(n, len(g)))
        boot = g["sum"].to_numpy()[idx].sum(1) / g["size"].to_numpy()[idx].sum(1)
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        row.update(metric=metric, mean=float(d[metric].mean()), lo=float(np.quantile(boot, .025)),
                   hi=float(np.quantile(boot, .975)), n_groups=int(len(g)))
        out.append(row)
    return pd.DataFrame(out)


def paired_difference(per_a, per_b, metric, n=1000, seed=0):
    """a - b per (start, h), grouped bootstrap interval (negative = a better for error-type metrics)."""
    j = per_a.merge(per_b, on=["start", "h", "group"], suffixes=("_a", "_b"))
    j["diff"] = j[f"{metric}_a"] - j[f"{metric}_b"]
    return grouped_bootstrap(j, "diff", n, seed)
