"""
Why do cluster states predict movement worse than the variables they were built from? Read-only diagnostics.

    python -m naturenet.environment.state_diagnostics -y naturenet-terrestrial-studies/config/diagnostics/state_diagnostics.yaml

Input: the space-time sample of ``state_cube`` and the choice tables of ``models.ssf.choice_features``. One CSV each:

``occupancy``       states in use, effective number (exp of the entropy), share of the largest
``channel_r2``      share of each channel's variance explained by the state (eta squared), over the sample
``variance_parts``  share of variance between places, seasons and years, their interactions and the rest, for every
                    channel and for the state itself (indicator variance), so the two can be compared
``turnover``        how often a cell changes state between scenes, how often it flips straight back, the rate across New
                    Year against the rest of the year, and how much each channel moved when the state changed
``states``          per state: share, cells, years, most common year / month share, channel means (z scores)
``choice_sets``     per species and step length: distinct states among the alternatives, sets with one state only
``choice_r2``       share of each channel's variance *within choice sets* that the state means keep. This is what a
                    choice model can use; it can be far below channel_r2, and is negative when states mislead
``patches``         chance-corrected probability that two cells a given distance apart share a state

Config: ``cube``, ``states`` (as in state_cube, for patches), ``env_meta_json``, ``tables: {wolves: ...}``,
``n_patch_scenes: 12``, ``out_dir``.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from .state_cube import read_state

META = ("t", "date", "year", "month", "cell", "group", "row", "col", "state")


def eta2(X, lab):
    """Share of each column's variance between the groups ``lab``; NaN for constant columns."""
    X = np.asarray(X, np.float64)
    u, code = np.unique(lab, return_inverse=True)
    n = np.bincount(code).astype(float)
    X = X - X.mean(0)
    tot = (X ** 2).sum(0)
    btw = sum_by(X, code, len(u)) ** 2 / n[:, None]
    return np.where(tot > 1e-9 * len(X), btw.sum(0) / np.where(tot > 0, tot, 1), np.nan)


def sum_by(X, code, k):
    return np.stack([np.bincount(code, X[:, j], minlength=k) for j in range(X.shape[1])], axis=1)


def _codes(d, cols):
    return d.groupby(cols, sort=False).ngroup().to_numpy()


def variance_parts(d, channels, state="state"):
    """Variance of every channel and of the state split into place, season (month), year, their pairs and the rest."""
    fac = dict(place=["cell"], season=["month"], year=["year"], place_season=["cell", "month"],
               place_year=["cell", "year"], season_year=["month", "year"])
    X = d[channels].to_numpy(np.float64)
    X = X - X.mean(0)
    tot = (X ** 2).sum(0)
    s = pd.factorize(d[state])[0]
    n, K = len(d), s.max() + 1
    base = (np.bincount(s).astype(float) ** 2).sum() / n
    st_tot = n - base
    ss = {}
    for name, cols in fac.items():
        c = _codes(d, cols)
        m = np.bincount(c).astype(float)
        num = (sum_by(X, c, len(m)) ** 2 / m[:, None]).sum(0)
        joint, cnt = np.unique(c.astype(np.int64) * K + s, return_counts=True)
        ss[name] = np.r_[num, (cnt.astype(float) ** 2 / m[joint // K]).sum() - base]
    t = np.r_[tot, st_tot]
    for ab in ("place_season", "place_year", "season_year"):
        a, b = ab.split("_")
        ss[ab] = ss[ab] - ss[a] - ss[b]
    out = pd.DataFrame({k: v / np.where(t > 1e-9 * n, t, np.nan) for k, v in ss.items()})
    out["rest"] = 1 - out.sum(axis=1)
    out.insert(0, "variable", list(channels) + ["STATE"])
    return out[np.isfinite(out["place"])]


def balanced(d, min_share=0.9):
    """Cells with a state in at least ``min_share`` of the scenes, so the parts of variance_parts add up."""
    n = d.groupby("cell")["t"].nunique()
    k = d[d["cell"].isin(n.index[n >= min_share * d["t"].nunique()])]
    return k if len(k) else d


def turnover(d, channels):
    d = d.sort_values(["cell", "t"])
    order = {t: i for i, t in enumerate(np.sort(d["t"].unique()))}
    pos, cell, s = d["t"].map(order).to_numpy(), d["cell"].to_numpy(), d["state"].to_numpy()
    ok = (cell[1:] == cell[:-1]) & (pos[1:] - pos[:-1] == 1)
    ch = ok & (s[1:] != s[:-1])
    ny = d["year"].to_numpy()[1:] != d["year"].to_numpy()[:-1]
    ok3 = ok[1:] & ok[:-1]
    flip = ok3 & (s[2:] == s[:-2]) & (s[1:-1] != s[:-2])
    X = d[channels].to_numpy(float)
    dx = np.abs(np.diff(X, axis=0)) / np.where(X.std(0) > 0, X.std(0), np.nan)
    row = dict(n_pairs=int(ok.sum()), change_rate=ch.sum() / max(ok.sum(), 1),
               change_rate_new_year=(ch & ny).sum() / max((ok & ny).sum(), 1),
               change_rate_other=(ch & ~ny).sum() / max((ok & ~ny).sum(), 1),
               flip_back_share=flip.sum() / max((ok3 & ch[:-1]).sum(), 1))
    mv = pd.DataFrame(dict(variable=channels, move_sd_when_changed=dx[ch].mean(0) if ch.any() else np.nan,
                           move_sd_when_same=dx[ok & ~ch].mean(0) if (ok & ~ch).any() else np.nan))
    return row, mv


def state_table(d, channels):
    Z = d[channels]
    sd = Z.std().replace(0, np.nan)
    g = d.groupby("state")
    out = pd.DataFrame(dict(share=g.size() / len(d), cells=g["cell"].nunique(), years=g["year"].nunique(),
                            top_year_share=g["year"].agg(lambda x: x.value_counts(normalize=True).iat[0]),
                            top_month_share=g["month"].agg(lambda x: x.value_counts(normalize=True).iat[0])))
    return out.join(((g[channels].mean() - Z.mean()) / sd).add_prefix("z_")).reset_index() \
        .sort_values("share", ascending=False)


def choice_tables(name, tab, cube, channels):
    """(choice_sets rows, choice_r2 rows) for one choice table; state means come from the space-time sample."""
    ch = [c for c in channels if c in tab]
    tab = tab[tab["state"].notna() & np.isfinite(tab[ch]).all(axis=1)]
    tab = tab[tab.groupby("stratum_id")["alt_id"].transform("size") > 1]
    n_state = tab.groupby("stratum_id")["state"].nunique()
    n_alt = tab.groupby("stratum_id").size()
    sl = tab[tab["chosen"] == 1].set_index("stratum_id")["sl"].reindex(n_state.index)
    q = pd.qcut(sl, 3, labels=["short", "medium", "long"], duplicates="drop") if sl.nunique() > 3 else sl * 0
    d = pd.DataFrame(dict(n_state=n_state, n_alt=n_alt, sl=sl, steps=q.astype(object)))
    rows = [dict(species=name, steps=k, n_sets=len(g), median_step_km=g["sl"].median(), mean_alternatives=g["n_alt"].mean(),
                 mean_states=g["n_state"].mean(), one_state_share=float((g["n_state"] == 1).mean()))
            for k, g in [("all", d)] + list(d.groupby("steps", observed=True))]
    mu = cube.groupby("state")[ch].mean()
    H = mu.reindex(tab["state"].astype(int)).to_numpy()
    keep = np.isfinite(H).all(1)
    X, H, code = tab[ch].to_numpy(float)[keep], H[keep], pd.factorize(tab["stratum_id"].to_numpy()[keep])[0]
    n = np.bincount(code).astype(float)[:, None]
    Xw, Hw = (V - (sum_by(V, code, len(n)) / n)[code] for V in (X, H))
    tot, res = (Xw ** 2).sum(0), ((Xw - Hw) ** 2).sum(0)
    r2 = pd.DataFrame(dict(species=name, variable=ch, within_set_variance_share=tot / np.maximum(((X - X.mean(0)) ** 2).sum(0), 1e-12),
                           kept_by_state=np.where(tot > 1e-9 * len(X), 1 - res / np.maximum(tot, 1e-12), np.nan)))
    return rows, r2


def patches(spec, ts, res_deg, lat_mid, lags=(1, 2, 4, 8, 16, 32)):
    acc = {}
    for t in ts:
        s = read_state(spec, t)
        if s is None:
            continue
        v = s[s >= 0]
        if not len(v):
            continue
        p0 = ((np.unique(v, return_counts=True)[1] / len(v)) ** 2).sum()
        for h in lags:
            for ax, km in ((0, res_deg * 111.195), (1, res_deg * 111.195 * np.cos(np.deg2rad(lat_mid)))):
                if s.shape[ax] <= h:
                    continue
                a, b = (s[h:], s[:-h]) if ax == 0 else (s[:, h:], s[:, :-h])
                m = (a >= 0) & (b >= 0)
                if m.any():
                    acc.setdefault((h, "north-south" if ax == 0 else "east-west", h * km), []).append(
                        ((a[m] == b[m]).mean() - p0) / (1 - p0))
    return pd.DataFrame([dict(cells=k[0], direction=k[1], distance_km=k[2], same_state=np.mean(v), n_scenes=len(v))
                         for k, v in acc.items()])


def run(cfg, force=False):
    od = cfg["out_dir"]
    done = os.path.join(od, "summary.json")
    if os.path.exists(done) and not force:
        print(f"exists: {done}")
        return json.load(open(done))
    if not os.path.exists(cfg["cube"]):
        print(f"WARNING: {cfg['cube']} not found; nothing written")
        return None
    os.makedirs(od, exist_ok=True)
    cube = pd.read_parquet(cfg["cube"])
    ch = [c for c in cube.columns if c not in META]
    n0 = len(cube)
    cube = cube[(cube["state"] >= 0) & np.isfinite(cube[ch]).all(axis=1)]
    if cube.empty:
        print("WARNING: no cell of the sample has a state; nothing written")
        return None
    occ, r2, vp, to, mv = [], [], [], [], []
    for g, d in [("all", cube)] + list(cube.groupby("group")):
        p = d["state"].value_counts(normalize=True).to_numpy()
        occ.append(dict(group=g, n_rows=len(d), states_used=len(p), states_over_0p2pct=int((p >= 0.002).sum()),
                        effective_states=float(np.exp(-(p * np.log(p)).sum())), largest_share=float(p[0]),
                        states_for_90pct=int(np.searchsorted(np.cumsum(p), 0.9) + 1)))
        r2.append(pd.DataFrame(dict(group=g, variable=ch, r2=eta2(d[ch], d["state"]))))
        if g != "all":
            vp.append(variance_parts(balanced(d), ch).assign(group=g))
        a, b = turnover(d, ch)
        to.append(dict(group=g, **a))
        mv.append(b.assign(group=g))
    w = lambda d, n: d.to_csv(os.path.join(od, n + ".csv"), index=False)
    w(pd.DataFrame(occ), "occupancy"), w(pd.concat(r2), "channel_r2"), w(pd.concat(vp), "variance_parts")
    w(pd.DataFrame(to), "turnover"), w(pd.concat(mv), "turnover_channels"), w(state_table(cube, ch), "states")
    cs, cr = [], []
    for name, p in (cfg.get("tables") or {}).items():
        if not os.path.exists(p):
            print(f"WARNING: choice table not found, skipping {name}: {p}")
            continue
        a, b = choice_tables(name, pd.read_parquet(p), cube, ch)
        cs += a
        cr.append(b)
    if cs:
        w(pd.DataFrame(cs), "choice_sets"), w(pd.concat(cr), "choice_r2")
    if cfg.get("states"):
        g = json.load(open(cfg["env_meta_json"]))["grid"]
        ts = np.sort(cube["t"].unique())
        ts = ts[np.unique(np.linspace(0, len(ts) - 1, int(cfg.get("n_patch_scenes", 12))).astype(int))]
        w(patches(cfg["states"], ts, float(g["res_deg"]), float(np.mean(g["lat_bounds"]))), "patches")
    summ = dict(n_rows=n0, share_with_state=len(cube) / n0, **{k: v for k, v in occ[0].items() if k not in ("group", "n_rows")},
                median_channel_r2=float(np.nanmedian(r2[0]["r2"])),
                **{k: v for k, v in to[0].items() if k != "group"})
    with open(done, "w") as f:
        json.dump(summ, f, indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float))
    return summ


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        if run(yaml.safe_load(f), force=a.force) is None:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
