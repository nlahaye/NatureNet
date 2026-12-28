"""
Rhythms of movement and diving per trip: which cycles are real, which repeat within an animal, which differ between groups.

    python -m naturenet.telemetry.rhythms -y rhythms_nes.yaml [--force]

Signals on a regular grid with gaps: speed and turning from the tracks (UTC); dive depth and duration per hour in local solar
time. Their strength at each period is Morlet wavelet power, averaged over the parts of the trip that have data and divided
by the variance of the signal.

  rhythm_tests.csv     is a cycle (12 h, 24 h, lunar) stronger than in simulated series with the same smooth spectrum (so the
                       same autocorrelation) and the same gaps? Expected share of trips at p < 0.05 without a cycle: 5 %.
  rhythm_features.csv  one row per trip: level, spread, power per period, daily rhythm on the way out / in the middle / on return
  rhythm_layers.csv    repeatability: similarity of trips of the same animal after removing trip type and tag model (1 = identical,
                       0 = no more alike than any two trips), against shuffled trips of the same type; also for pairs of the same
                       trip type in different years, so that a shared year is not mistaken for an individual habit. Group
                       difference: in standard deviations, with an interval over animals.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml
from scipy.signal import fftconvolve

from .ingest import read_tracks
from .provenance import code_versions, now_utc
from .schema import read_manifest_or_warn

LUNAR_H = 29.530588 * 24


def regular(t, x, step_h):
    """Mean of x per bin; NaN where a bin is empty. t: hours."""
    ok = np.isfinite(x) & np.isfinite(t)
    if ok.sum() < 10:
        return None
    b = np.floor((t[ok] - t[ok].min()) / step_h + 1e-6).astype(int)
    n, s = np.bincount(b), np.bincount(b, weights=x[ok])
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def detrend(x):
    m, u = np.isfinite(x), np.linspace(-1, 1, len(x))
    r = x - np.polyval(np.polyfit(u[m], x[m], 2), u)
    return np.where(m, r, 0.0), m.astype(float)


def wavelet_power(x, m, step_h, period_h, w0=6.0):
    """Power over time at one period, shape (..., time); NaN where under half of the window has data."""
    sd = w0 / (2 * np.pi) * period_h / step_h
    k = np.arange(-int(np.ceil(3 * sd)), int(np.ceil(3 * sd)) + 1)
    g = np.exp(-0.5 * (k / sd) ** 2)
    c = np.exp(-2j * np.pi * np.arange(x.shape[-1]) * step_h / period_h)
    w = fftconvolve(m, g, mode="same")
    kern = g.reshape((1,) * (x.ndim - 1) + (-1,))
    a = fftconvolve(x * m * c, kern, mode="same", axes=-1) / np.maximum(w, 1e-9)
    return np.where(w >= 0.5 * g.sum(), 2 * np.abs(a) ** 2, np.nan)


def surrogates(x, m, n, rng, width=1.6):
    """Gaussian series with the median-smoothed spectrum of x: same autocorrelation, no narrow cycle."""
    L = len(x)
    P = np.abs(np.fft.rfft(x * np.hanning(L))) ** 2
    f = np.arange(1, len(P))
    at = np.unique(np.geomspace(1, len(P) - 1, 150))
    sm = np.array([np.median(P[1:][(f >= a / width) & (f <= a * width)]) for a in at])
    f2 = np.fft.rfftfreq(2 * L) * L                              # twice the length, cut in half: no wrap-around
    S = np.zeros(len(f2))
    S[1:] = np.exp(np.interp(np.log(np.maximum(f2[1:], 1)), np.log(at), np.log(np.maximum(sm, 1e-12))))
    z = (rng.standard_normal((n, len(S))) + 1j * rng.standard_normal((n, len(S)))) * np.sqrt(S)
    y = np.fft.irfft(z, 2 * L, axis=1)[:, :L]
    u = np.linspace(-1, 1, L)
    A = np.c_[np.ones(L), u, u ** 2]
    w = m > 0
    y = y - (np.linalg.pinv(A[w]) @ y[:, w].T).T @ A.T           # the same detrending as the data
    return y * m


def analyse(job):
    uid, name, x, step_h, cfg, seed = job
    days = len(x) * step_h / 24
    cover = float(np.isfinite(x).mean())
    if days < float(cfg.get("min_days", 20)) or cover < float(cfg.get("min_cover", 0.6)):
        return uid, name, None, []
    level = float(np.nanmedian(x))
    r, m = detrend(x)
    var = (r ** 2).sum() / m.sum()
    if not var > 0:
        return uid, name, None, []
    feat = {f"{name}:level": level, f"{name}:log_sd": 0.5 * np.log10(var)}
    for p in cfg["periods_h"]:
        if p < 2 * step_h or p * 3 > days * 24:
            continue
        w = wavelet_power(r, m, step_h, p) / var
        if np.isfinite(w).any():
            feat[f"{name}:power_{p:g}h"] = np.log10(max(float(np.nanmean(w)), 1e-8))
        if p == 24:
            n, e = len(w), int(float(cfg.get("edge", 0.15)) * len(w))
            part = [np.nanmean(w[s]) if np.isfinite(w[s]).any() else np.nan
                    for s in (slice(0, e), slice(e, n - e), slice(n - e, n))]
            if part[1] > 0:
                feat[f"{name}:daily_out_vs_middle"] = np.log10(max(part[0], 1e-8) / part[1])
                feat[f"{name}:daily_return_vs_middle"] = np.log10(max(part[2], 1e-8) / part[1])
    tests, rng = [], np.random.default_rng(seed)
    use = [(q, h) for q, h in (("12h", 12.0), ("24h", 24.0), ("lunar", LUNAR_H)) if 2 * step_h <= h and 3 * h <= days * 24]
    if use:
        y = surrogates(r, m, int(cfg.get("n_surrogates", 200)), rng)
        vy = (y ** 2).sum(1) / m.sum()
        for q, h in use:
            o = wavelet_power(r, m, step_h, h)
            if not np.isfinite(o).any():
                continue
            o = np.nanmean(o) / var
            s = np.nanmean(wavelet_power(y, m, step_h, h), axis=1) / vy
            tests.append(dict(uid=uid, signal=name, cycle=q, power=float(o), expected=float(np.median(s)),
                              ratio=float(o / np.median(s)), p=float((1 + (s >= o).sum()) / (1 + len(s)))))
    return uid, name, feat, tests


def track_signals(g, step_h):
    g = g.sort_values("timestamp")
    t = (g["timestamp"] - g["timestamp"].iloc[0]).dt.total_seconds().to_numpy() / 3600
    la, lo = np.radians(g["latitude"].to_numpy(float)), np.radians(g["longitude"].to_numpy(float))
    dt, dl = np.diff(t), np.diff(lo)
    h = np.sin(np.diff(la) / 2) ** 2 + np.cos(la[:-1]) * np.cos(la[1:]) * np.sin(dl / 2) ** 2
    km = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    brg = np.arctan2(np.sin(dl) * np.cos(la[1:]), np.cos(la[:-1]) * np.sin(la[1:]) - np.sin(la[:-1]) * np.cos(la[1:]) * np.cos(dl))
    ok = (dt > 0) & (dt <= 1.5 * step_h)
    speed = np.where(ok, np.log1p(km / np.where(dt > 0, dt, 1)), np.nan)
    turn = np.where(ok[1:] & ok[:-1] & (km[1:] > 0) & (km[:-1] > 0), np.cos(np.diff(brg)), np.nan)
    return dict(speed=regular(t[:-1], speed, step_h), straightness=regular(t[1:-1], turn, step_h))


def dive_signals(d, g, step_h):
    t = d["dive_start"].to_numpy("datetime64[s]").astype(float) / 3600
    tt = g["timestamp"].to_numpy("datetime64[s]").astype(float) / 3600
    o = np.argsort(tt)
    lon = np.degrees(np.unwrap(np.radians(g["longitude"].to_numpy(float)[o])))
    t = t + np.interp(t, tt[o], lon) / 15                        # local solar time
    out = {}
    for c, n in (("max_depth_m", "dive_depth"), ("duration_s", "dive_duration")):
        if c in d and d[c].notna().any():
            out[n] = regular(t, d[c].to_numpy(float), step_h)
    return out


# ---------------------------------------------------------------- layers

def _dummies(x):
    d = pd.get_dummies(x.fillna("unknown").astype(str)).to_numpy(float)
    return d[:, d.sum(0) >= 5]


def _alike(r, i, j):
    return 1 - ((r[..., i] - r[..., j]) ** 2).mean(-1) / 2


def bh(p):
    p = np.asarray(p, float)
    q, ok = np.full(len(p), np.nan), np.flatnonzero(np.isfinite(p))
    if len(ok):
        o = ok[np.argsort(p[ok])]
        q[o] = np.minimum.accumulate((p[o] * len(o) / np.arange(1, len(o) + 1))[::-1])[::-1].clip(max=1)
    return q


def layers(f, cols, cfg):
    rng, rows = np.random.default_rng(int(cfg.get("seed", 0)) + 1), []
    types = sorted(f["trip"].unique())
    for c in cols:
        d = f[np.isfinite(f[c].astype(float))].reset_index(drop=True)
        if len(d) < 50:
            continue
        y, ty = d[c].to_numpy(float), d["trip"].to_numpy()
        tag = _dummies(d["dive_tag" if c.startswith("dive") else "track_tag"])
        T = np.stack([(ty == k).astype(float) for k in types], 1)
        A = np.hstack([T, tag])
        r = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        sd = r.std()
        if not sd > 0:
            continue
        r = r / sd
        row = dict(feature=c, trips=len(d))
        an, yr = d["group_id"].to_numpy(), d["year"].to_numpy(float)
        at = d.groupby("group_id").indices
        i, j = np.array([(a, b) for ix in at.values() for k, a in enumerate(ix) for b in ix[k + 1:]], int).reshape(-1, 2).T
        perm = np.tile(r, (int(cfg.get("n_permutations", 5000)), 1))
        for k in types:
            ix = np.flatnonzero(ty == k)
            perm[:, ix] = rng.permuted(perm[:, ix], axis=1)
        for lab, use in (("all", np.ones(len(i), bool)), ("same_type_other_year", (ty[i] == ty[j]) & (yr[i] != yr[j]))):
            a, b = i[use], j[use]
            row[f"pairs_{lab}"] = len(a)
            if len(a) < 10:
                continue
            o, s = _alike(r, a, b), _alike(perm, a, b)
            row[f"repeat_{lab}"], row[f"p_{lab}"] = o, (1 + (s >= o).sum()) / (1 + len(s))
        if len(types) == 2:
            X = np.hstack([np.ones((len(d), 1)), T[:, [1]], tag])
            row["group_diff"] = np.linalg.lstsq(X, y, rcond=None)[0][1] / sd
            keys, bs = list(at), []
            for _ in range(int(cfg.get("n_bootstrap", 1000))):
                ix = np.concatenate([at[keys[k]] for k in rng.integers(0, len(keys), len(keys))])
                bs.append(np.linalg.lstsq(X[ix], y[ix], rcond=None)[0][1] / sd)
            row["group_low"], row["group_high"] = np.quantile(bs, [.025, .975])
        rows.append(row)
    t = pd.DataFrame(rows)
    for lab in ("all", "same_type_other_year"):
        if f"p_{lab}" in t:
            t[f"q_{lab}"] = bh(t[f"p_{lab}"])
    return t, types


def load_animals(cfg):
    """One row per trip (index uid): group_id, trip, year, tag models; trips of manipulated animals are left out."""
    an = pd.read_csv(cfg["animals_csv"], dtype={"uid": str})
    an = an[an["trip"].notna() & (an["manipulated"].fillna("N") != "Y")].drop_duplicates("uid").set_index("uid")
    an["track_tag"], an["dive_tag"] = "unknown", "unknown"
    if cfg.get("tags_csv") and os.path.exists(cfg["tags_csv"]):
        m = pd.read_csv(cfg["tags_csv"], encoding="latin1").drop_duplicates("Deployment_ID")
        m.index = m["Deployment_ID"].astype(str)
        an["track_tag"] = m["Tags_SatTag_Model"].astype("string").str.upper().reindex(an.index).to_numpy()
        an["dive_tag"] = m["Tags_TDR1_Model"].astype("string").str.upper().reindex(an.index).to_numpy()
    else:
        print("WARNING: no tag table: repeatability may partly be the tag model")
    return an


def run(cfg, force=False):
    od = cfg["out_dir"]
    os.makedirs(od, exist_ok=True)
    sp = os.path.join(od, "rhythm_summary.json")
    if os.path.exists(sp) and not force:
        print(f"{sp} exists")
        return
    man = read_manifest_or_warn(cfg["tracks_manifest"], "rhythms")
    if man is None:
        return
    an = load_animals(cfg)
    tk = read_tracks(man["tracks"])
    tk = tk[tk["uid"].isin(an.index)]
    tracks = {u: g for u, g in tk.groupby("uid")}
    jobs, seed, h, dh = [], int(cfg.get("seed", 0)), float(cfg["track_step_h"]), float(cfg["dive_step_h"])
    for u, g in tracks.items():
        jobs += [(u, n, x, h) for n, x in track_signals(g, h).items() if x is not None]
    if os.path.exists(cfg["dives"]):
        dv = pd.read_parquet(cfg["dives"])
        dv["uid"] = dv["uid"].astype(str)
        dv["dive_start"] = pd.to_datetime(dv["dive_start"])
        for u, d in dv[dv["dive_start"].notna()].groupby("uid"):
            if u in tracks:
                jobs += [(u, n, x, dh) for n, x in dive_signals(d, tracks[u], dh).items() if x is not None]
    else:
        print(f"WARNING: no dive table, tracks only: {cfg['dives']}")
    with ProcessPoolExecutor(int(cfg.get("workers", 8))) as ex:
        res = list(ex.map(analyse, [(*j, cfg, [seed, k]) for k, j in enumerate(jobs)], chunksize=8))
    feats, tests = {}, []
    for u, _, f, t in res:
        if f:
            feats.setdefault(u, {}).update(f)
        tests += t
    if not feats:
        print("WARNING: no trip is long enough or complete enough; nothing written")
        return
    print(f"{len(feats)} trips; {sum(r[2] is None for r in res)} of {len(res)} series too short or too incomplete")
    f = pd.DataFrame.from_dict(feats, orient="index")
    cols = list(f.columns)
    f = an[["group_id", "trip", "year", "track_tag", "dive_tag"]].join(f, how="inner")
    f.rename_axis("uid").to_csv(os.path.join(od, "rhythm_features.csv"), float_format="%.5f")
    s = pd.DataFrame(tests)
    s.to_csv(os.path.join(od, "rhythm_tests.csv"), index=False, float_format="%.5f")
    s["hit"] = s["p"] < 0.05
    s = s.merge(f[["trip"]], left_on="uid", right_index=True)
    c = s.groupby(["signal", "cycle", "trip"]).agg(trips=("hit", "size"), share_significant=("hit", "mean"),
                                                   median_ratio=("ratio", "median")).reset_index()
    print(c.round(3).to_string(index=False))
    t, types = layers(f, cols, cfg)
    t.to_csv(os.path.join(od, "rhythm_layers.csv"), index=False, float_format="%.5f")
    print(f"group_diff = {types[-1]} minus {types[0]}")
    print(t.round(3).to_string(index=False))

    def names(mask):
        return t.loc[mask, "feature"].tolist()

    none = pd.Series(np.nan, t.index)
    r = dict(cycles=c.to_dict("records"),
             repeats_within_animal=names(t.get("q_all", none) < 0.05),
             repeats_in_other_years=names(t.get("q_same_type_other_year", none) < 0.05),
             differs_between_groups=names((t.get("group_low", none) > 0) | (t.get("group_high", none) < 0)),
             group_diff=f"{types[-1]} minus {types[0]}", created=now_utc(), code_versions=code_versions())
    with open(sp + ".tmp", "w") as fh:
        json.dump(r, fh, indent=1)
    os.replace(sp + ".tmp", sp)
    print(json.dumps({k: r[k] for k in ("repeats_within_animal", "repeats_in_other_years", "differs_between_groups")}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        run(yaml.safe_load(f), a.force)


if __name__ == "__main__":
    main()
