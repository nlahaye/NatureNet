"""
What drives the daily dive rhythm: light, moonlight, the water, or travelling? And do animals still differ afterwards?

    python -m naturenet.telemetry.daily_light table       -y daily_light_nes.yaml [--force]
    python -m naturenet.telemetry.daily_light effects     -y daily_light_nes.yaml
    python -m naturenet.telemetry.daily_light moon        -y daily_light_nes.yaml
    python -m naturenet.telemetry.daily_light clock       -y daily_light_nes.yaml
    python -m naturenet.telemetry.daily_light individuals -y daily_light_nes.yaml
    python -m naturenet.telemetry.daily_light summary     -y daily_light_nes.yaml

table        one row per animal and solar day (noon to noon, so a night stays whole): dive depth and duration by day (sun up)
             and by night (sun below ``night_below``), day length, moonlight during the dark hours, water conditions from the
             observed end points of a step-selection table, and net travel over three days. ``hourly`` holds the hourly means.
effects      all factors in one linear model per outcome, compared within trips only (every trip has its own mean), with the
             progress of the trip per trip type as nuisance. Coefficients per standard deviation of a factor, intervals over
             animals; ``vif`` above about 5 = the factor cannot be told apart from the others. ``sets``: how much worse are
             animals never seen in training predicted without a set of factors (share of the within-trip variance)?
moon         between nights: is a brighter night deeper, other factors equal? Within nights: are hours with the moon up deeper
             than other hours of the same night, given the hour and the sun? Both against the moon of another date (each trip
             shifted by 4 to 25 days). Daytime depth is the comparison that should show little.
clock        does the rhythm follow the height of the sun or a fixed solar clock? They part ways as day length changes.
individuals  repeatability and trip-type difference (naturenet.telemetry.rhythms.layers) before and after the factors are
             taken out. Region and travel can be part of an individual's habit, so light alone is reported separately.

Moonlight is relative to a full moon overhead, for a clear sky; clouds are not known. Travelling is judged from horizontal
movement only, so slow, winding movement stands for searching, not for proven feeding.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from naturenet.models.ssf.choice_features import sun_elevation

from .ingest import read_tracks
from .provenance import code_versions, now_utc
from .rhythms import bh, layers, load_animals
from .schema import read_manifest_or_warn

SIGNALS = {"dive_depth": ("max_depth_m", 1.0), "dive_duration": ("duration_s", 1 / 60)}      # m, minutes
PARTS = ("day", "night", "day_minus_night")
SHIFTS = np.arange(4, 26)                                         # days; far from 0 and from a full lunar month


# ---------------------------------------------------------------- sun and moon

def hours(t):
    return pd.to_datetime(t).to_numpy("datetime64[s]").astype(np.int64) / 3600.0


def sun(lat, lon, h):
    return sun_elevation(lat, lon, (np.asarray(h) * 3600).astype("int64").astype("datetime64[s]"))


def moon(lat, lon, h):
    """Moon elevation and phase angle (degrees, 0 = full); see moon_position."""
    return moon_position(lat, lon, h)[:2]


def moon_position(lat, lon, h):
    """Moon elevation, phase angle (0 = full) and azimuth (from north, clockwise), degrees, at UTC hours since 1970. Low-precision series of the Astronomical
    Almanac (about 0.3 degrees)."""
    r, sin, cos = np.radians, np.sin, np.cos
    d = np.asarray(h, float) / 24 - 10957.5                       # days since 2000-01-01 12:00
    T = d / 36525
    lam = (218.32 + 481267.881 * T + 6.29 * sin(r(135.0 + 477198.87 * T)) - 1.27 * sin(r(259.3 - 413335.36 * T))
           + 0.66 * sin(r(235.7 + 890534.22 * T)) + 0.21 * sin(r(269.9 + 954397.74 * T))
           - 0.19 * sin(r(357.5 + 35999.05 * T)) - 0.11 * sin(r(186.5 + 966404.03 * T)))
    bet = (5.13 * sin(r(93.3 + 483202.02 * T)) + 0.28 * sin(r(228.2 + 960400.89 * T))
           - 0.28 * sin(r(318.3 + 6003.15 * T)) - 0.17 * sin(r(217.6 - 407332.21 * T)))
    g = 357.528 + 0.9856003 * d
    lsun = 280.460 + 0.9856474 * d + 1.915 * sin(r(g)) + 0.020 * sin(r(2 * g))
    phase = 180 - np.degrees(np.arccos(np.clip(cos(r(bet)) * cos(r(lam - lsun)), -1, 1)))
    eps = r(23.439 - 4e-7 * d)
    x = cos(r(bet)) * cos(r(lam))
    y = cos(eps) * cos(r(bet)) * sin(r(lam)) - sin(eps) * sin(r(bet))
    z = sin(eps) * cos(r(bet)) * sin(r(lam)) + cos(eps) * sin(r(bet))
    ha = r((280.46062 + 360.98564737 * d + np.asarray(lon, float)) % 360) - np.arctan2(y, x)
    la = r(np.asarray(lat, float))
    e = np.degrees(np.arcsin(np.clip(sin(la) * z + cos(la) * np.sqrt(np.clip(1 - z ** 2, 0, 1)) * cos(ha), -1, 1)))
    c = np.sqrt(np.clip(1 - z ** 2, 0, 1))
    az = np.degrees(np.arctan2(-c * sin(ha), z * cos(la) - c * cos(ha) * sin(la))) % 360
    return e - 0.95 * cos(r(e)), phase, az                        # seen from the surface, not from the centre of the Earth


def moonlight(lat, lon, h):
    """Relative to a full moon overhead (phase law of Allen, as used by Krisciunas & Schaefer 1991)."""
    e, a = moon(lat, lon, h)
    return 10 ** (-0.4 * (0.026 * a + 4e-9 * a ** 4)) * np.clip(np.sin(np.radians(e)), 0, None)


def check_moon():
    """Two eclipses: the moon has to be full on 2010-12-21 08:17 UTC and new on 2010-07-11 19:34 UTC."""
    a = moon([0, 0], [0, 0], hours(["2010-12-21 08:17", "2010-07-11 19:34"]))[1]
    if a[0] > 3 or a[1] < 177:
        raise SystemExit(f"STOP: moon phase is wrong: {a.round(1).tolist()}, expected about 0 and 180")


# ---------------------------------------------------------------- table

def _near(x, xp, fp, gap):
    """Linear interpolation; NaN outside the samples and farther than ``gap`` from the nearest one."""
    if len(xp) < 2:
        return np.full(len(x), np.nan)
    k = np.clip(np.searchsorted(xp, x), 1, len(xp) - 1)
    far = np.minimum(np.abs(x - xp[k - 1]), np.abs(x - xp[k]))
    return np.where((x >= xp[0]) & (x <= xp[-1]) & (far <= gap), np.interp(x, xp, fp), np.nan)


def _km(la0, lo0, la1, lo1):
    a, b, c, d = map(np.radians, (la0, lo0, la1, lo1))
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def water_table(cfg, want):
    import pyarrow.parquet as pq
    for p in cfg["points"]:
        if not os.path.exists(p):
            print(f"WARNING: missing {p}")
            continue
        have = set(pq.read_schema(p).names)
        if set(want) <= have:
            w = pd.read_parquet(p, columns=["uid", "time", "chosen", *want])
            w = w[w["chosen"].astype(int) == 1].copy()
            w["uid"], w["h"] = w["uid"].astype(str), hours(w["time"])
            print(f"water conditions: {p}")
            return {u: g for u, g in w.sort_values("h").groupby("uid")}
        print(f"WARNING: {p} lacks {sorted(set(want) - have)}")
    raise SystemExit("STOP: no point table with the water variables; run plan 04c or edit 'points' and 'factors'")


def make_table(cfg, out):
    check_moon()
    if not os.path.exists(cfg["dives"]):
        raise SystemExit(f"STOP: no dive table: {cfg['dives']} (plan 02 or 06)")
    man = read_manifest_or_warn(cfg["tracks_manifest"], "daily light")
    if man is None:
        raise SystemExit("STOP: no track manifest (plan 01)")
    an = load_animals(cfg)
    want = list(cfg["factors"]["water"])
    water = water_table(cfg, sorted({*want, "log10_depth"}))
    tk = read_tracks(man["tracks"])
    tracks = {u: g.sort_values("timestamp") for u, g in tk[tk["uid"].isin(an.index)].groupby("uid")}
    dv = pd.read_parquet(cfg["dives"], columns=["uid", "dive_start", *[c for c, _ in SIGNALS.values()]])
    dv["uid"], dv["dive_start"] = dv["uid"].astype(str), pd.to_datetime(dv["dive_start"])
    dv = dv[dv["dive_start"].notna()]
    night_below, gap = float(cfg.get("night_below", -6)), float(cfg.get("track_gap_h", 12))
    H, D = [], []
    for u, d in dv.groupby("uid"):
        if u not in tracks or u not in water:
            continue
        g = tracks[u]
        t, i = np.unique(hours(g["timestamp"]), return_index=True)
        la = g["latitude"].to_numpy(float)[i]
        lo = np.degrees(np.unwrap(np.radians(g["longitude"].to_numpy(float)[i])))
        td = hours(d["dive_start"])
        x = pd.DataFrame({"lh": np.floor(td + np.interp(td, t, lo) / 15).astype(np.int64)})          # local solar hour
        for n, (c, f) in SIGNALS.items():
            x[n] = pd.to_numeric(d[c], errors="coerce").to_numpy(float) * f
        x = x[(x["dive_depth"] > 0) & (x["dive_duration"] > 0)].groupby("lh").mean().reset_index()
        if x.empty:
            continue
        mid = x["lh"].to_numpy() + 0.5
        utc = mid - lo.mean() / 15
        for _ in range(2):                                        # local solar -> UTC with the longitude at that time
            utc = mid - np.interp(utc, t, lo) / 15
        x["utc"], x["lat"], x["lon"] = utc, _near(utc, t, la, gap), _near(utc, t, lo, gap)
        x = x[x["lat"].notna()].copy()
        if x.empty:
            continue
        x["uid"], x["hour"] = u, x["lh"] % 24 + 0.5
        x["day"] = (x["lh"] - 12) // 24                           # noon to noon
        x["sun"] = sun(x["lat"], x["lon"], x["utc"])
        x["moonlight"] = moonlight(x["lat"], x["lon"], x["utc"])
        up, dark = x["sun"] > 0, x["sun"] < night_below
        q = pd.DataFrame({"day_hours": up.groupby(x["day"]).sum(), "night_hours": dark.groupby(x["day"]).sum()})
        for n in SIGNALS:
            q[f"{n}:day"], q[f"{n}:night"] = x[n].where(up).groupby(x["day"]).mean(), x[n].where(dark).groupby(x["day"]).mean()
            q[f"{n}:day_minus_night"] = q[f"{n}:day"] - q[f"{n}:night"]
        q["moonlight"] = x["moonlight"].where(dark).groupby(x["day"]).mean()
        q = q.reset_index()
        m = 24.0 * q["day"].to_numpy() + 24                       # local midnight of that night
        utc = m - np.interp(m - lo.mean() / 15, t, lo) / 15
        q["utc"], q["lat"], q["lon"] = utc, _near(utc, t, la, gap), _near(utc, t, lo, gap)
        f = np.arange(0, 24, 0.25)
        q["day_length"] = 0.25 * np.sum([sun(q["lat"].fillna(0), q["lon"].fillna(0), utc + k - 12) > 0 for k in f], axis=0)
        a, b = utc - 36, utc + 36
        q["travel"] = np.log1p(_km(_near(a, t, la, gap), _near(a, t, lo, gap), _near(b, t, la, gap), _near(b, t, lo, gap)) / 3)
        w = water[u]
        for c in sorted({*want, "log10_depth"}):
            v = w[c].to_numpy(float)
            ok = np.isfinite(v)
            q[c] = _near(utc, w["h"].to_numpy()[ok], v[ok], float(cfg.get("water_gap_h", 48)))
        q["uid"] = u
        H.append(x)
        D.append(q)
    if not D:
        raise SystemExit("STOP: no trip with dives, positions and water conditions (check the uid columns)")
    D, H = pd.concat(D, ignore_index=True), pd.concat(H, ignore_index=True)
    need = [c for s in cfg["factors"].values() for c in s] + [f"{n}:{p}" for n in SIGNALS for p in PARTS]
    ok = (D["day_hours"] >= float(cfg.get("min_day_hours", 4))) & (D["night_hours"] >= float(cfg.get("min_night_hours", 3)))
    print(f"{len(D)} days of {D['uid'].nunique()} trips; {ok.mean():.1%} with enough hours by day and by night")
    deep = D["log10_depth"] >= np.log10(float(cfg.get("min_seafloor_m", 1000)))
    print(f"over deep enough water: {deep[ok].mean():.1%}; missing: "
          + ", ".join(f"{c} {v:.1%}" for c, v in D.loc[ok & deep, need].isna().mean().items() if v > 0))
    D = D[ok & deep & D[need].notna().all(axis=1)]
    D = D[D.groupby("uid")["day"].transform("size") >= int(cfg.get("min_days", 20))]
    if D["uid"].nunique() < 50:
        raise SystemExit(f"STOP: only {D['uid'].nunique()} trips left; see the shares above")
    D = D.join(an[["group_id", "trip", "year", "track_tag", "dive_tag"]], on="uid")
    k = D.groupby("uid")["day"]
    D["progress"] = 2 * (D["day"] - k.transform("min")) / (k.transform("max") - k.transform("min")) - 1
    H = H.merge(D[["uid", "day", "group_id", "trip"]], on=["uid", "day"])
    print(f"kept {len(D)} days of {D['uid'].nunique()} trips and {D['group_id'].nunique()} animals")
    H.to_parquet(os.path.join(cfg["out_dir"], "hourly.parquet"), index=False, compression="zstd")
    D.to_parquet(out + ".tmp", index=False, compression="zstd")
    os.replace(out + ".tmp", out)


def read_daily(cfg):
    p = os.path.join(cfg["out_dir"], "daily.parquet")
    if not os.path.exists(p):
        raise SystemExit(f"STOP: {p} not found; run the table step first")
    return pd.read_parquet(p).sort_values(["group_id", "uid", "day"]).reset_index(drop=True)


def read_hourly(cfg):
    return pd.read_parquet(os.path.join(cfg["out_dir"], "hourly.parquet")).sort_values(["group_id", "uid", "lh"]).reset_index(drop=True)


# ---------------------------------------------------------------- linear models from sums per animal

def demean(X, g):
    X = np.asarray(X, float)
    n = np.bincount(g)
    if X.ndim == 1:
        return X - (np.bincount(g, X) / n)[g]
    return np.column_stack([demean(X[:, j], g) for j in range(X.shape[1])])


def moments(X, y, animal):
    """X'X, X'y and y'y per animal; rows of an animal have to be contiguous."""
    e = np.r_[np.flatnonzero(np.r_[True, animal[1:] != animal[:-1]]), len(animal)]
    P = [(X[a:b].T @ X[a:b], X[a:b].T @ y[a:b], y[a:b] @ y[a:b]) for a, b in zip(e[:-1], e[1:])]
    return tuple(np.array(v) for v in zip(*P))


def solve(A, b):
    return (np.linalg.pinv(A, hermitian=True, rcond=1e-10) @ b[..., None])[..., 0]


def held_out(M, cols, fold):
    """Squared error per animal, each predicted by a fit without its fold."""
    A, b, yy = M[0][:, cols][:, :, cols], M[1][:, cols], M[2]
    out = np.zeros(len(yy))
    for k in np.unique(fold):
        te = fold == k
        w = solve(A[~te].sum(0), b[~te].sum(0))
        out[te] = yy[te] - 2 * b[te] @ w + np.einsum("i,sij,j->s", w, A[te], w)
    return out


def folds(n, k, seed):
    return np.random.default_rng(seed).permutation(np.arange(n) % k)


def draws(n, cfg):
    return np.random.default_rng(int(cfg.get("seed", 0))).multinomial(n, np.full(n, 1 / n), int(cfg.get("n_bootstrap", 1000)))


def gain(ref, new, yy, W):
    """Share of the within-group variance explained in addition, with an interval over animals."""
    d = ref - new
    b = (W @ d) / (W @ yy)
    return dict(gain=d.sum() / yy.sum(), low=np.quantile(b, .025), high=np.quantile(b, .975))


def subsets(d):
    yield "all", d
    types = sorted(d["trip"].unique())
    if len(types) > 1:
        for t in types:
            yield t, d[d["trip"] == t].reset_index(drop=True)


def design(d, cfg, scale=None):
    """Factors (standardised) and the trip-progress columns per trip type."""
    terms = [c for s in cfg["factors"].values() for c in s]
    F = d[terms]
    scale = scale or (F.mean(), F.std())
    F = ((F - scale[0]) / scale[1]).to_numpy(float)
    u = d["progress"].to_numpy(float)
    N = [u ** k * (d["trip"] == t).to_numpy(float) for t in sorted(d["trip"].unique()) for k in (1, 2, 3)]
    return F, np.column_stack(N), terms, scale


def outcomes():
    return [f"{n}:{p}" for n in SIGNALS for p in PARTS]


def effects(cfg, out):
    d0 = read_daily(cfg)
    scale = design(d0, cfg)[3]
    co, st = [], []
    for sub, d in subsets(d0):
        F, N, terms, _ = design(d, cfg, scale)
        uid = pd.factorize(d["uid"])[0]
        X, an = demean(np.hstack([F, N]), uid), d["group_id"].to_numpy()
        n_an, p = d["group_id"].nunique(), len(terms)
        W, fo = draws(n_an, cfg), folds(n_an, int(cfg.get("n_folds", 5)), int(cfg.get("seed", 0)))
        every = list(range(X.shape[1]))
        vif = []
        for j in range(p):
            o = [k for k in every if k != j]
            r = X[:, j] - X[:, o] @ np.linalg.lstsq(X[:, o], X[:, j], rcond=None)[0]
            vif.append((X[:, j] ** 2).sum() / max((r ** 2).sum(), 1e-12))
        for y in outcomes():
            M = moments(X, demean(d[y].to_numpy(float), uid), an)
            w = solve(M[0].sum(0), M[1].sum(0))
            B = solve(np.einsum("ws,sij->wij", W, M[0]), W @ M[1])
            lo, hi = np.quantile(B, [.025, .975], axis=0)
            co += [dict(trips=sub, outcome=y, factor=t, effect_per_sd=w[j], low=lo[j], high=hi[j], sd=scale[1][t], vif=vif[j])
                   for j, t in enumerate(terms)]
            full = held_out(M, every, fo)
            for s, cs in cfg["factors"].items():
                keep = [k for k in every if k >= p or terms[k] not in cs]
                st.append(dict(trips=sub, outcome=y, factors=s, **gain(held_out(M, keep, fo), full, M[2], W), animals=n_an, days=len(d)))
            st.append(dict(trips=sub, outcome=y, factors="all_factors", **gain(held_out(M, every[p:], fo), full, M[2], W),
                           animals=n_an, days=len(d)))
    pd.DataFrame(st).to_csv(os.path.join(cfg["out_dir"], "sets.csv"), index=False, float_format="%.5f")
    c = pd.DataFrame(co)
    c.to_csv(out, index=False, float_format="%.5f")
    print(c[c["trips"] == "all"].round(3).to_string(index=False))
    print(pd.DataFrame(st).round(4).to_string(index=False))


# ---------------------------------------------------------------- moonlight

def moon_test(y, C, L, grp, uid, animal, cfg):
    """Slope of y on moonlight (column 0 of L) given C within ``grp``; the other columns are the moon of shifted dates."""
    Q = np.linalg.qr(demean(C, grp))[0]
    y = demean(y, grp)
    y = y - Q @ (Q.T @ y)
    nu = uid.max() + 1
    num, sq, pro = np.zeros((nu, L.shape[1])), np.zeros((nu, L.shape[1])), np.zeros((nu, L.shape[1], Q.shape[1]))
    for k in range(L.shape[1]):
        m = demean(L[:, k], grp)
        num[:, k], sq[:, k] = np.bincount(uid, m * y, nu), np.bincount(uid, m * m, nu)
        for j in range(Q.shape[1]):
            pro[:, k, j] = np.bincount(uid, m * Q[:, j], nu)
        if k == 0:
            r = m - Q @ (Q.T @ m)
            a, b = np.bincount(animal, r * y), np.bincount(animal, r * r)
    slope = a.sum() / b.sum()
    W = draws(len(a), cfg)
    lo, hi = np.quantile((W @ a) / (W @ b), [.025, .975])
    n, i = int(cfg.get("n_permutations", 5000)), np.arange(nu)
    pick = np.random.default_rng(int(cfg.get("seed", 0)) + 1).integers(1, L.shape[1], (n, nu))
    s = num[i, pick].sum(1) / np.maximum(sq[i, pick].sum(1) - (pro[i, pick].sum(1) ** 2).sum(1), 1e-9)
    return slope, lo, hi, float((1 + (np.abs(s) >= abs(slope)).sum()) / (1 + n)), float(np.quantile(np.abs(s), .95))


def moon_step(cfg, out):
    check_moon()
    d0, h = read_daily(cfg), read_hourly(cfg)
    h = h[h["sun"] < float(cfg.get("night_below", -6))].reset_index(drop=True)
    L = np.column_stack([moonlight(h["lat"], h["lon"], h["utc"] + 24.0 * k) for k in (0, *SHIFTS)])
    key = h["uid"] + "|" + h["day"].astype(str)
    N = pd.DataFrame(L).groupby(key).mean().reindex(d0["uid"] + "|" + d0["day"].astype(str)).to_numpy()
    span = np.quantile(N[:, 0], .9) - np.quantile(N[:, 0], .1)    # a bright against a dark night
    hs = float(np.quantile(L[:, 0], .9) - np.quantile(L[:, 0], .1))
    rows = []

    def add(kind, sub, y, sp, r, n):
        rows.append(dict(test=kind, trips=sub, outcome=y, bright_minus_dark=r[0] * sp, low=r[1] * sp, high=r[2] * sp,
                         other_dates_95=r[4] * sp, p=r[3], moonlight_step=sp, n=n))

    scale = design(d0, cfg)[3]
    for sub in ("all", *sorted(d0["trip"].unique())):
        i = np.flatnonzero((d0["trip"] == sub) | (sub == "all"))
        d = d0.iloc[i].reset_index(drop=True)
        F, P, terms, _ = design(d, cfg, scale)
        C = np.hstack([F[:, [j for j, t in enumerate(terms) if t != "moonlight"]], P])
        uid, an = pd.factorize(d["uid"])[0], pd.factorize(d["group_id"])[0]
        for y in [f"{n}:{p}" for n in SIGNALS for p in ("night", "day")]:
            add("between_nights", sub, y, span, moon_test(d[y].to_numpy(float), C, N[i], uid, uid, an, cfg), len(d))
        i = np.flatnonzero((h["trip"] == sub) | (sub == "all"))
        d = h.iloc[i]
        w = 2 * np.pi * d["hour"].to_numpy() / 24
        C = np.column_stack([d["sun"].to_numpy(float), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)])
        uid, an, night = pd.factorize(d["uid"])[0], pd.factorize(d["group_id"])[0], pd.factorize(key.iloc[i])[0]
        for y in SIGNALS:
            add("within_nights", sub, y, hs, moon_test(d[y].to_numpy(float), C, L[i], night, uid, an, cfg), len(d))
    t = pd.DataFrame(rows)
    t["q"] = bh(t["p"])
    t.to_csv(out, index=False, float_format="%.5f")
    print(t.round(4).to_string(index=False))


# ---------------------------------------------------------------- sun or clock

def clock_step(cfg, out):
    h0, rows = read_hourly(cfg), []
    for sub, h in subsets(h0):
        w, e = 2 * np.pi * h["hour"].to_numpy() / 24, h["sun"].to_numpy(float)
        clock = [f(k * w) for k in (1, 2, 3, 4) for f in (np.cos, np.sin)]
        light = [e / 30, *[np.clip(e - k, 0, None) / 30 for k in (-30, -18, -6, 0, 6, 18, 40)]]
        X = np.column_stack([*clock, *light])
        c, s = list(range(8)), [1, 3, *range(8, 16)]              # the sun model may also differ between morning and afternoon
        g, an = pd.factorize(h["uid"] + "|" + h["day"].astype(str))[0], h["group_id"].to_numpy()
        X, n = demean(X, g), h["group_id"].nunique()
        W, fo = draws(n, cfg), folds(n, int(cfg.get("n_folds", 5)), int(cfg.get("seed", 0)))
        for y in SIGNALS:
            M = moments(X, demean(h[y].to_numpy(float), g), an)
            E = {k: held_out(M, v, fo) for k, v in dict(clock=c, sun=s, both=list(range(16))).items()}
            for a, b in (("sun", "clock"), ("both", "clock"), ("both", "sun")):
                rows.append(dict(trips=sub, outcome=y, comparison=f"{a}_vs_{b}", **gain(E[b], E[a], M[2], W),
                                 explained_by_first=1 - E[a].sum() / M[2].sum(), animals=n, hours=len(h)))
    t = pd.DataFrame(rows)
    t.to_csv(out, index=False, float_format="%.5f")
    print(t.round(4).to_string(index=False))


# ---------------------------------------------------------------- individuals

def individuals(cfg, out):
    d, h = read_daily(cfg), read_hourly(cfg)
    F, N, terms, _ = design(d, cfg)
    uid = pd.factorize(d["uid"])[0]
    X = demean(np.hstack([F, N]), uid)
    light = [j for j, t in enumerate(terms) if t in {*cfg["factors"]["light"], *cfg["factors"]["moon"]}]
    meta = d.drop_duplicates("uid").set_index("uid")[["group_id", "trip", "year", "track_tag", "dive_tag"]]
    res = []
    for lab, use in (("nothing", []), ("light", light), ("light_water_travel", list(range(len(terms))))):
        f = meta.copy()
        for y in outcomes():
            v = d[y].to_numpy(float)
            w = np.linalg.lstsq(X, demean(v, uid), rcond=None)[0]
            f[y] = pd.Series(v - F[:, use] @ w[use]).groupby(d["uid"]).mean()
        cols = outcomes()
        if lab == "nothing":                                      # hour of the deepest / longest dives, relative to the average trip
            a = 2 * np.pi * h["hour"] / 24
            for n in SIGNALS:
                v = h[n] - h.groupby(["uid", "day"])[n].transform("mean")
                s, c = (v * np.sin(a)).groupby(h["uid"]).mean(), (v * np.cos(a)).groupby(h["uid"]).mean()
                z = np.arctan2(s, c)
                z0 = np.arctan2(np.sin(z).mean(), np.cos(z).mean())
                f[f"{n}:peak_hour"] = pd.Series(np.angle(np.exp(1j * (z - z0).to_numpy())) * 12 / np.pi, z.index)
                print(f"{n} peaks at {(z0 * 12 / np.pi) % 24:.1f} h local solar time on average")
                cols = cols + [f"{n}:peak_hour"]
        t, types = layers(f, cols, cfg)
        res.append(t.assign(taken_out=lab, group_diff_is=f"{types[-1]} minus {types[0]}"))
    t = pd.concat(res, ignore_index=True)
    t.to_csv(out, index=False, float_format="%.5f")
    print(t.round(3).to_string(index=False))


def summary(cfg, out):
    r, floor = {}, float(cfg.get("min_gain", 0.001))

    def get(n):
        p = os.path.join(cfg["out_dir"], n)
        if os.path.exists(p):
            return pd.read_csv(p)
        print(f"WARNING: missing {p}; that part is left out")

    t = get("sets.csv")
    if t is not None:
        ok = t[(t["low"] > 0) & (t["gain"] >= floor)]
        r["factors_that_help"] = {s: {k: g["outcome"].tolist() for k, g in ok[ok["trips"] == s].groupby("factors")}
                                  for s in t["trips"].unique()}
    t = get("effects.csv")
    if t is not None:
        r["hard_to_separate"] = {s: sorted(g["factor"].unique()) for s, g in t[t["vif"] > 5].groupby("trips")}
    t = get("moon.csv")
    if t is not None:
        r["moonlight"] = t.loc[t["q"] < 0.05, ["test", "trips", "outcome", "bright_minus_dark", "q"]].to_dict("records")
    t = get("clock.csv")
    if t is not None:
        k = t[t["comparison"] == "sun_vs_clock"]
        r["follows"] = {f"{a}, {b}": "sun" if lo > 0 else "clock" if hi < 0 else "unclear"
                        for a, b, lo, hi in zip(k["outcome"], k["trips"], k["low"], k["high"])}
    t = get("individuals.csv")
    if t is not None:
        q = t.get("q_same_type_other_year", pd.Series(np.nan, t.index))
        r["repeats_in_other_years"] = {k: t.loc[(t["taken_out"] == k) & (q < 0.05), "feature"].tolist() for k in t["taken_out"].unique()}
        if "group_low" in t:
            z = (t["group_low"] > 0) | (t["group_high"] < 0)
            r["differs_between_trip_types"] = {k: t.loc[(t["taken_out"] == k) & z, "feature"].tolist()
                                               for k in t["taken_out"].unique()}
    if not r:
        raise SystemExit("STOP: no results to summarise")
    r.update(created=now_utc(), code_versions=code_versions())
    with open(out + ".tmp", "w") as f:
        json.dump(r, f, indent=1)
    os.replace(out + ".tmp", out)
    print(json.dumps({k: v for k, v in r.items() if k != "code_versions"}, indent=1))


STEPS = dict(table=(make_table, "daily.parquet"), effects=(effects, "effects.csv"), moon=(moon_step, "moon.csv"),
             clock=(clock_step, "clock.csv"), individuals=(individuals, "individuals.csv"), summary=(summary, "summary.json"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=list(STEPS))
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    fun, name = STEPS[a.step]
    out = os.path.join(cfg["out_dir"], name)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    if os.path.exists(out) and not a.force:
        print(f"{out} exists")
        return
    fun(cfg, out)


if __name__ == "__main__":
    main()
