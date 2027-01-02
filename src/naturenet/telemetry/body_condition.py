"""
What does body condition at sea go with? Trip-level tests on the daily drift rate (telemetry.drift; up = more buoyant = fatter).

    python -m naturenet.telemetry.body_condition -y config/telemetry/body_condition_nes.yaml

No movement model is used. The matching questions on fitted models (do the movement states, or places of high reward, go with fat gain?)
are in models.irl.trip_phases.

turn    Does condition help to tell on which step an animal turns for home, beyond trip type, day, distance, latitude and departure date?
        Turn = last time it is at 0.9 of its farthest distance. Log score per trip for animals left out; chance = the condition of
        another trip of the same type on the same day.
route   Do animals that keep to their own earlier route fatten faster? loyalty = distance to the routes of other animals of the same trip
        type less the distance to the own earlier route, at the same day of the trip.
start   Do animals that leave fatter stay out for less time, go less far, fatten slower?
pup     Do animals that fattened faster on the long trip come home to give birth? A published result with weighed animals (Robinson et
        al. 2012), so mainly a check that drift rate measures condition here. Pup weight only through probable links: description.
warm    Was the gain smaller in the warm years? Set against every other run of as many years. Few such runs exist: description.

Trip tests are correlations after removing the controls named in the table (not trip length: fattening fast may itself shorten a trip), with intervals over animals and trips shuffled within type.
Steps that start over water shallower than ``min_depth_m`` are left out (rest on the sea floor looks like a drift rate of 0). Drift rate
is not weight: it also changes with gas, tags and pregnancy, and follows feeding with a delay. None of this shows cause.

Config::

    steps: .../steps.parquet               # uid, group_id, rep, time_start, time, trip_day, trip_year, lat, lon, lat2, lon2, home_*, pm
    drift: .../drift_nes_daily.parquet     # uid, date, dr_5d
    drift_column: dr_5d
    cells: .../cells_ocean.npz             # log10_depth
    min_depth_m: 1500
    near_km: 300                           # a trip has returned when it ends this near home
    start_days: [5, 25]                    # condition at the start: mean over these days of the trip
    end_days: 30                           # and at the end: the last so many days
    min_steps: 3
    turn_from_day: 12
    warm_years: {0: [2014, 2015, 2016], 1: [2014, 2015]}      # departure years by trip type (pm)
    metadata_csv: .../NES_TrackingDiving_MetaData.csv         # optional: Animal_HadPup
    links_csv: .../breeding_link_seasons.csv                  # optional: pupwt
    n_permutations: 1000
    out_dir: .../telemetry/body_condition_nes

Writes body_condition.csv, body_condition_trips.csv and body_condition_summary.json.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from .daily_light import _km
from .navigation import chance
from .provenance import code_versions, now_utc
from .rhythms import bh


def load(c):
    """Steps of the real tracks with condition at their start (v), and one row per trip."""
    s = pd.read_parquet(c["steps"])
    s = s[s["rep"] == 0].sort_values(["uid", "time_start"]).reset_index(drop=True)
    s["uid"], s["group"], s["pm"] = s["uid"].astype(str), s["group_id"].astype(str), (s["pm"] > 0.5).astype(int)
    step = (pd.to_datetime(s["time"]) - pd.to_datetime(s["time_start"])).dt.total_seconds().median() / 86400
    s["h"] = _km(s["lat2"], s["lon2"], s["home_lat"], s["home_lon"])
    d = pd.read_parquet(c["drift"], columns=["uid", "date", c.get("drift_column", "dr_5d")])
    d.columns = ["uid", "date", "v"]
    d = d.assign(uid=d["uid"].astype(str), date=pd.to_datetime(d["date"]).dt.tz_localize(None).dt.floor("D")).drop_duplicates(["uid", "date"])
    when = pd.to_datetime(s["time_start"]).dt.tz_localize(None).dt.floor("D")
    s["v"] = d.set_index(["uid", "date"])["v"].reindex(pd.MultiIndex.from_arrays([s["uid"], when])).to_numpy(float)
    z = np.load(c["cells"])
    ny, nx = (int(x) for x in z["shape"])
    r = np.floor((float(z["lat_max"]) - s["lat"].to_numpy()) / float(z["res"])).astype(int)
    k = np.floor((s["lon"].to_numpy() - float(z["lon_min"])) / float(z["res"])).astype(int)
    ok, depth = (r >= 0) & (r < ny) & (k >= 0) & (k < nx), np.full(len(s), np.nan)
    depth[ok] = 10.0 ** z["static"][(r * nx + k)[ok], [str(x) for x in z["static_names"]].index("log10_depth")]
    s.loc[~(depth >= float(c.get("min_depth_m", 1500))), "v"] = np.nan
    g = s.groupby("uid")
    a, e = g.first(), g.last()
    t = a[["group", "pm", "trip_year"]].copy()
    t["leave"] = pd.to_datetime(a["time_start"]) - pd.to_timedelta(a["trip_day"], unit="D")
    t["leave_day"] = t["leave"].dt.day_of_year
    t["leave_day"] -= t.groupby("pm")["leave_day"].transform("median")
    t["length"], t["far_km"] = e["trip_day"] + step, g["h"].max()
    near = float(c.get("near_km", 300))
    usual = t[e["h"] <= near].groupby("pm")["length"].median()
    t["returned"] = (e["h"] <= near) & (t["far_km"] > 2 * near) & (t["length"] >= 0.5 * t["pm"].map(usual).fillna(np.inf))
    s = s.join(t[["length", "far_km", "returned", "leave_day"]], on="uid")
    lo, hi = c.get("start_days", [5, 25])
    w = {"start": s["trip_day"].between(lo, hi), "end": (s["trip_day"] >= s["length"] - float(c.get("end_days", 30))) & (s["trip_day"] > hi)}
    for n, m in w.items():
        q = s[m & s["v"].notna()].groupby("uid").agg(v=("v", "mean"), day=("trip_day", "mean"), n=("v", "size"))
        q = q[q["n"] >= int(c.get("min_steps", 3))]
        t[n], t[n + "_at"] = q["v"], q["day"]
    t.loc[~t["returned"], ["end", "end_at"]] = np.nan
    t["gain"] = t["end"] - t["start"]
    t["rate"] = 100 * t["gain"] / (t["end_at"] - t["start_at"])            # m/s per 100 days
    return s, t, step


# ---------------------------------------------------------------- trip tests

def resid(v, X):
    return v - X @ np.linalg.lstsq(X, v, rcond=None)[0]


def related(t, x, y, controls, c, test, primary=True, what=None):
    """Correlation of x and y over trips, trip type and the controls (own slope per type) taken out of both."""
    d = t[["group", "pm", x, y, *controls]].dropna()
    n = int(c.get("n_permutations", 1000))
    out = dict(test=test, quantity=what or f"{x} with {y}", controls=", ".join(["trip type", *controls]), trips=len(d), animals=d["group"].nunique(), primary=primary)
    if len(d) < int(c.get("min_trips", 25)) or d[x].std() == 0 or d[y].std() == 0:
        print(f"WARNING: {test}, {out['quantity']}: only {len(d)} usable trips, skipped")
        return None
    X = np.column_stack([(d["pm"] == p).to_numpy(float) * f for p in sorted(d["pm"].unique()) for f in [np.ones(len(d)), *(d[q].to_numpy(float) for q in controls)]])
    a, b = resid(d[x].to_numpy(float), X), resid(d[y].to_numpy(float), X)
    g, rng = pd.factorize(d["group"])[0], np.random.default_rng(0)
    S = np.column_stack([np.bincount(g, v) for v in (a * b, a * a, b * b)])
    B = rng.multinomial(len(S), np.ones(len(S)) / len(S), 2000) @ S
    lo, hi = np.nanquantile(B[:, 0] / np.sqrt(B[:, 1] * B[:, 2]), [.025, .975])
    null, at = [], [np.flatnonzero(d["pm"] == p) for p in d["pm"].unique()]
    for _ in range(n):
        q = a.copy()
        for i in at:
            q[i] = a[rng.permutation(i)]
        q = resid(q, X)
        null.append(q @ b / np.sqrt((q @ q) * (b @ b)))
    r = a @ b / np.sqrt((a @ a) * (b @ b))
    return dict(out, estimate=r, low=lo, high=hi, unit="correlation", chance_mean=np.mean(null), p_chance=chance(r, null))


def loyalty(s, t, step, c):
    """Distance (100 km) to the own latest earlier trip of the same type, and to the trips of others, at the same day of the trip."""
    u = t.index.to_numpy()
    k = pd.Series(np.arange(len(u)), index=u)
    b = (s["trip_day"] / step).round().astype(int).to_numpy()
    L = np.full((2, len(u), b.max() + 1), np.nan)
    L[:, k[s["uid"]].to_numpy(), b] = s[["lat", "lon"]].to_numpy().T
    from_ = int(round(float(c.get("turn_from_day", 12)) / step))            # the way out of the colony is shared by all
    own, oth = np.full(len(u), np.nan), np.full(len(u), np.nan)
    gr, pm, lv = t["group"].to_numpy(), t["pm"].to_numpy(), t["leave"].to_numpy()

    def off(i, j):
        v = _km(L[0, i, None, from_:], L[1, i, None, from_:], L[0, j, from_:], L[1, j, from_:])
        m = np.isfinite(v)
        return np.where(m.sum(1) >= 5, np.where(m, v, 0).sum(1) / np.maximum(m.sum(1), 1), np.nan) / 100
    for i in range(len(u)):
        e = np.flatnonzero((gr == gr[i]) & (pm == pm[i]) & (lv < lv[i]))
        o = np.flatnonzero((gr != gr[i]) & (pm == pm[i]))
        if len(e) and len(o):
            own[i] = off(i, e[[np.argmax(lv[e])]])[0]
            v = off(i, o)
            oth[i] = np.nanmedian(v) if np.isfinite(v).any() else np.nan
    return t.assign(off_own=own, off_others=oth, loyalty=oth - own)


# ---------------------------------------------------------------- turn for home

def logistic(X, y, l2=1.0, n=50):
    """Weights of a logistic model (first column constant), Newton steps halved until they help."""
    b, pen = np.r_[np.log(y.mean() / (1 - y.mean())), np.zeros(X.shape[1] - 1)], np.r_[0.0, np.full(X.shape[1] - 1, l2)]

    def value(b):
        e = X @ b
        return (np.logaddexp(0, e) - y * e).sum() + 0.5 * (pen * b * b).sum()
    f = value(b)
    for _ in range(n):
        p = 1 / (1 + np.exp(-(X @ b)))
        d = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + np.diag(pen + 1e-9), X.T @ (y - p) - pen * b)
        k = 1.0
        while k > 1e-6 and (g := value(b + k * d)) > f:
            k /= 2
        if k <= 1e-6:
            break
        b, done, f = b + k * d, f - g < 1e-7 * (1 + abs(f)), g
        if done:
            break
    return b


def turn(s, t, step, c):
    q = s[s["returned"]].copy()
    q["day"] = q["trip_day"] + step                                         # condition is known at the start, the place at the end of a step
    last = q[q["h"] >= 0.9 * q["far_km"]].groupby("uid")["day"].max()
    q["turn"] = q["uid"].map(last)
    b = (q["trip_day"] / step).round().astype(int)
    # condition by trip and step, as the difference from the usual one of its type on that day
    V = q.assign(b=b).pivot_table(index="uid", columns="b", values="v").reindex(columns=range(int(b.max()) + 1))
    typ = t["pm"].reindex(V.index).to_numpy()
    A = V.to_numpy(float).copy()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for p in np.unique(typ):
            A[typ == p] -= np.nanmean(A[typ == p], 0)
    A = pd.DataFrame(A).ffill(axis=1, limit=2).to_numpy()
    R = np.full_like(A, np.nan)
    R[:, 4:] = A[:, 4:] - A[:, :-4]                                         # change over the last 4 steps
    at = pd.Series(np.arange(len(V)), index=V.index)
    q = q.assign(b=b)[(q["trip_day"] >= float(c.get("turn_from_day", 12))) & (q["day"] <= q["turn"]) & q["uid"].isin(V.index)]
    i, j = at[q["uid"]].to_numpy(), q["b"].to_numpy()
    keep = np.isfinite(A[i, j])
    q, i, j = q[keep], i[keep], j[keep]
    y = (q["day"] >= q["turn"]).to_numpy(float)
    if y.sum() < 50:
        print(f"WARNING: turn: only {int(y.sum())} trips with drift rates at the turn, skipped")
        return []
    pm, f = q["pm"].to_numpy(float), [q["day"] / 100, (q["day"] / 100) ** 2, q["h"] / 1000, q["h"] * q["day"] / 1e5, (q["lat2"] - 45) / 10, q["leave_day"] / 30]
    f = [np.asarray(v, float) for v in f]
    f = [(v - v.mean()) / max(v.std(), 1e-9) for v in f]
    pm = pm - pm.mean()
    base = np.column_stack([np.ones(len(q)), pm, *f, *(pm * v for v in f)])
    g = pd.factorize(q["group"])[0]
    fold, trip, rng = np.random.default_rng(0).integers(0, 5, g.max() + 1)[g], pd.factorize(q["uid"])[0], np.random.default_rng(1)
    sa, sr = np.nanstd(A), np.nanstd(R)

    def score(X):
        out = np.zeros(len(y))
        for k in range(5):
            e = X[fold == k] @ logistic(X[fold != k], y[fold != k])
            out[fold == k] = y[fold == k] * e - np.logaddexp(0, e)
        return out

    def fat(i):
        return np.column_stack([np.nan_to_num(A[i, j] / sa), np.nan_to_num(R[i, j] / sr)])
    s0 = score(base)
    X = np.column_stack([base, fat(i)])
    gain, co = score(X) - s0, logistic(X, y)[-2:]
    n_trip = trip.max() + 1
    null, nco = [], []
    for _ in range(min(int(c.get("n_permutations", 1000)), 500)):
        m = np.arange(len(V))
        for p in np.unique(typ):
            w = np.flatnonzero(typ == p)
            m[w] = rng.permutation(w)
        Z = np.column_stack([base, fat(m[i])])
        null.append((score(Z) - s0).sum() / n_trip)
        nco.append(logistic(Z, y)[-2:])
    per = np.bincount(g, gain), np.bincount(g, np.r_[True, trip[1:] != trip[:-1]].astype(float))
    W = rng.multinomial(len(per[0]), np.ones(len(per[0])) / len(per[0]), 2000)
    lo, hi = np.quantile((W @ per[0]) / np.maximum(W @ per[1], 1e-9), [.025, .975])
    o = dict(test="turn", controls="trip type, day, distance, latitude, departure date", trips=int(n_trip), animals=int(g.max() + 1))
    e = gain.sum() / n_trip
    rows = [dict(o, quantity="condition helps to tell the turn for home", estimate=e, low=lo, high=hi, unit="log score per trip", chance_mean=np.mean(null),
                 p_chance=chance(e, null, two_sided=False), primary=True)]
    for k, n in enumerate(("fatter than usual for the day", "fattened more over the last 4 steps")):
        rows.append(dict(o, quantity=f"turn more likely when {n}", estimate=co[k], low=np.nan, high=np.nan, unit="log odds per sd", chance_mean=np.mean([v[k] for v in nco]),
                         p_chance=chance(co[k], [v[k] for v in nco]), primary=False))
    return rows


# ---------------------------------------------------------------- warm years and pups

def warm(t, c):
    rows = []
    for pm, years in (c.get("warm_years") or {}).items():
        d = t[(t["pm"] == int(pm)) & t["rate"].notna() & t["start"].notna()].copy()
        have = sorted(int(y) for y in d["trip_year"].unique())
        k, flag = len(years), d["trip_year"].isin(years)
        if flag.sum() < 8 or (~flag).sum() < 20:
            print(f"WARNING: warm, type {pm}: {int(flag.sum())} warm trips of {len(d)}, skipped")
            continue
        r = resid(d["rate"].to_numpy(), np.column_stack([np.ones(len(d)), d["start"], d["leave_day"]]))

        def diff(ys):
            m = d["trip_year"].isin(ys).to_numpy()
            return r[m].mean() - r[~m].mean() if m.sum() >= 8 else np.nan
        g, rng = pd.factorize(d["group"])[0], np.random.default_rng(0)
        W = rng.multinomial(g.max() + 1, np.ones(g.max() + 1) / (g.max() + 1), 2000)[:, g]
        f = flag.to_numpy()
        B = (W[:, f] @ r[f]) / np.maximum(W[:, f].sum(1), 1) - (W[:, ~f] @ r[~f]) / np.maximum(W[:, ~f].sum(1), 1)
        null = [v for v in (diff(range(a, a + k)) for a in have if set(range(a, a + k)) <= set(have) and not set(range(a, a + k)) & set(years)) if np.isfinite(v)]
        rows.append(dict(test="warm", quantity=f"gain rate in {years[0]}-{years[-1]} less other years, {'long' if int(pm) else 'short'} trips",
                         controls="condition at the start, departure date", trips=len(d), animals=d["group"].nunique(), estimate=diff(years), low=np.quantile(B, .025),
                         high=np.quantile(B, .975), unit=f"m/s per 100 days; {int(f.sum())} warm trips, {len(null)} other runs of years",
                         chance_mean=np.mean(null) if null else np.nan, p_chance=chance(diff(years), null), primary=False))
    return rows


def pups(t, c):
    p = c.get("metadata_csv")
    if not p or not os.path.exists(p):
        print(f"WARNING: no metadata ({p}); pup left out")
        return t
    m = pd.read_csv(p, encoding="latin1")
    m.index = m["Deployment_ID"].astype(str)
    t["pup"] = m["Animal_HadPup"].astype(str).str.strip().str.upper().str[:3].map({"Y": 1.0, "YES": 1.0, "N": 0.0, "NO": 0.0}).groupby(level=0).first() \
        .reindex(t.index.str.extract(r"(\d{7})")[0]).to_numpy()
    if not t["pup"].notna().any():
        print("WARNING: no uid holds a deployment number of the metadata; pup left out")
    q = c.get("links_csv")
    if q and os.path.exists(q):
        w = pd.read_csv(q)
        w = w[pd.to_numeric(w["pupwt"], errors="coerce") > 0].assign(animal=w["animal"].astype(str)).groupby(["animal", "season"])["pupwt"].first()
        arr = t["leave"] + pd.to_timedelta(t["length"], unit="D")
        an = m["Animal_ID"].astype(str).groupby(level=0).first().reindex(t.index.str.extract(r"(\d{7})")[0]).to_numpy()
        t["pup_kg"] = w.reindex(pd.MultiIndex.from_arrays([an, arr.dt.year + (arr.dt.month >= 11)])).to_numpy()
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-y", "--yaml", required=True)
    with open(ap.parse_args(argv).yaml) as f:
        c = yaml.safe_load(f)
    for k in ("steps", "drift", "cells"):
        if not os.path.exists(c[k]):
            raise SystemExit(f"STOP: {c[k]} not found")
    s, t, step = load(c)
    print(f"{len(t)} trips, {int(t['returned'].sum())} returned, {int(t['rate'].notna().sum())} with a gain rate; median rate by type "
          f"{t.groupby('pm')['rate'].median().round(3).to_dict()} m/s per 100 days", flush=True)
    t = pups(loyalty(s, t, step, c), c)
    rows = turn(s, t, step, c)
    ret, long = t[t["returned"]], t[t["returned"] & (t["pm"] == 1)]
    rows += [related(ret, "loyalty", "rate", ["start", "off_others"], c, "route", what="keeps to its own earlier route, fattens faster"),
             related(ret, "off_others", "rate", ["start"], c, "route", False, "far from the routes of others, fattens faster"),
             related(ret, "start", "length", ["leave_day"], c, "start", what="leaves fatter, stays out longer"),
             related(ret, "start", "far_km", ["leave_day"], c, "start", what="leaves fatter, goes farther"),
             related(ret, "start", "rate", ["leave_day"], c, "start", False, "leaves fatter, fattens faster (partly true of any noisy start)")]
    if "pup" in t:
        rows.append(related(long, "rate", "pup", ["start"], c, "pup", what="fattened faster, gave birth"))
    if "pup_kg" in t:
        rows.append(related(long, "rate", "pup_kg", ["start"], dict(c, min_trips=12), "pup", False, "fattened faster, heavier pup at weaning"))
    rows = pd.DataFrame([r for r in rows + warm(t, c) if r])
    if rows.empty:
        raise SystemExit("STOP: no test had enough trips")
    rows["q"] = np.nan
    rows.loc[rows["primary"], "q"] = bh(rows.loc[rows["primary"], "p_chance"])
    rows["holds"] = rows["primary"] & (rows["q"] < 0.05) & (rows["low"] * rows["high"] > 0)
    os.makedirs(c["out_dir"], exist_ok=True)
    t.drop(columns="leave").reset_index().to_csv(os.path.join(c["out_dir"], "body_condition_trips.csv"), index=False, float_format="%.5f")
    rows.to_csv(os.path.join(c["out_dir"], "body_condition.csv"), index=False, float_format="%.5f")
    p = os.path.join(c["out_dir"], "body_condition_summary.json")
    with open(p + ".tmp", "w") as f:
        json.dump(dict(results={f"{r.test}: {r.quantity}": dict(estimate=round(r.estimate, 4), p_chance=round(r.p_chance, 4), primary=bool(r.primary), holds=bool(r.holds))
                                for r in rows.itertuples()}, created=now_utc(), code_versions=code_versions()), f, indent=1)
    os.replace(p + ".tmp", p)
    pd.set_option("display.width", 230)
    pd.set_option("display.max_colwidth", 70)
    print(rows[["test", "quantity", "estimate", "low", "high", "chance_mean", "p_chance", "q", "holds", "trips", "animals"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
