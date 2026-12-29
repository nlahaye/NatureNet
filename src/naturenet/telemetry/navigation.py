"""
Do travelling animals steer by the magnetic field, the moon or the stars?

    python -m naturenet.telemetry.navigation table   -y navigation_nes.yaml
    python -m naturenet.telemetry.navigation compass -y navigation_nes.yaml     # also: map, drift, storms, moon, stars
    python -m naturenet.telemetry.navigation moon_check -y navigation_nes.yaml  # a bend toward the moon: seen, or a tide?
    python -m naturenet.telemetry.navigation sky     -y navigation_nes.yaml     # step conditions for models.irl.layered_reward
    python -m naturenet.telemetry.navigation summary -y navigation_nes.yaml

Only directed travel is used: over five days around a step the net distance is nearly as long as the path, and fast. The window
is much longer than a night, so nights are not chosen by how straight they were. Courses are corrected for ocean currents where
the scenes have them. Steps count by how certain their course is (spread over the location-error copies of the track). Outbound
and homeward travel are separated at the farthest point. Intervals: bootstrap over animals.

compass  Within a leg, does the course change with the magnetic declination (magnetic compass, slope 1), with the convergence of
         a great circle, with the direction of the sunset, or, on the way home, with the direction of the colony?
map      On the way home, is the course drawn to where inclination and intensity, extrapolated from the local field, reach the
         values of the colony? (two-coordinate magnetic map, slope 1)
drift    The field changes from year to year. Is the latitude at which seals cross rings around the colony shifted like the
         latitude that has the colony's inclination or intensity? Only as many data points as years.
storms   Is steering less steady in magnetic storms (3-hourly ap index)?
moon     Is it steadier under the moon, and does the course bend toward the moon?
moon_check  Follow-up of a bend toward the moon, four parts in one regression: moon up and more than half lit under a clear sky, the
         same under cloud, moon up and less than half lit, and moon below the horizon (bend toward the point opposite to it: the
         twice-daily tide is the same half a lunar day later). An animal that sees the moon bends only in the first. Main question: is
         the bend under a clear sky larger than under cloud? Bends that come with clear or overcast weather whatever the moon does are
         taken out first. Once-daily tides are not covered by the fourth part, and thin cloud may let the moon through.
stars    In dark hours without a moon, is it steadier under a clear sky? The same test by day has to show less.

Chance check: each cue is replaced by itself from the wrong place (field turned around the Earth's axis) or the wrong date
(storms, moon and clouds shifted), leaving the tracks as they are. A result counts when its interval excludes 0, it beats these
replacements, and it survives the correction for the number of tests within its question (Benjamini-Hochberg). Six questions are
asked, so one lone pass among them is weak evidence.

What this cannot show: a track over ground is not the heading of the animal; positions are smoothed; the field at a place hardly
changes, so it also stands for the place itself; which stars are used cannot be told. A pass is a pattern worth an experiment.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from .daily_light import _km, _near, check_moon, draws, hours, moon_position, moonlight, solve, sun
from .ingest import read_tracks
from .magnetic_field import Field
from .provenance import code_versions, now_utc
from .rhythms import bh, load_animals
from .schema import read_manifest_or_warn

STEP = 6                                                          # hours
TESTS = ("compass", "map", "drift", "storms", "moon", "stars")


# ---------------------------------------------------------------- helpers

def bearing(la0, lo0, la1, lo1):
    a, b, d = np.radians(la0), np.radians(la1), np.radians(np.asarray(lo1) - np.asarray(lo0))
    return np.degrees(np.arctan2(np.sin(d) * np.cos(b), np.cos(a) * np.sin(b) - np.sin(a) * np.cos(b) * np.cos(d))) % 360


def turn(a):
    return (np.asarray(a, float) + 180) % 360 - 180


def turns(cfg):
    """Rotations of the field used as chance check: first, last, step (degrees)."""
    a, b, c = cfg["rotations"]
    return np.arange(a, b + c / 2, c).tolist()


def year_of(h):
    return 1970 + np.asarray(h, float) / (24 * 365.2425)


def sunset(lat, h):
    """Azimuth of the sunset (degrees); NaN where the sun does not set."""
    n = np.asarray(h, float) / 24 - 10957.5                       # days since 2000-01-01 12:00
    g = np.radians(357.528 + 0.9856003 * n)
    lam = np.radians(280.460 + 0.9856474 * n + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g))
    c = 0.39777 * np.sin(lam) / np.cos(np.radians(lat))
    return 360 - np.degrees(np.arccos(np.where(np.abs(c) <= 1, c, np.nan)))


class Storms:
    def __init__(self, path):
        d = pd.read_csv(path, sep=r"\s+", comment="#", header=None, usecols=[0, 1, 2, 3, 8], names=["y", "m", "d", "h", "ap"])
        t = hours(pd.to_datetime(dict(year=d["y"], month=d["m"], day=d["d"]))) + d["h"].to_numpy(float)
        self.t0, self.ap = t[0], np.full(int((t[-1] - t[0]) // 3) + 1, np.nan)
        self.ap[((t - self.t0) // 3).astype(int)] = d["ap"].where(d["ap"] >= 0)

    def mean(self, h, before=24.0, after=STEP):
        """Mean ap from ``before`` hours before h to ``after`` hours after it."""
        i = np.floor((np.asarray(h, float)[:, None] + np.arange(-before, after, 3)[None] - self.t0) / 3).astype(int)
        v = np.where((i >= 0) & (i < len(self.ap)), self.ap[np.clip(i, 0, len(self.ap) - 1)], np.nan)
        return v.mean(1)


class Weather:
    """Cloud cover and wind speed of ERA5 at the nearest cell and time (NaN outside)."""

    def __init__(self, folder):
        fs = sorted(f for f in (os.listdir(folder) if os.path.isdir(folder) else []) if f.startswith("era5_") and f.endswith(".npz")
                    and ".tmp" not in f)
        self.ok = bool(fs)
        if not fs:
            print(f"WARNING: no cloud and wind files in {folder}; tests that need them are skipped")
            return
        z = [np.load(os.path.join(folder, f)) for f in fs]
        self.t, self.la, self.lo = np.concatenate([q["hours"] for q in z]), z[0]["latitude"], z[0]["longitude"]
        self.cloud = np.concatenate([q["total_cloud_cover"] for q in z])
        self.wind = np.hypot(*(np.concatenate([q[f"10m_{c}_component_of_wind"] for q in z]) for c in "uv"))

    def at(self, name, lat, lon, h):
        if not self.ok:
            return np.full(len(lat), np.nan)
        h, lon = np.asarray(h, float), turn(lon)
        i = np.clip(np.searchsorted(self.t, h), 1, len(self.t) - 1)
        i = np.where(np.abs(self.t[i - 1] - h) <= np.abs(self.t[i] - h), i - 1, i)
        r, c = (np.clip(np.rint((np.asarray(x, float) - a[0]) / (a[1] - a[0])).astype(int), 0, len(a) - 1)
                for x, a in ((lat, self.la), (lon, self.lo)))
        far = (np.abs(self.t[i] - h) > 3.01) | (np.abs(self.la[r] - lat) > 1.5) | (np.abs(self.lo[c] - lon) > 1.5)
        return np.where(far, np.nan, getattr(self, name)[i, r, c])


# ---------------------------------------------------------------- table of steps

def grid_steps(t, la, lo, dt, gap):
    """Positions on a regular UTC grid (multiples of dt hours), NaN in gaps. lo is unwrapped."""
    g = np.arange(np.ceil(t[0] / dt) * dt, t[-1] + 1e-6, dt)
    return g, _near(g, t, la, gap), _near(g, t, lo, gap)


def one_track(u, t, la, lo, home, cfg):
    gap, half = float(cfg.get("track_gap_h", 6)), float(cfg.get("window_h", 120)) / 2
    g, a, b = grid_steps(t, la, lo, STEP, gap)
    if len(g) < 4 * half / STEP:
        return None
    x = pd.DataFrame(dict(uid=u, h=g[:-1], lat=a[:-1], lon=b[:-1], lat2=a[1:], lon2=b[1:]))
    x["km"] = _km(x["lat"], x["lon"], x["lat2"], x["lon2"])
    x["course"] = bearing(x["lat"], x["lon"], x["lat2"], x["lon2"])
    k = int(half // STEP)
    n = len(g)
    i = np.arange(n - 1)
    lo_, hi_ = i - k, i + 1 + k
    ok = (lo_ >= 0) & (hi_ < n)
    p, q = np.clip(lo_, 0, n - 1), np.clip(hi_, 0, n - 1)
    seg = np.r_[0, np.cumsum(np.isnan(x["km"].to_numpy()))]       # windows with a gap are left out
    path = np.r_[0, np.cumsum(np.nan_to_num(x["km"].to_numpy()))]
    net = _km(a[p], b[p], a[q], b[q])
    ok &= seg[p] == seg[q]
    x["straight"] = np.where(ok, net / np.maximum(path[q] - path[p], 1e-6), np.nan)
    x["km_day"] = np.where(ok, net / ((2 * k + 1) * STEP / 24), np.nan)
    x["run"] = np.where(ok, bearing(a[p], b[p], a[q], b[q]), np.nan)
    far = _km(home[0], home[1], a, b)
    x["home_km"] = far[:-1]
    x["homeward"] = i >= np.nanargmax(far)
    x["progress"] = 2 * i / max(n - 2, 1) - 1
    return x


def spread(cfg, S, dts):
    """Circular spread (degrees) of the course of every step over the location-error copies."""
    p, out = cfg.get("augmented_csv"), {d: np.full(len(S[d]), np.nan) for d in dts}
    if not p or not os.path.exists(p):
        print(f"WARNING: no location-error copies ({p}); every step counts the same")
        return out
    d = pd.read_csv(p, usecols=["uid", "timestamp", "latitude", "longitude"], dtype={"uid": str})
    x = d["uid"].str.extract(r"^(.*?)__aug(\d+)$")
    d["base"] = x[0]
    d = d[d["base"].isin(S[dts[0]]["uid"].unique())]
    d["h"] = hours(pd.to_datetime(d["timestamp"], format="mixed", utc=True).dt.tz_convert(None))
    C = {k: np.zeros(len(S[k]), complex) for k in dts}
    N = {k: np.zeros(len(S[k])) for k in dts}
    rows = {k: S[k].groupby("uid").indices for k in dts}
    for (u, _), g in d.groupby(["base", "uid"], sort=False):
        t, i = np.unique(g["h"].to_numpy(float), return_index=True)
        la, lo = g["latitude"].to_numpy(float)[i], np.degrees(np.unwrap(np.radians(g["longitude"].to_numpy(float)[i])))
        for k in dts:
            j = rows[k].get(u)
            if j is None or len(t) < 2:
                continue
            h = S[k]["h"].to_numpy(float)[j]
            c = bearing(*(_near(h + e, t, v, 6) for e in (0, k) for v in (la, lo)))
            ok = np.isfinite(c)
            C[k][j[ok]] += np.exp(1j * np.radians(c[ok]))
            N[k][j[ok]] += 1
    for k in dts:
        r = np.clip(np.abs(C[k]) / np.maximum(N[k], 1), 1e-6, 1)
        out[k] = np.where(N[k] >= 3, np.degrees(np.sqrt(-2 * np.log(r))), np.nan)
    print("median course spread over copies: " + ", ".join(f"{k} h {np.nanmedian(v):.0f} degrees" for k, v in out.items()))
    return out


def through_water(cfg, x, dt):
    """Course and distance without the current of the day; as over ground where no current is known."""
    x["course_w"], x["current"] = x["course"], False
    try:
        from naturenet.environment.scene_stack import SceneStack
        st = SceneStack(cfg["scene_index_csv"], cfg["env_meta_json"], mode="past_only", max_age_days=1)
    except (OSError, KeyError, ValueError) as e:
        print(f"WARNING: no ocean scenes, courses are over ground: {e}")
        return x
    pair = next((p for p in cfg["currents"] if all(c in st.channels for c in p)), None)
    if pair is None:
        print(f"WARNING: none of the currents {cfg['currents']} is in the scenes; courses are over ground")
        return x
    v = st.sample(x["lat"].to_numpy(), turn(x["lon"].to_numpy()), (x["h"].to_numpy() * 3600).astype("int64").astype("datetime64[s]"), channels=list(pair))
    cu, cv = (np.asarray(v[c], float) * 3.6 * dt for c in pair)   # m/s -> km per step
    r = np.radians(x["course"].to_numpy(float))
    e, n = x["km"].to_numpy(float) * np.sin(r) - cu, x["km"].to_numpy(float) * np.cos(r) - cv
    ok = np.isfinite(e) & np.isfinite(n)
    x["course_w"] = np.where(ok, np.degrees(np.arctan2(e, n)) % 360, x["course"])
    x["current"] = ok
    print(f"currents {pair}: known for {ok.mean():.0%} of the {dt} h steps, median change of course "
          f"{np.nanmedian(np.abs(turn(x['course_w'] - x['course']))[ok]) if ok.any() else np.nan:.1f} degrees")
    return x


def make_table(cfg, out):
    man = read_manifest_or_warn(cfg["tracks_manifest"], "navigation")
    if man is None:
        raise SystemExit("STOP: no track manifest (plan 01)")
    an = load_animals(cfg)
    tk = read_tracks(man["tracks"])
    tk = tk[tk["uid"].isin(an.index)]
    P = []
    for u, g in tk.groupby("uid"):
        t, i = np.unique(hours(g["timestamp"]), return_index=True)
        if len(t) < 50:
            continue
        la, lo = g["latitude"].to_numpy(float)[i], np.degrees(np.unwrap(np.radians(g["longitude"].to_numpy(float)[i])))
        x = one_track(u, t, la, lo, (la[0], lo[0]), cfg)
        if x is not None:
            x["home_lat"], x["home_lon"] = la[0], lo[0]
            P.append(x)
    S = pd.concat(P, ignore_index=True)
    S = S.join(an[["group_id", "trip", "year"]], on="uid")
    S["group_id"] = S["group_id"].astype(str)
    S = S.sort_values(["group_id", "uid", "h"]).reset_index(drop=True)
    # crossings of the rings around the colony, homeward, before anything is selected
    rings = []
    for r in cfg["drift"]["rings_km"]:
        q = S[S["homeward"] & (S["home_km"] >= r)].groupby("uid").tail(1)
        rings.append(q[q["home_km"] < r + 300].assign(ring_km=r))
    pd.concat(rings, ignore_index=True).to_parquet(os.path.join(cfg["out_dir"], "rings.parquet"), index=False)
    ok = S["km"].notna() & (S["straight"] >= float(cfg["min_straight"])) & (S["km_day"] >= float(cfg["min_km_day"])) & (S["km"] > 1)
    print(f"{len(S)} steps of {S['uid'].nunique()} trips; {ok.mean():.1%} are directed travel")
    # daily steps for the compass and map tests: noon to noon is not needed, any fixed 24 h
    D = S[S["h"] % 24 == 0].copy()
    e = S[["uid", "h", "lat", "lon"]].assign(h=S["h"] - 24).rename(columns=dict(lat="lat_e", lon="lon_e"))
    D = D.drop(columns=["lat2", "lon2", "km", "course"]).merge(e, on=["uid", "h"]).rename(columns=dict(lat_e="lat2", lon_e="lon2"))
    D["km"], D["course"] = _km(D["lat"], D["lon"], D["lat2"], D["lon2"]), bearing(D["lat"], D["lon"], D["lat2"], D["lon2"])
    D = D[D["km"].notna() & (D["straight"] >= float(cfg["min_straight"])) & (D["km_day"] >= float(cfg["min_km_day"])) & (D["km"] > 10)]
    D = D.sort_values(["group_id", "uid", "h"]).reset_index(drop=True)
    S = S[ok].reset_index(drop=True)
    new = (D["uid"] != D["uid"].shift()) | (D["h"] - D["h"].shift() > 24) | (D["homeward"] != D["homeward"].shift())
    D["leg"] = new.cumsum()
    D = D[D.groupby("leg")["h"].transform("size") >= int(cfg.get("min_leg_days", 5))].reset_index(drop=True)
    S, D = through_water(cfg, S, STEP), through_water(cfg, D, 24)
    sp, fl = spread(cfg, {STEP: S, 24: D}, (STEP, 24)), float(cfg.get("noise_floor_deg", 10))
    for x, k in ((S, STEP), (D, 24)):
        v = np.where(np.isfinite(sp[k]), sp[k], np.nanmedian(sp[k]) if np.isfinite(sp[k]).any() else 0.0)
        x["w"] = 1 / (v ** 2 + fl ** 2)
        x["w"] /= x["w"].mean()
    S["dev"] = turn(S["course_w"] - S["run"])
    mid = (S["lat"].to_numpy(), S["lon"].to_numpy(), S["h"].to_numpy() + STEP / 2)
    S["sun"] = sun(*mid)
    print(f"{len(S)} directed 6 h steps of {S['uid'].nunique()} trips; {len(D)} days in {D['leg'].nunique()} legs of "
          f"{D['uid'].nunique()} trips")
    if S["uid"].nunique() < 30 or D["leg"].nunique() < 30:
        raise SystemExit("STOP: too little directed travel; lower min_straight or min_km_day")
    D.to_parquet(os.path.join(cfg["out_dir"], "days.parquet"), index=False, compression="zstd")
    S.to_parquet(out + ".tmp", index=False, compression="zstd")
    os.replace(out + ".tmp", out)


# ---------------------------------------------------------------- weighted regression within groups

class Within:
    """y on X, both without their weighted mean per group, with intervals over animals. Rows have to be sorted by animal."""

    def __init__(self, y, C, w, group, animal, cfg):
        self.w, self.g, self.n = np.asarray(w, float), pd.factorize(group)[0], None
        self.sw = np.bincount(self.g, self.w)
        self.r = np.sqrt(self.w)
        self.edge = np.flatnonzero(np.r_[True, animal[1:] != animal[:-1]])
        self.y, self.C = self.dm(np.asarray(y, float)), np.column_stack([self.dm(c) for c in C]) if len(C) else np.zeros((len(self.w), 0))
        self.W, self.animals = draws(len(self.edge), cfg), len(self.edge)

    def dm(self, v):
        return (v - (np.bincount(self.g, self.w * v) / self.sw)[self.g]) * self.r

    def fit(self, X, ci=True):
        """Coefficients of the columns X (list), with the controls in the model; bootstrap intervals when ci."""
        k = len(X)
        A = np.column_stack([*(self.dm(np.asarray(v, float)) for v in X), self.C])
        if not ci:
            return solve(A.T @ A, A.T @ self.y)[:k]
        M = np.add.reduceat(A[:, :, None] * A[:, None, :], self.edge, axis=0)
        b = np.add.reduceat(A * self.y[:, None], self.edge, axis=0)
        w = solve(M.sum(0), b.sum(0))
        B = solve(np.einsum("ws,sij->wij", self.W, M), self.W @ b)[:, :k]
        return w[:k], np.quantile(B, .025, 0), np.quantile(B, .975, 0), B


def chance(value, null, two_sided=True):
    null = np.asarray([v for v in null if np.isfinite(v)], float)
    if not len(null):
        return np.nan
    m = null.mean() if two_sided else 0.0
    hit = np.abs(null - m) >= abs(value - m) - 1e-12 if two_sided else null >= value - 1e-12
    return (1 + hit.sum()) / (1 + len(null))


def row(test, travel, what, est, lo, hi, null, unit, expect, n, animals, primary=True, two_sided=True):
    null = np.asarray(null, float)
    return dict(test=test, travel=travel, quantity=what, estimate=est, low=lo, high=hi, unit=unit, if_used=expect,
                chance_mean=np.nanmean(null) if len(null) else np.nan, p_chance=chance(est, null, two_sided), steps=n, animals=animals,
                primary=primary)


def read(cfg, name):
    p = os.path.join(cfg["out_dir"], name)
    if not os.path.exists(p):
        raise SystemExit(f"STOP: {p} not found; run the table step first")
    return pd.read_parquet(p)


def travel_types(d):
    for hw, n in ((False, "outbound"), (True, "homeward")):
        q = d[d["homeward"] == hw].reset_index(drop=True)
        if q["group_id"].nunique() >= 20:
            yield n, q


# ---------------------------------------------------------------- magnetic compass and map

def compass(cfg):
    """All predictors are changes since the start of the leg, in degrees, so a compass that is used has slope 1."""
    D, f, out = read(cfg, "days.parquet"), Field(cfg["igrf"]), []
    for name, d in travel_types(D):
        leg = d["leg"].to_numpy()
        first = np.r_[True, leg[1:] != leg[:-1]]
        start = np.maximum.accumulate(np.where(first, np.arange(len(d)), 0))
        c = d["course_w"].to_numpy(float)
        ref = np.degrees(np.angle(pd.Series(np.exp(1j * np.radians(c))).groupby(leg).transform("sum").to_numpy()))
        y = turn(c - ref)
        ok = np.abs(y) < 90                                       # a turn away from the leg is not steering
        lat, lon, h = (d[v].to_numpy(float) for v in ("lat", "lon", "h"))
        step = np.r_[0, np.diff(lon) * np.sin(np.radians((lat[1:] + lat[:-1]) / 2))]
        step[first] = 0
        gc = np.cumsum(step)
        gc -= gc[start]
        ss = sunset(lat, h)
        ok &= np.isfinite(ss)

        def decl(deg):
            v = f.elements(lat, lon + deg, year_of(h))["declination"]
            return turn(v - v[start])

        P = {"declination": decl(0), "great_circle": gc, "sunset": turn(ss - ss[start])}
        if name == "homeward":
            b = np.asarray(bearing(lat, lon, d["home_lat"], d["home_lon"]), float)
            P["home_direction"] = turn(b - b[start])
            ok &= np.abs(P["home_direction"]) < 90
        i = np.flatnonzero(ok)
        W = Within(y[i], [], d["w"].to_numpy()[i], leg[i], d["group_id"].to_numpy()[i], cfg)
        names = list(P)
        est, lo, hi, _ = W.fit([P[k][i] for k in names])
        rot = [decl(r)[i] for r in turns(cfg)]
        null = [W.fit([v, *(P[k][i] for k in names[1:])], ci=False)[0] for v in rot]
        for j, k in enumerate(names):
            out.append(row("magnetic_compass" if j == 0 else "compass_other", name, f"slope on {k}", est[j], lo[j], hi[j],
                           null if j == 0 else [], "degrees per degree", 1, len(i), W.animals, primary=j == 0))
        # no free parameter: how much of the change of course does each rule explain by itself?
        yy = (W.y ** 2).sum()

        def share(v):
            e = np.add.reduceat(W.y ** 2 - (W.y - W.dm(v)) ** 2, W.edge)
            return e, e.sum() / yy

        per = np.add.reduceat(W.y ** 2, W.edge)
        for k in names:
            e, s = share(P[k][i])
            b = (W.W @ e) / (W.W @ per)
            out.append(row("compass_rule", name, f"variance explained by constant angle to {k}", s, *np.quantile(b, [.025, .975]),
                           [share(v)[1] for v in rot] if k == "declination" else [], "share", "> 0", len(i), W.animals, False, False))
        out.append(dict(test="info", travel=name, quantity="sd of declination within legs", estimate=float(np.std(W.dm(P["declination"][i]) / W.r)),
                        unit="degrees", steps=len(i), animals=W.animals, primary=False))
    return out


def magnetic_goal(f, lat, lon, h, home_lat, home_lon, deg):
    """Direction in which inclination and intensity reach the colony's values, from the local gradients. NaN where the two
    gradients are nearly parallel."""
    y, e = year_of(h), 0.25
    k = lambda a, b: f.elements(a, b + deg, y)                    # noqa: E731
    here, home, n, s, ea, we = k(lat, lon), k(home_lat, home_lon), k(lat + e, lon), k(lat - e, lon), k(lat, lon + e), k(lat, lon - e)
    ky, kx = 2 * e * 111.195, 2 * e * 111.195 * np.cos(np.radians(lat))
    J = {q: ((ea[q] - we[q]) / kx, (n[q] - s[q]) / ky) for q in ("inclination", "intensity")}
    (a, b), (c, d) = J["inclination"], J["intensity"]
    r, t = home["inclination"] - here["inclination"], home["intensity"] - here["intensity"]
    det = a * d - b * c
    sinus = np.abs(det) / np.maximum(np.hypot(a, b) * np.hypot(c, d), 1e-30)
    x, z = (r * d - b * t) / det, (a * t - r * c) / det
    return np.where(sinus > np.sin(np.radians(10)), np.degrees(np.arctan2(x, z)) % 360, np.nan)


def magnetic_map(cfg):
    D, f = read(cfg, "days.parquet"), Field(cfg["igrf"])
    d = D[D["homeward"] & (D["home_km"] >= float(cfg.get("map_min_km", 300)))].reset_index(drop=True)
    lat, lon, h, hl, ho = (d[v].to_numpy(float) for v in ("lat", "lon", "h", "home_lat", "home_lon"))
    b = bearing(lat, lon, hl, ho)
    e = turn(d["course_w"].to_numpy(float) - b)
    out = []
    pred = [np.sin(np.radians(turn(magnetic_goal(f, lat, lon, h, hl, ho, r) - b))) for r in [0, *turns(cfg)]]
    ok = (np.abs(e) < 90) & np.isfinite(pred[0])
    if d.loc[ok, "group_id"].nunique() < 20:
        print("WARNING: magnetic map: fewer than 20 animals with usable field gradients; skipped")
        return out
    y, C = np.sin(np.radians(e)), [np.sin(np.radians(b)), np.cos(np.radians(b)), np.log(d["home_km"].to_numpy(float))]
    g = d["trip"].to_numpy()

    def one(p, m, ci):
        W = Within(y[m], [c[m] for c in C], d["w"].to_numpy()[m], g[m], d["group_id"].to_numpy()[m], cfg)
        return W.fit([p[m]], ci), W.animals
    (est, lo, hi, _), n = one(pred[0], ok, True)
    null = []
    for p in pred[1:]:
        m = (np.abs(e) < 90) & np.isfinite(p)
        if m.sum() > 0.5 * ok.sum():
            null.append(one(p, m, False)[0][0])
    out.append(row("magnetic_map", "homeward", "slope on the direction of the magnetic goal", est[0], lo[0], hi[0], null, "sine per sine", 1,
                   int(ok.sum()), n))
    return out


def drift(cfg):
    """Does the crossing latitude of homeward seals follow the latitude that has the colony's inclination or intensity?"""
    R, f, out = read(cfg, "rings.parquet"), Field(cfg["igrf"]), []
    rng, n = np.random.default_rng(int(cfg.get("seed", 0))), int(cfg.get("n_permutations", 2000))
    grid = np.arange(-15, 15.01, 0.05)
    for r, d in R.groupby("ring_km"):
        d = d.reset_index(drop=True)
        yr = np.floor(year_of(d["h"])).astype(int)
        years, yi = np.unique(yr, return_inverse=True)
        if len(years) < 8:
            print(f"WARNING: drift, {r} km: only {len(years)} years")
            continue
        lat0, lon0, hl, ho = d["lat"].median(), d["lon"].median(), d["home_lat"].median(), d["home_lon"].median()
        y = d["lat"].to_numpy(float)
        T = pd.get_dummies(d["trip"]).to_numpy(float)
        for q in ("inclination", "intensity"):
            iso = []
            for v in years + 0.5:
                want = f.elements(hl, ho, v)[q]
                have = f.elements(lat0 + grid, np.full(len(grid), lon0), np.full(len(grid), v))[q] - want
                s = np.flatnonzero(np.sign(have[1:]) != np.sign(have[:-1]))
                s = s[np.argmin(np.abs(grid[s]))] if len(s) else None
                iso.append(np.nan if s is None else lat0 + grid[s] + 0.05 * have[s] / (have[s] - have[s + 1]))
            iso = np.array(iso)
            if np.isnan(iso).any():
                print(f"WARNING: drift, {r} km, {q}: the colony's value is not found within 15 degrees of the route; skipped")
                continue

            def slope(z, w):
                X = np.column_stack([z, T * 1.0])
                A = X.T @ (w[:, None] * X)
                return (np.linalg.pinv(A) @ (X.T @ (w * y)))[0]

            z = iso - iso.mean()
            est, one = slope(z[yi], np.ones(len(y))), np.ones(len(y))
            null = [slope(rng.permutation(z)[yi], one) for _ in range(n)]
            boot = [slope(z[yi], np.bincount(rng.integers(0, len(years), len(years)), minlength=len(years))[yi].astype(float))
                    for _ in range(int(cfg.get("n_bootstrap", 1000)))]
            lo, hi = np.quantile(boot, [.025, .975])
            out.append(row("magnetic_drift", "homeward", f"slope of the crossing latitude at {r} km on the {q} isoline", est, lo, hi, null,
                           "degrees per degree", 1, len(y), d["group_id"].nunique()))
            out.append(dict(test="info", travel="homeward", quantity=f"isoline shift over the years, {q}, {r} km", estimate=float(np.ptp(iso)),
                            unit="degrees of latitude", steps=len(years), animals=d["group_id"].nunique(), primary=False))
            out.append(dict(test="info", travel="homeward", quantity=f"smallest slope this test would find, {q}, {r} km",
                            estimate=float(2.8 * np.std(null)), unit="degrees per degree", steps=len(years), animals=d["group_id"].nunique(),
                            primary=False))
    return out


# ---------------------------------------------------------------- steadiness of the course

def steady(cfg):
    S = read(cfg, "steps.parquet")
    return S[np.abs(S["dev"]) < 90].reset_index(drop=True)


def controls(d):
    p = d["progress"].to_numpy(float)
    return [np.log(d["km"].to_numpy(float)), d["home_km"].to_numpy(float) / 1000, p, p ** 2]


def shifts_of(uid, lo, hi, n, seed):
    """n sets of whole-day shifts, one per trip, lo to hi days earlier or later."""
    rng, k = np.random.default_rng(seed), pd.factorize(uid)[0]
    for _ in range(n):
        yield (rng.integers(lo, hi + 1, k.max() + 1) * rng.choice([-1, 1], k.max() + 1))[k] * 24.0


def storms(cfg):
    S, st, out = steady(cfg), Storms(cfg["kp_ap"]), []
    n, rng = int(cfg.get("n_shifts", 200)), np.random.default_rng(int(cfg.get("seed", 0)))
    for name, d in travel_types(S):
        h = d["h"].to_numpy(float)
        x = st.mean(h)
        ok = np.isfinite(x)
        W = Within(np.abs(d["dev"].to_numpy())[ok], [c[ok] for c in controls(d)], d["w"].to_numpy()[ok], d["uid"].to_numpy()[ok],
                   d["group_id"].to_numpy()[ok], cfg)
        est, lo, hi, _ = W.fit([np.log1p(x[ok])])
        null = []
        for _ in range(n):                                        # one shift for everybody: storms are shared by all trips
            v = st.mean(h[ok] + 24 * int(rng.integers(40, 401)) * rng.choice([-1, 1]))
            null.append(W.fit([np.log1p(np.where(np.isfinite(v), v, np.nanmean(v)))], ci=False)[0])
        f = np.log1p(float(cfg.get("storm_ap", 50))) - np.log1p(float(np.nanmedian(x)))
        out.append(row("magnetic_storm", name, f"change of the course error in a storm (ap {cfg.get('storm_ap', 50)})", est[0] * f, lo[0] * f,
                       hi[0] * f, np.array(null) * f, "degrees", "> 0", int(ok.sum()), W.animals))
        out.append(dict(test="info", travel=name, quantity="steps in a storm", estimate=float((x[ok] >= float(cfg.get("storm_ap", 50))).mean()),
                        unit="share", steps=int(ok.sum()), animals=W.animals, primary=False))
    return out


def moon(cfg):
    check_moon()
    S, out = steady(cfg), []
    n, seed = int(cfg.get("n_shifts", 200)), int(cfg.get("seed", 0))
    for name, d in travel_types(S[S["sun"] < float(cfg.get("dark_below", -12))]):
        lat, lon, h = d["lat"].to_numpy(float), d["lon"].to_numpy(float), d["h"].to_numpy(float) + STEP / 2
        base = (d["w"].to_numpy(), d["uid"].to_numpy(), d["group_id"].to_numpy(), cfg)
        A = Within(np.abs(d["dev"].to_numpy()), controls(d), *base)
        B = Within(d["dev"].to_numpy(), [np.sin(np.radians(sunset(lat, h) - d["run"])).fillna(0).to_numpy()], *base)
        run = d["run"].to_numpy(float)

        def light(t):
            return moonlight(lat, lon, t)

        def pull(t):
            e, ph, az = moon_position(lat, lon, t)
            return np.sin(np.radians(az - run)) * (e > 0) * (ph < 90)      # moon up and more than half lit

        sh = list(shifts_of(d["uid"], 4, 25, n, seed))
        for W, fx, test, what, unit, expect in (
                (A, light, "moonlight", "change of the course error, full moon overhead against no moon", "degrees", "< 0"),
                (B, pull, "moon_direction", "bend of the course toward the moon", "degrees", "not 0")):
            est, lo, hi, _ = W.fit([fx(h)])
            out.append(row(test, name, what, est[0], lo[0], hi[0], [W.fit([fx(h + s)], ci=False)[0] for s in sh], unit, expect, len(d), W.animals))
    return out


PULLS = ("clear", "cloud", "dim", "below")


def moon_check(cfg):
    """The bend toward the moon in four parts (see above). Not part of ``summary``: it was asked after seeing its result."""
    check_moon()
    S, wx, out, v = steady(cfg), Weather(cfg["weather_dir"]), [], {}
    if not wx.ok:
        raise SystemExit("STOP: no cloud and wind files (plan 08b, job weather)")
    S = S[S["sun"] < float(cfg.get("dark_below", -12))]
    S = S[np.isfinite(wx.at("cloud", S["lat"].to_numpy(float), S["lon"].to_numpy(float), S["h"].to_numpy(float) + STEP / 2))]
    names = dict(clear="moon up, more than half lit, clear sky", cloud="moon up, more than half lit, overcast",
                 dim="moon up, less than half lit", below="moon below the horizon, toward the opposite point")
    n, seed = int(cfg.get("n_shifts_moon_check", 1000)), int(cfg.get("seed", 0))
    for name, d in travel_types(S):
        lat, lon, h, run = (d[c].to_numpy(float) for c in ("lat", "lon", "h", "run"))
        h = h + STEP / 2
        away = np.sin(np.radians(sunset(lat, h) - run))
        c, r = wx.at("cloud", lat, lon, h), np.radians(run)
        # the moon stands in the south, so a bend that comes with clear weather alone would look like a bend from or to the moon:
        # the course may be drawn to any fixed compass direction, and differently under clear and overcast sky, moon or not
        weather = [c, np.sin(r), np.cos(r), c * np.sin(r), c * np.cos(r)] if cfg.get("moon_check_weather", True) else []
        W = Within(d["dev"].to_numpy(), [np.where(np.isfinite(away), away, 0), *weather], d["w"].to_numpy(), d["uid"].to_numpy(),
                   d["group_id"].to_numpy(), cfg)

        def parts(t):                                             # only the moon is moved in time, the weather stays
            e, ph, az = moon_position(lat, lon, t)
            side, lit = np.sin(np.radians(az - run)), (e > 0) & (ph < 90)
            return [side * lit * (1 - c), side * lit * c, side * ((e > 0) & (ph >= 90)), -side * (e <= 0)]

        def contrasts(b):
            return np.column_stack([b, b[:, 0] - b[:, 1], b[:, 0] - b[:, 3]])
        x = parts(h)
        est, _, _, B = W.fit(x)
        B, est = contrasts(B), contrasts(est[None])[0]
        null = contrasts(np.array([W.fit(parts(h + s), ci=False) for s in shifts_of(d["uid"], 4, 25, n, seed)]))
        lo, hi = np.quantile(B, .025, 0), np.quantile(B, .975, 0)
        what = [*(names[k] for k in PULLS), "clear minus overcast", "clear minus below the horizon"]
        used = ["> 0", "about 0", "about 0", "about 0", "> 0", "> 0"]
        q = {}
        for i, w in enumerate(what):
            many = int((x[i] != 0).sum()) if i < 4 else len(d)
            out.append(dict(row("moon_check", name, w, est[i], lo[i], hi[i], null[:, i], "degrees", used[i], many, W.animals, i == 4),
                            smallest_effect_found=float(2.8 * np.nanstd(null[:, i]))))
            q[w] = "toward" if lo[i] > 0 and out[-1]["p_chance"] < 0.05 else "away" if hi[i] < 0 and out[-1]["p_chance"] < 0.05 else "unclear"
        seen, other = q[what[0]] == "toward", [what[i] for i in (1, 3) if q[what[i]] == "toward"]   # a dim moon can still be seen
        v[name] = dict(parts=q, reading="needs the visible moon" if seen and q[what[4]] == "toward" and not other else
                       "also without a visible moon: tide or another rhythm of the moon" if other else "undecided")
    if out:
        p = os.path.join(cfg["out_dir"], "moon_check.json")
        with open(p + ".tmp", "w") as f:
            json.dump(dict(verdict=v, created=now_utc(), code_versions=code_versions()), f, indent=1)
        os.replace(p + ".tmp", p)
        print(json.dumps(v, indent=1))
    return out


def stars(cfg):
    S, wx, out = steady(cfg), Weather(cfg["weather_dir"]), []
    if not wx.ok:
        raise SystemExit("STOP: no cloud and wind files (job weather)")
    n, seed = int(cfg.get("n_shifts", 200)), int(cfg.get("seed", 0))
    lat, lon, h = S["lat"].to_numpy(float), S["lon"].to_numpy(float), S["h"].to_numpy(float) + STEP / 2
    el = moon_position(lat, lon, h)[0]
    S["clear"], S["wind"] = 1 - wx.at("cloud", lat, lon, h), wx.at("wind", lat, lon, h)
    S["light"] = np.select([S["sun"] > 0, (S["sun"] < float(cfg.get("dark_below", -12))) & (el < 0), S["sun"] < float(cfg.get("dark_below", -12))],
                           ["day", "dark_no_moon", "dark_moon"], "twilight")
    t = S.assign(error=S["dev"].abs(), sky=np.where(S["clear"].isna(), "unknown", np.where(S["clear"] > 0.5, "clear", "cloudy")))
    t.groupby(["homeward", "light", "sky"]).agg(steps=("error", "size"), animals=("group_id", "nunique"), median_course_error=("error", "median"),
                                                median_km=("km", "median")).reset_index().to_csv(
        os.path.join(cfg["out_dir"], "course_error_by_sky.csv"), index=False, float_format="%.3f")
    S = S[S["clear"].notna() & S["wind"].notna()].reset_index(drop=True)
    for name, d in travel_types(S):
        d = d[d["light"].isin(["day", "dark_no_moon"])].reset_index(drop=True)
        dark = (d["light"] == "dark_no_moon").to_numpy(float)
        if dark.sum() < 200 or d.loc[dark == 1, "group_id"].nunique() < 20:
            print(f"WARNING: stars, {name}: only {int(dark.sum())} dark steps without a moon; skipped")
            continue
        C = [*controls(d), d["wind"].to_numpy(float), d["wind"].to_numpy(float) * dark, dark]
        W = Within(np.abs(d["dev"].to_numpy()), C, d["w"].to_numpy(), d["uid"].to_numpy(), d["group_id"].to_numpy(), cfg)

        def sky(c):
            return [c * dark, c * (1 - dark)]
        est, lo, hi, B = W.fit(sky(d["clear"].to_numpy(float)))
        a, b, t = d["lat"].to_numpy(float), d["lon"].to_numpy(float), d["h"].to_numpy(float) + STEP / 2
        null = []
        for s in shifts_of(d["uid"], 5, 40, n, seed):
            v = 1 - wx.at("cloud", a, b, t + s)
            null.append(W.fit(sky(np.where(np.isfinite(v), v, np.nanmean(v))), ci=False))
        null = np.array(null)
        dl = np.quantile(B[:, 0] - B[:, 1], [.025, .975])
        nn = int(dark.sum())
        out.append(row("stars", name, "change of the course error, clear against overcast, dark without a moon", est[0], lo[0], hi[0], null[:, 0],
                       "degrees", "< 0", nn, W.animals))
        out.append(row("stars_control", name, "the same by day", est[1], lo[1], hi[1], null[:, 1], "degrees", "about 0", len(d) - nn, W.animals, False))
        out.append(row("stars_minus_day", name, "dark minus day", est[0] - est[1], dl[0], dl[1], null[:, 0] - null[:, 1], "degrees", "< 0", len(d),
                       W.animals, False))
    return out


# ---------------------------------------------------------------- conditions of the reward steps

def sky_conditions(cfg, out):
    """Per 72 h step, at its start position: storms, moonlight in the dark, share of dark hours that are clear and moonless; _0 as
    they were, _1 ... from other dates."""
    p = cfg["reward_steps"]
    if not os.path.exists(p):
        raise SystemExit(f"STOP: no steps: {p} (plan 05)")
    s = pd.read_parquet(p, columns=["uid", "rep", "time_start", "time", "lat", "lon"])
    s = s[s["rep"] == 0].drop_duplicates(["uid", "time_start"]).reset_index(drop=True)
    st, wx = Storms(cfg["kp_ap"]), Weather(cfg["weather_dir"])
    h0 = hours(s["time_start"])
    dt = float(np.median(hours(s["time"]) - h0))
    k = np.arange(1.5, dt, 3)
    la, lo, t = (np.repeat(s[c].to_numpy(float), len(k)) for c in ("lat", "lon", "rep"))
    t = np.repeat(h0, len(k)) + np.tile(k, len(s))
    dark = sun(la, lo, t) < float(cfg.get("dark_below", -12))
    n = np.maximum(dark.reshape(len(s), -1).sum(1), 1)

    def mean(v):
        return np.where(dark, v, 0).reshape(len(s), -1).sum(1) / n

    for i, d in enumerate([0, *cfg["sky_shifts_days"]]):
        q = t + 24.0 * d
        s[f"storm_{i}"] = np.log1p(st.mean(h0 + 24.0 * d, before=0, after=dt))
        s[f"moonlight_{i}"] = mean(moonlight(la, lo, q))
        s[f"clear_dark_{i}"] = mean((1 - wx.at("cloud", la, lo, q)) * (moon_position(la, lo, q)[0] < 0))
    s.drop(columns=["rep", "lat", "lon", "time"]).to_parquet(out + ".tmp", index=False, compression="zstd")
    os.replace(out + ".tmp", out)
    print(f"{len(s)} steps; missing: " + ", ".join(f"{c} {s[c + '_0'].isna().mean():.0%}" for c in ("storm", "moonlight", "clear_dark")))


# ---------------------------------------------------------------- report

def summary(cfg):
    fs = [os.path.join(cfg["out_dir"], f"{t}.csv") for t in TESTS]
    for f in fs:
        if not os.path.exists(f):
            print(f"WARNING: missing {f}")
    T = [pd.read_csv(f).assign(question=os.path.basename(f)[:-4]) for f in fs if os.path.exists(f)]
    if not T:
        raise SystemExit("STOP: no results yet")
    t = pd.concat(T, ignore_index=True)
    t["primary"] = t["primary"].astype(str) == "True"
    m = t["primary"] & t["p_chance"].notna()
    t["p_corrected"] = np.nan
    for q in t.loc[m, "question"].unique():                       # within each of the six questions
        k = m & (t["question"] == q)
        t.loc[k, "p_corrected"] = bh(t.loc[k, "p_chance"])
    out0 = (t["low"] > 0) | (t["high"] < 0)
    e = t["if_used"].astype(str)
    right = np.select([e == "> 0", e == "< 0", e.isin(["1", "1.0"])], [t["estimate"] > 0, t["estimate"] < 0, t["estimate"] > 0], True)
    t["supported"] = np.where(m, out0 & right & (t["p_corrected"] < 0.05), np.nan)
    t.to_csv(os.path.join(cfg["out_dir"], "navigation_results.csv"), index=False, float_format="%.5f")
    print(t[t["test"] != "info"][["test", "travel", "quantity", "estimate", "low", "high", "chance_mean", "p_chance", "p_corrected",
                                 "supported"]].round(3).to_string(index=False))
    v = {}
    for (a, b), g in t[m].groupby(["test", "travel"]):
        v[f"{a}, {b}"] = dict(supported=[q for q, s in zip(g["quantity"], g["supported"]) if s == 1], tested=len(g))
    c = t[(t["test"] == "magnetic_compass")]
    for _, r in c.iterrows():
        v[f"magnetic_compass, {r['travel']}"]["slope_1_possible"] = bool(r["low"] <= 1 <= r["high"])
    c = t[t["test"] == "stars_minus_day"]
    for _, r in c.iterrows():
        v[f"stars, {r['travel']}"]["stronger_than_by_day"] = bool(r["high"] < 0)
    print(json.dumps(v, indent=1))
    with open(os.path.join(cfg["out_dir"], "navigation_summary.json"), "w") as f:
        json.dump(dict(verdict=v, created=now_utc(), code_versions=code_versions()), f, indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["table", *TESTS, "moon_check", "sky", "summary"])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    if a.step == "summary":
        return summary(cfg)
    out = os.path.join(cfg["out_dir"], {"table": "steps.parquet", "sky": "sky.parquet"}.get(a.step, f"{a.step}.csv"))
    if os.path.exists(out) and not a.force:
        print(f"{out} exists")
        return None
    if a.step in ("table", "sky"):
        return dict(table=make_table, sky=sky_conditions)[a.step](cfg, out)
    rows = dict(compass=compass, map=magnetic_map, drift=drift, storms=storms, moon=moon, moon_check=moon_check, stars=stars)[a.step](cfg)
    if not rows:
        print(f"WARNING: {a.step}: nothing could be tested")
        rows = [dict(test="info", travel="", quantity=f"{a.step}: not enough data to test", estimate=np.nan, primary=False, p_chance=np.nan,
                     low=np.nan, high=np.nan, unit="", if_used="", chance_mean=np.nan, steps=0, animals=0)]
    t = pd.DataFrame(rows)
    t.to_csv(out + ".tmp", index=False, float_format="%.6f")
    os.replace(out + ".tmp", out)
    print(t.drop(columns=["steps", "animals"]).round(3).to_string(index=False))
    return None


if __name__ == "__main__":
    main()
