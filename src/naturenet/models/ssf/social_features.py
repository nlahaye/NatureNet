"""
Partner, home and time-of-day columns for a ring choice table (``ring_candidates``, with or without ``choice_features``).

    python -m naturenet.models.ssf.social_features -y <derived yaml> [--force]

=================== ==================================================================================================
``home_log``         log distance (km) from the cell to the median of the animal's own fixes between ``home.days`` and
                     ``home.lag_days`` before the step; missing with fewer than ``home.min_fixes`` of them
``partner_log``      log distance (km) from the cell to where the partner IS when the step starts, never where it goes
``partner_near``     1 within ``near_km`` of that place
``placebo<i>_log``   the same with the partner's place at the same clock time some whole days earlier or later (``placebo``):
``placebo<i>_near``  what sharing ground with the partner explains without knowing where it is now
``partner_km_now``   distance between the two animals at the step start; ``partner_log_now`` = its log
``together``         1 when that is within ``near_km``. For description, not offered to the models as a reward
``pair``, ``block``  pair name, and pair + period of ``block_days`` (the unit left out: whole animals cannot be)
``solar_*``          sine and cosine of the local solar time in the middle of the step, 24 h and 12 h
``moon_dark``        illuminated share of the moon x moon above the horizon x sun below it, mean over the step
=================== ==================================================================================================

With ``pairs`` only steps with a partner fix within ``tolerance_h`` of the step start are kept.

Config::

    manifest: .../wa_coyotes_issf_manifest.json
    tracks_csv: .../wa_coyotes_movement_4h.csv
    home: {days: 60, lag_days: 7, min_fixes: 60}
    pairs: [[MVCOY56M, MVCOY59F]]        # optional
    near_km: 0.25, tolerance_h: 0.6, block_days: 7
    placebo: {n: 3, min_days: 10, max_days: 28}
    out_dir: ...
"""
from __future__ import annotations

import argparse
import os
import zlib

import numpy as np
import pandas as pd
import yaml

from naturenet.telemetry.provenance import code_versions, now_utc
from naturenet.telemetry.schema import read_manifest, read_manifest_or_warn, write_manifest

from .choice_features import KM_PER_DEG, sun_elevation


def _sec(t):
    return pd.DatetimeIndex(pd.to_datetime(t)).to_numpy("datetime64[s]").astype(np.int64)


def moon(lat, lon, times):
    """(illuminated share, elevation in degrees); mean orbit with the largest terms, good to about 2 degrees."""
    d = _sec(times) / 86400 + 2440587.5 - 2451545.0
    r = np.deg2rad
    L, M, F, D = (r((a + b * d) % 360) for a, b in ((218.316, 13.176396), (134.963, 13.064993), (93.272, 13.229350), (297.850, 12.190749)))
    Ms = r((357.529 + 0.98560028 * d) % 360)
    lam = L + r(6.289 * np.sin(M) - 1.274 * np.sin(M - 2 * D) + 0.658 * np.sin(2 * D) - 0.186 * np.sin(Ms))
    bet = r(5.128 * np.sin(F))
    sun = r((280.459 + 0.98564736 * d) % 360 + 1.915 * np.sin(Ms))
    ill = (1 - np.cos(bet) * np.cos(lam - sun)) / 2
    e = r(23.439)
    dec = np.arcsin(np.sin(bet) * np.cos(e) + np.cos(bet) * np.sin(e) * np.sin(lam))
    ra = np.arctan2(np.sin(lam) * np.cos(e) - np.tan(bet) * np.sin(e), np.cos(lam))
    ha = r((280.46062 + 360.98564737 * d) % 360 + np.asarray(lon, float)) - ra
    la = r(np.asarray(lat, float))
    return ill, np.rad2deg(np.arcsin(np.clip(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha), -1, 1)))


def solar_hour(lon, times):
    """Mean local solar time, hours."""
    return (_sec(times) / 3600 + np.asarray(lon, float) / 15) % 24


def moon_dark(lat, lon, t0, t1, n=5):
    t0, t1 = pd.DatetimeIndex(pd.to_datetime(t0)), pd.DatetimeIndex(pd.to_datetime(t1))
    out = 0.0
    for f in np.linspace(0, 1, n):
        t = t0 + (t1 - t0) * f
        ill, el = moon(lat, lon, t)
        out = out + ill * (el > 0) * (sun_elevation(lat, lon, t) < -6) / n
    return out


def add_clock(tab):
    f = tab.drop_duplicates("stratum_id").set_index("stratum_id")
    t0, t1 = pd.DatetimeIndex(pd.to_datetime(f["time_start"])), pd.DatetimeIndex(pd.to_datetime(f["time"]))
    h = solar_hour(f["lon_start"], t0 + (t1 - t0) / 2) * 2 * np.pi / 24
    new = dict(solar_sin24=np.sin(h), solar_cos24=np.cos(h), solar_sin12=np.sin(2 * h), solar_cos12=np.cos(2 * h),
               moon_dark=moon_dark(f["lat_start"], f["lon_start"], t0, t1))
    for k, v in new.items():
        tab[k] = tab["stratum_id"].map(pd.Series(np.asarray(v, float), f.index)).astype(np.float32)
    return tab


def _xy(lat, lon, k):
    return np.asarray(lon, float) * k * KM_PER_DEG, np.asarray(lat, float) * KM_PER_DEG


def add_home(tab, tr, days=60, lag_days=7, min_fixes=60):
    by = {u: (_sec(g["timestamp"]), g["latitude"].to_numpy(float), g["longitude"].to_numpy(float))
          for u, g in tr.sort_values("timestamp").groupby("uid")}
    f = tab.drop_duplicates("stratum_id")
    c = np.full((len(f), 2), np.nan)
    for i, (u, t) in enumerate(zip(f["uid"].astype(str), _sec(f["time_start"]))):
        if u in by:
            ft, la, lo = by[u]
            a, b = np.searchsorted(ft, [t - days * 86400, t - lag_days * 86400])
            if b - a >= min_fixes:
                c[i] = np.median(la[a:b]), np.median(lo[a:b])
    c = pd.DataFrame(c, index=f["stratum_id"]).loc[tab["stratum_id"]].to_numpy()
    k = np.cos(np.deg2rad(tab["lat_start"].mean()))
    (x, y), (hx, hy) = _xy(tab["latitude"], tab["longitude"], k), _xy(c[:, 0], c[:, 1], k)
    tab["home_log"] = np.log(np.hypot(x - hx, y - hy) + 0.25).astype(np.float32)
    return tab


class Fixes:
    """Nearest fix of one animal within a tolerance."""

    def __init__(self, g, tol_h):
        g = g.sort_values("timestamp")
        self.t, self.p, self.tol = _sec(g["timestamp"]), g[["latitude", "longitude"]].to_numpy(float), tol_h * 3600

    def at(self, t):
        i = np.clip(np.searchsorted(self.t, t), 1, len(self.t) - 1) if len(self.t) > 1 else np.zeros(len(t), int)
        i = np.where((i > 0) & (np.abs(self.t[i - 1] - t) <= np.abs(self.t[i] - t)), i - 1, i)
        return np.where((np.abs(self.t[i] - t) <= self.tol)[:, None], self.p[i], np.nan)


def add_partner(tab, tr, pairs, near_km=0.25, tolerance_h=0.6, block_days=7, placebo=None, seed=0):
    pl = dict(dict(n=3, min_days=10, max_days=28), **(placebo or {}))
    fx = {u: Fixes(g, tolerance_h) for u, g in tr.groupby("uid")}
    out = []
    for a, b in pairs:
        for me, other in ((a, b), (b, a)):
            q = tab[tab["uid"].astype(str) == me]
            if q.empty or other not in fx:
                print(f"WARNING: pair {a} / {b}: no steps or fixes of {me if q.empty else other}")
                continue
            f = q.drop_duplicates("stratum_id")
            t = _sec(f["time_start"])
            days = (t // 86400) // int(block_days)
            info = pd.DataFrame(dict(stratum_id=f["stratum_id"].to_numpy(), pair=f"{a}_{b}", block=[f"{a}_{b}_{d}" for d in days]))
            pos = {"partner": fx[other].at(t)}
            shifts = [s * d for d in range(int(pl["min_days"]), int(pl["max_days"]) + 1) for s in (-1, 1)]
            for i in range(int(pl["n"])):                  # one shift per block; the next one where the partner has no fix
                p = np.full((len(t), 2), np.nan)
                for d in np.unique(days):
                    w = np.flatnonzero(days == d)
                    rng = np.random.default_rng([seed, i, int(d), zlib.crc32(f"{a}{b}".encode())])   # the same for both animals
                    for s in rng.permutation(shifts):
                        gap = w[np.isnan(p[w, 0])]
                        if len(gap) == 0:
                            break
                        p[gap] = fx[other].at(t[gap] + int(s) * 86400)
                pos[f"placebo{i + 1}"] = p
            k = np.cos(np.deg2rad(f["lat_start"].mean()))
            (x0, y0), (px, py) = _xy(f["lat_start"], f["lon_start"], k), _xy(*pos["partner"].T, k)
            now = np.hypot(x0 - px, y0 - py)
            info["partner_km_now"], info["partner_log_now"], info["together"] = now, np.log(now + 0.1), (now <= near_km).astype(float)
            keep = np.all([np.isfinite(p[:, 0]) for p in pos.values()], axis=0)
            print(f"{me} with {other}: {int(keep.sum())} of {len(keep)} steps have a partner fix (and placebos)")
            j = pd.Series(np.arange(len(f)), f["stratum_id"]).loc[q["stratum_id"]].to_numpy()
            x, y = _xy(q["latitude"], q["longitude"], k)
            new = {}
            for n, p in pos.items():
                hx, hy = _xy(p[j, 0], p[j, 1], k)
                d = np.hypot(x - hx, y - hy)
                new[f"{n}_log"], new[f"{n}_near"] = np.log(d + 0.1).astype(np.float32), (d <= near_km).astype(np.float32)
            q = q.assign(**new).merge(info, on="stratum_id", how="left")
            out.append(q[keep[j]])
    return pd.concat(out, ignore_index=True) if out else tab.iloc[:0]


def run(cfg, force=False):
    man = read_manifest_or_warn(cfg["manifest"], "social features")
    if man is None:
        return None
    did, od = man["dataset_id"], cfg["out_dir"]
    out, mp = os.path.join(od, f"{did}_choices.parquet"), os.path.join(od, f"{did}_manifest.json")
    if os.path.exists(out) and os.path.exists(mp) and not force:
        print(f"exists: {out}")
        return read_manifest(mp)
    src = man["choices"]
    tab = pd.read_parquet(src) if str(src).endswith(".parquet") else pd.read_csv(src, parse_dates=["time", "time_start"], dtype={"uid": str})
    tr = pd.read_csv(cfg["tracks_csv"], parse_dates=["timestamp"], dtype={"uid": str})
    tab = add_home(add_clock(tab), tr, **(cfg.get("home") or {}))
    if cfg.get("pairs"):
        tab = add_partner(tab, tr, cfg["pairs"], float(cfg.get("near_km", 0.25)), float(cfg.get("tolerance_h", 0.6)),
                          int(cfg.get("block_days", 7)), cfg.get("placebo"), int(cfg.get("seed", 0)))
    if tab.empty:
        print("WARNING: no steps left; nothing written")
        return None
    os.makedirs(od, exist_ok=True)
    tab.to_parquet(out + ".tmp", index=False, compression="zstd")
    os.replace(out + ".tmp", out)
    print(f"{did}: {tab['stratum_id'].nunique()} steps of {tab['uid'].nunique()} animals")
    m = {k: v for k, v in man.items() if k not in ("choices", "created", "code_versions")}
    write_manifest(mp, dict(m, choices=out, source_manifest=cfg["manifest"], social_features={k: cfg.get(k) for k in ("pairs", "home", "placebo")},
                            created=now_utc(), code_versions=code_versions()))
    return read_manifest(mp)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        if run(yaml.safe_load(f), a.force) is None:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
