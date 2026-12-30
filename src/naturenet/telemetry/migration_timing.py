"""
When do caribou (and wolves) shift range, and does the timing follow snow and green-up, or the calendar? (plan 19)

    python -m naturenet.telemetry.migration_timing -y <config> known              # simulated animals with known answers (gate)
    python -m naturenet.telemetry.migration_timing -y <config> segment --species canada_caribou
    python -m naturenet.telemetry.migration_timing -y <config> snow --year 2008    # Daymet snow at the ranges, one year
    python -m naturenet.telemetry.migration_timing -y <config> greenup --year 2008 # NDVI green-up at the ranges, one year
    python -m naturenet.telemetry.migration_timing -y <config> models              # timing models, tracking, partial migration

segment   Per animal and calendar year, the daily distance (km) from the winter range (median position, ``winter`` days) is
          fitted with a resident model (a constant) and a migrant model (out and back, two logistic steps). Migrant = the AIC
          difference is at least ``min_daic``, the plateau at least ``min_km`` and the summer range lies apart from the winter one
          (distance of the centres over ``separation`` times the larger spread). Dates: departure = middle - ln 9 x scale (10 %
          of the way), arrival = middle + ln 9 x scale (90 %), in spring and in autumn; a date outside the days seen is left
          empty. Intervals: refits on residuals resampled in blocks of ``block_days``. With ``elevation``, the same out-and-back
          fit on the elevation of the daily positions is a second view (its dates are kept apart, not merged).
snow      Daymet SWE at the winter centre, three route points (a quarter, half and three quarters of the way) and the summer
          centre: snow-off = first day from February on with SWE under ``threshold_mm`` for ``run_days`` days in a row; first
          lasting snow = first day from August on with SWE at or over the threshold for ``run_days`` days; winter SWE = mean of
          January to March. Days without a file break a run.
greenup   NDVI of the environment scenes at the same points; green-up = middle of a logistic rise fitted over days 60-250.
          Gaps in the scenes (June and July are thin) are counted and written.
models    Each date (migrants only) is predicted from: calendar (group means), snow, green-up, and both. Every model is fitted
          leaving each animal out in turn and scored on it: Gaussian log-likelihood and mean absolute error in days, on the same
          rows for all models. A model is kept over the calendar when the interval over animals of the log-likelihood gain is
          above 0 and it is at least ``min_gain_days`` closer. Tracking: within an animal across years, days of change in the
          date per day of change in snow-off (1 = follows snow day for day, 0 = the same date every year), and the same between
          animals. Partial migration: the share of migrants per year, the animals that switch, and migrant status against winter
          SWE. Wolves: their range-shift dates set beside those of caribou, year by year (descriptive only).

These are views of the same tracks: the displacement view and the elevation view, and later the movement modes of map_swirl
with snow in the switching (plan 19 configs), can disagree on dates without either being wrong.

Config::

    species: {canada_caribou: {tracks: .../canada_caribou_movement_8h.csv}, canada_wolves: {tracks: ...}}
    out_dir: .../migration
    winter: [32, 90]                     # days of year of the winter range; summer: [182, 243]
    segment: {min_km: 15, min_daic: 10, min_days: 200, min_range_days: 20, separation: 2.0, n_boot: 200, block_days: 10}
    snow: {files: ".../DAYMET*swe*.tif", threshold_mm: 10, run_days: 7}
    greenup: {scene_index: ..., env_meta: ..., channel: ndvi, min_scenes: 5}
    elevation: {scene_index: ..., env_meta: ..., channel: elevation}        # optional second view
    models:
      events:
        spring_departure: {snow: [snow_off_winter], greenup: [greenup_route]}
        spring_arrival: {snow: [snow_off_route, snow_off_summer], greenup: [greenup_summer]}
        autumn_departure: {snow: [first_snow_summer], greenup: []}
      min_gain_days: 1.0
      n_boot: 1000
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import yaml

KM = 111.195
LN9 = np.log(9.0)
POINTS = ("winter", "route_1", "route_2", "route_3", "summer")


def _write(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_parquet(path + ".tmp", index=False, compression="zstd")
    os.replace(path + ".tmp", path)


def _json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(path + ".tmp", path)


def km_between(la0, lo0, la1, lo1):
    return np.hypot((np.asarray(la1) - la0) * KM, (np.asarray(lo1) - lo0) * KM * np.cos(np.deg2rad(la0)))


# --- out and back ------------------------------------------------------------------------------------------------------

def out_and_back(t, p):
    c, D, t1, s1, t2, s2 = p
    with np.errstate(over="ignore"):
        return c + D * (1 / (1 + np.exp((t1 - t) / s1)) - 1 / (1 + np.exp((t2 - t) / s2)))


def fit_out_and_back(t, y, start=None, signed=False):
    """(parameters, residual sum of squares) of the best out-and-back fit, or (None, inf)."""
    from scipy.optimize import least_squares
    lo = [-np.inf, -5000 if signed else 0, 40, 1, 100, 1]
    hi = [np.inf, 5000, 260, 30, 420, 30]
    amp = np.nanpercentile(y, 90) - np.nanpercentile(y, 10)
    starts = [start] if start is not None else [[np.nanmedian(y[:20]), s * amp, a, 5, a + b, 5]
                                               for a in (100, 125, 150, 175) for b in (80, 130, 180) for s in ((1, -1) if signed else (1,))]
    best = (None, np.inf)
    for x0 in starts:
        x0 = np.clip(np.asarray(x0, float), np.array(lo) + 1e-6, np.array(hi) - 1e-6)
        try:
            r = least_squares(lambda p: out_and_back(t, p) - y, x0, bounds=(lo, hi), max_nfev=400)
        except ValueError:
            continue
        p = r.x
        if p[4] - p[2] < 20:                                            # back before it is out: not this model
            continue
        rss = float((r.fun ** 2).sum())
        if rss < best[1]:
            best = (p, rss)
    return best


def dates_of(p, first, last):
    """Spring departure and arrival, autumn departure and arrival (day of year); empty when outside the days seen."""
    c, D, t1, s1, t2, s2 = p
    d = np.array([t1 - LN9 * s1, t1 + LN9 * s1, t2 - LN9 * s2, t2 + LN9 * s2])
    return np.where((d >= first) & (d <= last), d, np.nan)


def block_boot(t, y, p, n, block, seed):
    """Dates refitted on residuals resampled in blocks: (n, 4)."""
    rng = np.random.default_rng(seed)
    f = out_and_back(t, p)
    r = y - f
    m = len(r)
    out = []
    for _ in range(n):
        idx = np.concatenate([np.arange(s, s + block) % m for s in rng.integers(0, m, int(np.ceil(m / block)))])[:m]
        q, _ = fit_out_and_back(t, f + r[idx], start=p, signed=p[1] < 0)
        if q is not None:
            out.append(dates_of(q, t.min(), t.max()))
    return np.array(out) if out else np.full((0, 4), np.nan)


def daily(tracks):
    """Daily mean position per animal and day: uid, group_id, year, doy, lat, lon."""
    d = tracks.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
    d["year"], d["doy"] = d["timestamp"].dt.year, d["timestamp"].dt.day_of_year
    if "group_id" not in d:
        d["group_id"] = ""
    return (d.groupby(["uid", "year", "doy"]).agg(group_id=("group_id", "first"), lat=("latitude", "mean"), lon=("longitude", "mean"))
            .reset_index())


def segment_one(g, cfg, seed=0, value="disp_km", signed=False):
    """One animal-year: dict of the class, dates and their intervals, the ranges and the route points."""
    o, (w0, w1), (u0, u1) = cfg.get("segment") or {}, cfg.get("winter", [32, 90]), cfg.get("summer", [182, 243])
    g = g.sort_values("doy")
    t = g["doy"].to_numpy(float)
    win, summ = g[(t >= w0) & (t <= w1)], g[(t >= u0) & (t <= u1)]
    rec = dict(n_days=len(g), first_doy=float(t.min()), last_doy=float(t.max()))
    if len(g) < int(o.get("min_days", 200)) or len(win) < int(o.get("min_range_days", 20)) or len(summ) < int(o.get("min_range_days", 20)):
        return dict(rec, status="too few days")
    wla, wlo = float(win["lat"].median()), float(win["lon"].median())
    sla, slo = float(summ["lat"].median()), float(summ["lon"].median())
    y = km_between(wla, wlo, g["lat"].to_numpy(), g["lon"].to_numpy()) if value == "disp_km" else g[value].to_numpy(float)
    ok = np.isfinite(y)
    t, y = t[ok], y[ok]
    n = len(y)
    rss0 = float(((y - y.mean()) ** 2).sum())
    p, rss1 = fit_out_and_back(t, y, signed=signed)
    aic = lambda rss, k: n * np.log(max(rss, 1e-9) / n) + 2 * (k + 1)
    daic = aic(rss0, 1) - aic(rss1, 6) if p is not None else -np.inf
    spread = max(float(np.median(km_between(wla, wlo, win["lat"], win["lon"]))), float(np.median(km_between(sla, slo, summ["lat"], summ["lon"]))), 0.1)
    apart = float(km_between(wla, wlo, sla, slo))
    rec.update(winter_lat=wla, winter_lon=wlo, summer_lat=sla, summer_lon=slo, ranges_km=apart, spread_km=spread, daic=float(daic))
    if p is None:
        return dict(rec, status="resident")
    mig = daic >= float(o.get("min_daic", 10)) and abs(p[1]) >= float(o.get("min_km", 15) if value == "disp_km" else o.get("min_m", 0)) \
        and (value != "disp_km" or apart > float(o.get("separation", 2.0)) * spread)
    rec.update(plateau=float(p[1]), status="migrant" if mig else ("resident" if daic < float(o.get("min_daic", 10)) else "unclear"))
    d = dates_of(p, t.min(), t.max())
    names = ["spring_departure", "spring_arrival", "autumn_departure", "autumn_arrival"]
    rec.update({k: float(v) for k, v in zip(names, d)})
    if mig and int(o.get("n_boot", 200)):
        b = block_boot(t, y, p, int(o.get("n_boot", 200)), int(o.get("block_days", 10)), seed)
        for j, k in enumerate(names):
            v = b[:, j][np.isfinite(b[:, j])] if len(b) else []
            rec[f"{k}_low"], rec[f"{k}_high"] = (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) if len(v) >= 10 else (np.nan, np.nan)
    if mig and value == "disp_km" and np.isfinite(d[0]) and np.isfinite(d[1]):
        way = g[ok][(t >= d[0]) & (t <= d[1])]
        f = y[(t >= d[0]) & (t <= d[1])] / max(p[1], 1e-9)
        for i, q in enumerate((0.25, 0.5, 0.75)):
            if len(way):
                j = int(np.argmin(np.abs(f - q)))
                rec[f"route_{i + 1}_lat"], rec[f"route_{i + 1}_lon"] = float(way["lat"].iloc[j]), float(way["lon"].iloc[j])
    return rec


def segment(cfg, species, force=False):
    sp = cfg["species"][species]
    out = os.path.join(cfg["out_dir"], species, "segments.parquet")
    if os.path.exists(out) and not force:
        print(f"{species}: segments done; kept")
        return pd.read_parquet(out)
    if not os.path.exists(sp["tracks"]):
        print(f"WARNING: {species}: no tracks {sp['tracks']}; skipped")
        return None
    dd = daily(pd.read_csv(sp["tracks"], usecols=lambda c: c in ("uid", "timestamp", "latitude", "longitude", "group_id")))
    ev = cfg.get("elevation")
    if ev:
        if os.path.exists(ev.get("scene_index", "")):
            from naturenet.environment.scene_stack import SceneStack
            st = SceneStack(ev["scene_index"], ev["env_meta"], mode="historical_replay")
            dd["elevation"] = st.sample(dd["lat"].to_numpy(), dd["lon"].to_numpy(), pd.to_datetime(dd["year"].astype(str) + "-07-01"),
                                        channels=[ev.get("channel", "elevation")])[ev.get("channel", "elevation")]
        else:
            print(f"WARNING: no scenes {ev.get('scene_index')}; elevation view left out")
            ev = None
    rows = []
    for k, ((uid, year), g) in enumerate(dd.groupby(["uid", "year"])):
        r = dict(species=species, uid=str(uid), group_id=str(g["group_id"].iloc[0]), year=int(year), **segment_one(g, cfg, seed=k))
        if ev and "winter_lat" in r:
            e = segment_one(g, dict(cfg, segment=dict(cfg.get("segment") or {}, n_boot=0)), value="elevation", signed=True)
            r.update({f"elev_{a}": e.get(a, np.nan) for a in ("status", "plateau", "spring_departure", "spring_arrival", "autumn_departure", "autumn_arrival")})
        rows.append(r)
    s = pd.DataFrame(rows)
    _write(s, out)
    _write(dd, os.path.join(cfg["out_dir"], species, "daily.parquet"))
    c = s["status"].value_counts().to_dict()
    print(f"{species}: {len(s)} animal-years: {c}")
    return s


def points(cfg, year):
    """Points of one year: species, uid, year, point, lat, lon."""
    rows = []
    for species in cfg["species"]:
        p = os.path.join(cfg["out_dir"], species, "segments.parquet")
        if not os.path.exists(p):
            print(f"WARNING: no {p}; run segment first")
            continue
        s = pd.read_parquet(p)
        s = s[(s["year"] == year) & s.get("winter_lat", pd.Series(np.nan, index=s.index)).notna()]
        for k in POINTS:
            if f"{k}_lat" in s:
                x = s[s[f"{k}_lat"].notna()]
                rows.append(pd.DataFrame(dict(species=species, uid=x["uid"], year=year, point=k, lat=x[f"{k}_lat"], lon=x[f"{k}_lon"])))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["species", "uid", "year", "point", "lat", "lon"])


# --- snow and green-up -------------------------------------------------------------------------------------------------

def first_run(x, start, cond, run):
    """First index >= start where cond holds on ``run`` days in a row (NaN breaks a run), or NaN."""
    ok = cond(x) & np.isfinite(x)
    c = 0
    for i in range(start, len(x)):
        c = c + 1 if ok[i] else 0
        if c >= run:
            return float(i - run + 1)
    return np.nan


def snow_dates(swe, thr, run):
    """(snow_off, first_snow, winter_swe) of one series indexed by day of year - 1."""
    w = swe[:90]
    winter = float(np.nanmean(w)) if np.isfinite(w).any() else np.nan
    had = bool(np.nanmax(w) >= thr) if np.isfinite(w).any() else False
    off = first_run(swe, 31, lambda v: v < thr, run) + 1 if had else np.nan
    first = first_run(swe, 212, lambda v: v >= thr, run) + 1
    return off, first, winter


def snow(cfg, year, force=False):
    import rasterio
    from pyproj import Transformer
    from naturenet.models.ssf.layer_features import snow_files
    out = os.path.join(cfg["out_dir"], "covariates", f"snow_{year}.parquet")
    if os.path.exists(out) and not force:
        print(f"snow {year}: done; kept")
        return
    o, pt = cfg["snow"], points(cfg, year)
    if not len(pt):
        print(f"WARNING: snow {year}: no points")
        return
    days, paths = snow_files(o["files"])
    keep = (days >= np.datetime64(f"{year}-01-01")) & (days <= np.datetime64(f"{year}-12-31"))
    days, paths = days[keep], [p for p, k in zip(paths, keep) if k]
    if not len(days):
        print(f"WARNING: snow {year}: no Daymet files; skipped")
        return
    n = 366 if year % 4 == 0 else 365
    swe = np.full((len(pt), n), np.nan, np.float32)
    tr = {}
    for d, p in zip(days, paths):
        j = int((d - np.datetime64(f"{year}-01-01")).astype(int))
        try:
            with rasterio.open(p) as ds:
                z = ds.read(1).astype(np.float32)
                z[(z < 0) | (z == (ds.nodata if ds.nodata is not None else -9999))] = np.nan
                key = str(ds.crs)
                if key not in tr:
                    geo = ds.crs is None or ds.crs.is_geographic
                    tr[key] = (pt["lon"].to_numpy(), pt["lat"].to_numpy()) if geo else \
                        Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True).transform(pt["lon"].to_numpy(), pt["lat"].to_numpy())
                x, y = ~ds.transform * tr[key]
        except rasterio.errors.RasterioError as ex:
            print(f"WARNING: {p}: {ex}")
            continue
        x, y = np.floor(x).astype(int), np.floor(y).astype(int)
        f = (x >= 0) & (x < z.shape[1]) & (y >= 0) & (y < z.shape[0])
        swe[f, j] = z[y[f], x[f]]
    thr, run = float(o.get("threshold_mm", 10)), int(o.get("run_days", 7))
    r = np.array([snow_dates(s, thr, run) for s in swe])
    pt = pt.assign(snow_off=r[:, 0], first_snow=r[:, 1], winter_swe=r[:, 2], missing_days=np.isnan(swe).mean(1))
    if (pt["missing_days"] > 0.1).any():
        print(f"WARNING: snow {year}: {int((pt['missing_days'] > 0.1).sum())} points miss more than 10 % of days")
    _write(pt, out)
    print(f"snow {year}: {len(pt)} points, snow-off found for {int(pt['snow_off'].notna().sum())}")


def logistic_rise(t, v):
    """Middle (day) of a logistic rise fitted to (t, v), or NaN."""
    from scipy.optimize import curve_fit
    f = lambda x, a, b, m, s: a + b / (1 + np.exp(-(x - m) / s))
    try:
        p, _ = curve_fit(f, t, v, p0=[np.nanmin(v), np.nanmax(v) - np.nanmin(v), 140, 10],
                         bounds=([-1, 0, 60, 2], [1, 2, 250, 40]), maxfev=4000)
        return float(p[2])
    except (RuntimeError, ValueError):
        return np.nan


def greenup(cfg, year, force=False):
    from naturenet.environment.scene_stack import SceneStack
    out = os.path.join(cfg["out_dir"], "covariates", f"greenup_{year}.parquet")
    if os.path.exists(out) and not force:
        print(f"green-up {year}: done; kept")
        return
    o, pt = cfg["greenup"], points(cfg, year)
    if not len(pt) or not os.path.exists(o["scene_index"]):
        print(f"WARNING: green-up {year}: no points or no scenes {o['scene_index']}; skipped")
        return
    st = SceneStack(o["scene_index"], o["env_meta"], mode="historical_replay")
    when = st.index["date"][st.index["date"].dt.year == year]
    when = when[(when.dt.day_of_year >= 60) & (when.dt.day_of_year <= 250)]
    ch = o.get("channel", "ndvi")
    V = np.full((len(pt), len(when)), np.nan, np.float32)
    for j, d in enumerate(when):
        V[:, j] = st.sample(pt["lat"].to_numpy(), pt["lon"].to_numpy(), np.full(len(pt), d.to_datetime64()), channels=[ch])[ch]
    t = when.dt.day_of_year.to_numpy(float)
    jj = (t >= 152) & (t <= 212)
    g = [logistic_rise(t[np.isfinite(v)], v[np.isfinite(v)]) if np.isfinite(v).sum() >= int(o.get("min_scenes", 5)) else np.nan for v in V]
    pt = pt.assign(greenup=g, n_scenes=np.isfinite(V).sum(1), n_june_july=np.isfinite(V[:, jj]).sum(1))
    _write(pt, out)
    print(f"green-up {year}: {len(pt)} points, {len(when)} scenes ({int(jj.sum())} in June-July), found for {int(np.isfinite(g).sum())}")


# --- timing models -----------------------------------------------------------------------------------------------------

def table(cfg):
    """Animal-years with dates and covariates per point (snow_off_winter, greenup_route, ...; route = mean of its points)."""
    seg = [pd.read_parquet(p) for p in (os.path.join(cfg["out_dir"], s, "segments.parquet") for s in cfg["species"]) if os.path.exists(p)]
    if not seg:
        return None
    s = pd.concat(seg, ignore_index=True)
    for kind, cols in (("snow", ["snow_off", "first_snow", "winter_swe"]), ("greenup", ["greenup"])):
        fs = sorted(glob.glob(os.path.join(cfg["out_dir"], "covariates", f"{kind}_*.parquet")))
        if not fs:
            print(f"WARNING: no {kind} covariates; models with them left out")
            continue
        c = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        c["point"] = c["point"].str.replace(r"route_\d", "route", regex=True)
        w = c.groupby(["species", "uid", "year", "point"])[cols].mean().unstack("point")
        w.columns = [f"{a}_{b}" for a, b in w.columns]
        s = s.merge(w.reset_index(), on=["species", "uid", "year"], how="left")
    return s


def loao(y, X, uid):
    """Held-out predictions leaving each animal out, and the training residual sd of each."""
    pred, sd = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for u in np.unique(uid):
        te = uid == u
        A, b = X[~te], y[~te]
        G = A.T @ A
        w = np.linalg.solve(G + 1e-6 * np.trace(G) / len(G) * np.eye(len(G)), A.T @ b)
        pred[te], sd[te] = X[te] @ w, max(float(np.sqrt(np.mean((b - A @ w) ** 2))), 0.5)
    return pred, sd


def design(d, cols, groups):
    g = np.stack([(d["group_id"] == x).to_numpy(float) for x in groups], 1)
    if not cols:
        return g
    x = d[cols].to_numpy(float)
    return np.c_[g, (x - x.mean(0)) / np.where(x.std(0) > 0, x.std(0), 1)]


def animal_boot(uid, v, n, seed):
    u, a = np.unique(uid, return_inverse=True)
    w = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), size=n).astype(float)
    s = np.stack([np.bincount(a, x, len(u)) for x in v], 1)
    return w @ s


def slope_ci(x, y, uid, n, seed):
    """Within- and between-animal slopes of y on x with intervals over animals."""
    d = pd.DataFrame(dict(x=x, y=y, u=uid))
    m = d.groupby("u")[["x", "y"]].transform("mean")
    many = d.groupby("u")["x"].transform("size") >= 2
    xd, yd = (d["x"] - m["x"])[many].to_numpy(), (d["y"] - m["y"])[many].to_numpy()
    out = {}
    if many.sum() >= 6 and (xd ** 2).sum() > 0:
        b = animal_boot(d["u"][many].to_numpy(), [xd * yd, xd * xd], n, seed)
        out["within"] = dict(slope=float((xd * yd).sum() / (xd * xd).sum()), ci95=list(np.nanquantile(b[:, 0] / np.maximum(b[:, 1], 1e-12), [.025, .975])),
                             n_animals=int(d["u"][many].nunique()))
    a = d.groupby("u")[["x", "y"]].mean()
    if len(a) >= 6:
        xa, ya = a["x"] - a["x"].mean(), a["y"] - a["y"].mean()
        rng = np.random.default_rng(seed)
        bs = []
        for _ in range(n):
            i = rng.integers(0, len(a), len(a))
            xx, yy = a["x"].to_numpy()[i], a["y"].to_numpy()[i]
            xx, yy = xx - xx.mean(), yy - yy.mean()
            bs.append((xx * yy).sum() / max((xx * xx).sum(), 1e-12))
        out["between"] = dict(slope=float((xa * ya).sum() / max((xa * xa).sum(), 1e-12)), ci95=list(np.nanquantile(bs, [.025, .975])), n_animals=len(a))
    return out


def timing_models(s, cfg, species):
    o = cfg.get("models") or {}
    nb, seed, need = int(o.get("n_boot", 1000)), int(o.get("seed", 0)), float(o.get("min_gain_days", 1.0))
    rows, track = [], []
    m = s[(s["species"] == species) & (s["status"] == "migrant")]
    for ev, sets in (o.get("events") or {}).items():
        sets = {k: [c for c in v if c in m] for k, v in sets.items()}
        sets = {k: v for k, v in sets.items() if v}
        cols = list(dict.fromkeys(sum(sets.values(), [])))
        if len(sets) > 1:
            sets["both"] = cols
        if ev not in m or not cols:
            continue
        d = m.dropna(subset=[ev] + cols)
        if d["uid"].nunique() < 6:
            print(f"WARNING: {species} {ev}: {d['uid'].nunique()} animals with all values; left out")
            continue
        n_per = d.groupby("group_id")["uid"].transform("nunique")
        d = d.assign(group_id=np.where(n_per >= 2, d["group_id"], "other"))
        groups, uid, y = sorted(d["group_id"].unique()), d["uid"].to_numpy(), d[ev].to_numpy(float)
        base_p, base_s = loao(y, design(d, [], groups), uid)
        lb = -0.5 * np.log(2 * np.pi * base_s ** 2) - 0.5 * ((y - base_p) / base_s) ** 2
        rows.append(dict(species=species, event=ev, model="calendar", n_years=len(d), n_animals=int(d["uid"].nunique()), mae_days=float(np.mean(np.abs(y - base_p))),
                         loglik=float(lb.mean())))
        for name, cs in sets.items():
            p, sd = loao(y, design(d, cs, groups), uid)
            ll = -0.5 * np.log(2 * np.pi * sd ** 2) - 0.5 * ((y - p) / sd) ** 2
            dl, da = ll - lb, np.abs(y - base_p) - np.abs(y - p)
            b = animal_boot(uid, [dl, da, np.ones(len(y))], nb, seed)
            ci = list(np.quantile(b[:, 0] / b[:, 2], [.025, .975]))
            rows.append(dict(species=species, event=ev, model=name, covariates=", ".join(cs), n_years=len(d), n_animals=int(d["uid"].nunique()),
                             mae_days=float(np.mean(np.abs(y - p))), loglik=float(ll.mean()), gain_loglik=float(dl.mean()), ci_low=ci[0], ci_high=ci[1],
                             days_closer=float(da.mean()), days_closer_low=float(np.quantile(b[:, 1] / b[:, 2], .025)),
                             days_closer_high=float(np.quantile(b[:, 1] / b[:, 2], .975)), kept=bool(ci[0] > 0 and da.mean() >= need)))
        for c in cols:
            sl = slope_ci(d[c].to_numpy(float), y, uid, nb, seed)
            track += [dict(species=species, event=ev, covariate=c, level=k, slope=v["slope"], low=v["ci95"][0], high=v["ci95"][1], n_animals=v["n_animals"])
                      for k, v in sl.items()]
    return rows, track


def partial_migration(s, nb, seed):
    rows, out = [], {}
    for sp, g in s[s["status"].isin(["migrant", "resident"])].groupby("species"):
        for y, h in g.groupby("year"):
            rows.append(dict(species=sp, year=int(y), n=len(h), migrant_share=float((h["status"] == "migrant").mean())))
        sw = g.groupby("uid")["status"].nunique()
        e = dict(n_animals=int(g["uid"].nunique()), switchers=int((sw > 1).sum()), migrant_share=float((g["status"] == "migrant").mean()))
        if "winter_swe_winter" in g and g["winter_swe_winter"].notna().sum() >= 10:
            h = g.dropna(subset=["winter_swe_winter"])
            x = (h["winter_swe_winter"] - h["winter_swe_winter"].mean()) / (h["winter_swe_winter"].std() or 1)
            yy = (h["status"] == "migrant").to_numpy(float)
            e["migrant_vs_winter_swe"] = logistic_slope(x.to_numpy(), yy, h["uid"].to_numpy(), nb, seed)
            sws = h[h["uid"].isin(sw.index[sw > 1])]
            if len(sws):                                                # in the years an animal migrated, was there more snow?
                a = sws.groupby(["uid", "status"])["winter_swe_winter"].mean().unstack()
                a = a.dropna()
                if len(a):
                    e["switchers_swe_migrant_minus_resident"] = float((a["migrant"] - a["resident"]).mean())
                    e["switchers_with_both"] = len(a)
        out[sp] = e
    return rows, out


def logistic_slope(x, y, uid, nb, seed):
    from scipy.optimize import minimize
    f = lambda xx, yy: minimize(lambda b: np.sum(np.logaddexp(0, b[0] + b[1] * xx) - yy * (b[0] + b[1] * xx)) + 1e-3 * b[1] ** 2, [0.0, 0.0]).x[1]
    rng, u = np.random.default_rng(seed), np.unique(uid)
    idx = {k: np.flatnonzero(uid == k) for k in u}
    bs = [f(x[i], y[i]) for i in (np.concatenate([idx[k] for k in rng.choice(u, len(u))]) for _ in range(min(nb, 300)))]
    return dict(slope_per_sd=float(f(x, y)), ci95=[float(v) for v in np.quantile(bs, [.025, .975])], n_years=len(x), n_animals=len(u))


def wolves_beside_caribou(s, wolves, caribou):
    rows = []
    for y in sorted(set(s["year"])):
        w = s[(s["species"] == wolves) & (s["year"] == y)]
        c = s[(s["species"] == caribou) & (s["year"] == y) & (s["status"] == "migrant")]
        wm = w[w["status"] == "migrant"]
        rows.append(dict(year=int(y), wolves=len(w), wolves_shifting=len(wm), wolf_spring_departure=float(wm["spring_departure"].median()) if len(wm) else np.nan,
                         wolf_autumn_departure=float(wm["autumn_departure"].median()) if len(wm) else np.nan, caribou_migrants=len(c),
                         caribou_spring_departure=float(c["spring_departure"].median()) if len(c) else np.nan,
                         caribou_autumn_departure=float(c["autumn_departure"].median()) if len(c) else np.nan))
    return rows


def models(cfg):
    s = table(cfg)
    if s is None:
        print("STOP: no segments; run segment first")
        return None
    o, od = cfg.get("models") or {}, cfg["out_dir"]
    rows, track = [], []
    for sp in cfg["species"]:
        r, t = timing_models(s, cfg, sp)
        rows += r
        track += t
    pm_rows, pm = partial_migration(s, int(o.get("n_boot", 1000)), int(o.get("seed", 0)))
    sp = list(cfg["species"])
    wc = wolves_beside_caribou(s, o.get("wolves", "canada_wolves"), o.get("caribou", "canada_caribou")) if {o.get("wolves", "canada_wolves"), o.get("caribou", "canada_caribou")} <= set(sp) else []
    views = {}
    if "elev_spring_departure" in s:
        m = s[(s["status"] == "migrant") & (s.get("elev_status") == "migrant")]
        views = {e: dict(n=int(m[[e, f"elev_{e}"]].dropna().shape[0]), median_days_apart=float((m[f"elev_{e}"] - m[e]).median()))
                 for e in ("spring_departure", "spring_arrival", "autumn_departure", "autumn_arrival")}
    for k, v in dict(timing_models=rows, tracking=track, partial_migration=pm_rows, wolves_beside_caribou=wc).items():
        if v:
            pd.DataFrame(v).to_csv(os.path.join(od, f"{k}.csv"), index=False, float_format="%.3f")
    counts = s.groupby(["species", "status"]).size().unstack(fill_value=0).to_dict("index")
    out = dict(animal_years=counts, kept={f"{r['species']} {r['event']}": r["model"] for r in rows if r.get("kept")}, partial_migration=pm,
               displacement_vs_elevation=views, rule=f"kept over the calendar: interval of the log-likelihood gain above 0 and at least {o.get('min_gain_days', 1.0)} day closer, "
               "leaving each animal out", reading="views of the same tracks; tracking slope 1 = follows snow day for day, 0 = the same date each year")
    _json(out, os.path.join(od, "migration_timing.json"))
    print(json.dumps({k: out[k] for k in ("animal_years", "kept")}, indent=1, default=str))
    return out


# --- known answers -----------------------------------------------------------------------------------------------------

def simulate(n_animals, n_years, slope, rng, resident_share=0.25):
    """Daily tracks of migrants whose spring departure moves ``slope`` days per day of snow-off, plus residents."""
    rows, truth = [], []
    for a in range(n_animals):
        habit = rng.normal(0, 4)
        res_animal = rng.uniform() < resident_share
        for y in range(2005, 2005 + n_years):
            off = rng.normal(130, 12)
            dep = 110 + habit + slope * (off - 130) + rng.normal(0, 2)
            arr, back = dep + rng.uniform(12, 25), rng.uniform(280, 300)
            D = 0 if res_animal else rng.uniform(40, 90)
            t = np.arange(1, 351)
            s1, s2 = (arr - dep) / (2 * LN9), 4.0
            disp = D * (1 / (1 + np.exp(((dep + arr) / 2 - t) / s1)) - 1 / (1 + np.exp((back - t) / s2)))
            lat = 55 + disp / KM + rng.normal(0, 1.0, len(t)) / KM
            lon = -118 + rng.normal(0, 1.0, len(t)) / (KM * np.cos(np.deg2rad(55)))
            ts = pd.Timestamp(f"{y}-01-01", tz="UTC") + pd.to_timedelta(t - 1, "D") + pd.Timedelta("12h")
            rows.append(pd.DataFrame(dict(uid=f"a{a:02d}", timestamp=ts, latitude=lat, longitude=lon, group_id=f"g{a % 2}")))
            truth.append(dict(uid=f"a{a:02d}", year=y, migrant=not res_animal, spring_departure=dep if D else np.nan, snow_off=off))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(truth)


def known(cfg, gate=False):
    rng, res = np.random.default_rng(0), {}
    for name, slope in (("tracks_snow", 1.0), ("fixed_habit", 0.0)):
        tr, truth = simulate(14, 4, slope, rng)
        d = os.path.join(cfg["out_dir"], "known", name)
        os.makedirs(d, exist_ok=True)
        tr.to_csv(os.path.join(d, "tracks.csv"), index=False)
        c = dict(cfg, out_dir=d, species=dict(sim=dict(tracks=os.path.join(d, "tracks.csv"))), segment=dict(cfg.get("segment") or {}, n_boot=20))
        s = segment(c, "sim", force=True).merge(truth, on=["uid", "year"], suffixes=("", "_true"))
        s["snow_off_winter"] = s["snow_off"]
        c["models"] = dict(events=dict(spring_departure=dict(snow=["snow_off_winter"])), n_boot=200, min_gain_days=1.0)
        rows, track = timing_models(s, c, "sim")
        m = s[s["migrant"]]
        err = (m["spring_departure"] - m["spring_departure_true"]).abs()
        kept = any(r.get("kept") for r in rows if r["model"] == "snow")
        w = next((t for t in track if t["level"] == "within"), {})
        res[name] = dict(class_accuracy=float(((s["status"] == "migrant") == s["migrant"]).mean()), date_error_median=float(err.median()),
                         snow_kept=kept, within_slope=w.get("slope"), within_ci=[w.get("low"), w.get("high")])
    ok = dict(classes=all(v["class_accuracy"] >= 0.9 for v in res.values()), dates=all(v["date_error_median"] <= 4 for v in res.values()),
              snow_found=res["tracks_snow"]["snow_kept"], habit_not_snow=not res["fixed_habit"]["snow_kept"],
              slope_one=abs((res["tracks_snow"]["within_slope"] or 9) - 1) < 0.25, slope_zero=abs(res["fixed_habit"]["within_slope"] or 9) < 0.25)
    out = dict(cases=res, checks=ok, passed=all(ok.values()))
    _json(out, os.path.join(cfg["out_dir"], "known", "known.json"))
    print(json.dumps(out, indent=1, default=float))
    if gate and not out["passed"]:
        raise SystemExit("known answers not recovered; do not read the real fits")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["known", "segment", "snow", "greenup", "models"])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--species", action="append", default=[])
    ap.add_argument("--year", type=int, action="append", default=[])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--gate", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    if a.what == "known":
        known(cfg, a.gate)
    elif a.what == "segment":
        for sp in a.species or list(cfg["species"]):
            segment(cfg, sp, a.force)
    elif a.what in ("snow", "greenup"):
        for y in a.year:
            (snow if a.what == "snow" else greenup)(cfg, y, a.force)
    elif models(cfg) is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
