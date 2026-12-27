"""
Local rasters -> terrestrial environment scenes.

    python -m naturenet.environment.terrestrial_env.pipeline static    --config canada_env.yaml
    python -m naturenet.environment.terrestrial_env.pipeline dynamic   --config canada_env.yaml [--channel ndvi] [--year 2010]
    python -m naturenet.environment.terrestrial_env.pipeline landcover --config canada_env.yaml [--year 2015]
    python -m naturenet.environment.terrestrial_env.pipeline epochs      --config canada_env.yaml [--channel built_s] [--year 2015]
    python -m naturenet.environment.terrestrial_env.pipeline disturbance --config canada_env.yaml [--year 2005]
    python -m naturenet.environment.terrestrial_env.pipeline roads       --config canada_env.yaml
    python -m naturenet.environment.terrestrial_env.pipeline assemble  --config canada_env.yaml
    python -m naturenet.environment.terrestrial_env.pipeline all       --config canada_env.yaml
    python -m naturenet.environment.terrestrial_env.pipeline check     --config canada_env.yaml   # why is ndvi empty?

Config::

    tag: canada_wolf_caribou
    out_dir: /data/nlahaye/NatureNet/terrestrial/env/canada
    work_dir: /data/nlahaye/NatureNet/terrestrial/env/canada/work
    grid: {lon_bounds: [-125.0, -110.0], lat_bounds: [49.0, 60.0], res_deg: 0.01}
    mask: {tracks: [/data/.../wolves_movement_2h.csv], buffer_km: 15}   # optional: keep only cells near the tracks, so a
                                                # fine grid needs little disk; other cells get fill_value
    time: {start: 2002-01-01, end: 2015-12-31, every_days: 8}
    workers: 8
    static:
      dem: {paths: [/data/.../dem/*.tif]}            # COP-DEM / NASADEM / SRTM tiles (any CRS)
    dynamic:
      ndvi: {paths: /data/.../appeears/MOD13Q1*_NDVI_doy*.tif, qa_paths: /data/.../MOD13Q1*_pixel_reliability_doy*.tif,
             qa_good: [0, 1], scale: 1.0e-4, valid_range: [-2000, 10000], window_days: 16, max_age_days: 32}
      snow: {paths: /data/.../appeears/MOD10A1*_NDSI_Snow_Cover_doy*.tif, scale: 0.01, valid_range: [0, 100],
             window_days: 1, max_age_days: 8}
    landcover:                                  # annual categorical map -> per-cell class fractions
      product: MCD12Q1.061_LC_Type1             # cache key: work/landcover/<product>/lc_<year>.npz
      paths: /data/.../appeears/landcover/MCD12Q1.061_LC_Type1_doy{year}001_aid*.tif   # {year} template / glob
      years: [2001, 2016]                       # (or paths: {2015: /data/.../LC100_2015.tif, ...})
      nodata: [255]                             # fractions over valid pixels only
      select: nearest                           # nearest (default) | latest_before; gap -> lc_epoch_gap_years
      classes: {forest: [1, 2, 3, 4, 5, 8, 9], shrub: [6, 7], herb: [10], wetland: [11], crop: [12, 14],
                urban: [13], snow_ice: [15], bare: [16], water: [17]}
    epochs:                                     # continuous multi-year layers (human footprint)
      built_s: {paths: {2000: [/data/.../GHS_BUILT_S_E2000_*_R4_C7.tif, ...], 2005: [...], ...},
                value: area_m2, valid_range: [0, 10000], note: "GHSL built-up surface (m2 per cell) -> fraction"}
      builtup_lc100: {paths: {2015: /data/.../..._BuiltUp-CoverFraction-layer_EPSG-4326_crop.tif, ...},
                   scale: 0.01, valid_range: [0, 100]}
      # select: latest_before (default; earlier scenes use the earliest epoch, gap recorded) | nearest
    disturbance:                                # annual categorical rasters (CanLaD), past-only window features
      paths: /data/.../canlad/canlad_annual_{year}_v1_1_20260508.tif     # {year} template or a glob
      years: [1985, 2015]
      classes: {harvest: [2, 5], fire: [1]}
      valid_codes: [0, 1, 2, 3, 4, 5, 6, 7, 8]
      windows: {harvest: [[1, 5], [6, 20]], fire: [[1, 10]]}            # lag years (scene year - layer year)
      years_since: {harvest: 30, fire: 30}                               # cap (years) when none in record
    roads:                                      # vector roads -> distance (km) and road-pixel fraction (static)
      sets: {all: {paths: [/data/.../nrn_rrn_ab_*.gpkg, /data/.../nrn_rrn_bc_*.gpkg], layer_pattern: ROADSEG}}
      # or several sources per set, each with its own layer / attribute filter (e.g. TIGER + BC Digital Road Atlas):
      #   sets: {major: {sources: [{paths: [.../tl_*_roads.shp], where: "MTFCC IN ('S1100', 'S1200')"},
      #                            {paths: [.../dgtl_road_atlas.gdb], layer_pattern: MPAR, where: "RD_CLASS = 'highway'"}]}}
      crs: EPSG:3978                            # metric CRS for the distance transform
      res_m: 250
      buffer_km: 25
    features:
      snow_persistence: {source: snow, days: 30, threshold: 0.1}   # past-only fraction of snow-covered days
      ndvi_anomaly: {source: ndvi}                                 # minus 16-day-of-year climatology (retrospective)
      age_channels: false                                          # add <channel>_age_days layers
    output: {fill_value: -9999.0, train_every_days: 32}

Stages cache one (H, W) float32 .npy per (channel, date) under work_dir/cache (skip existing), so ``dynamic`` can be
gridded over channel x year in a local-launcher plan. ``assemble`` builds one (C, H, W) scene every ``every_days``
using only data at or before the scene date (latest product within ``max_age_days``); env_meta records per-channel
``future_information`` (none / within_window / retrospective / epoch / snapshot) for the coverage audit and
SceneStack. Disturbance windows use only layers strictly before the scene year; roads are a present-day snapshot.
``dynamic.<ch>.gap_fill: true`` fills missing cells (cloud, QA) with the newest earlier value within max_age_days;
ndvi_anomaly then uses the climatology of the date each value was observed.
Missing inputs warn and leave NaN (scene ``complete`` false if any non-static channel is entirely missing).
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

from naturenet.environment.cmems_env import store
from naturenet.environment.cmems_env.grid import KM_PER_DEG, Grid, aggregate_raster

log = logging.getLogger("terrestrial_env")

DOY_RE = re.compile(r"doy(\d{4})(\d{3})")
YMD_RE = re.compile(r"(?<!\d)(\d{4})[-_]?(\d{2})[-_]?(\d{2})(?!\d)")
AYYYYDDD_RE = re.compile(r"\.A(\d{4})(\d{3})\.")


def parse_date(path):
    """AppEEARS 'doyYYYYDDD', MODIS '.AYYYYDDD.' or YYYYMMDD / YYYY-MM-DD in the file name."""
    b = os.path.basename(path)
    for rx in (DOY_RE, AYYYYDDD_RE):
        m = rx.search(b)
        if m:
            return pd.Timestamp(int(m.group(1)), 1, 1) + pd.Timedelta(days=int(m.group(2)) - 1)
    m = YMD_RE.search(b)
    if m:
        try:
            return pd.Timestamp(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    return None


def make_grid(cfg):
    g = cfg["grid"]
    return Grid(float(g["lon_bounds"][0]), float(g["lon_bounds"][1]), float(g["lat_bounds"][0]),
                float(g["lat_bounds"][1]), float(g["res_deg"]))


def _glob(p):
    pats = p if isinstance(p, (list, tuple)) else [p]
    out = []
    for q in pats:
        hits = sorted(glob.glob(os.path.expanduser(str(q))))
        if not hits:
            log.warning("no files match %s", q)
        out += hits
    return out


def cache_path(cfg, channel, date):
    return os.path.join(cfg["work_dir"], "cache", channel, f"{pd.Timestamp(date):%Y%m%d}.npy")


def near_tracks(cfg):
    """Boolean grid of the cells within ``mask.buffer_km`` of any fix in ``mask.tracks``, or None without ``mask``.

    Cached in work_dir/near_tracks.npz with the settings that made it: caches and scenes hold only these cells, so a
    changed grid, buffer or track list needs a new work_dir and out_dir (checked here)."""
    spec = cfg.get("mask")
    if not spec:
        return None
    from scipy.ndimage import distance_transform_edt
    grid = make_grid(cfg)
    p = os.path.join(cfg["work_dir"], "near_tracks.npz")
    key = json.dumps(dict(grid=grid.to_dict(), tracks=sorted(map(str, spec["tracks"])), buffer_km=float(spec["buffer_km"])))
    if os.path.exists(p):
        with np.load(p) as z:
            if str(z["key"]) != key:
                raise ValueError(f"{p} was made with other grid / mask settings; use a new work_dir and out_dir")
            return np.unpackbits(z["bits"], count=grid.ny * grid.nx).reshape(grid.shape).astype(bool)
    hit = np.zeros(grid.shape, bool)
    for f in spec["tracks"]:
        if not os.path.exists(f):
            raise FileNotFoundError(f"mask.tracks: {f} not found (run the telemetry plan first)")
        t = pd.read_csv(f, usecols=["latitude", "longitude"]).dropna()
        r = np.floor((grid.lat_max - t["latitude"].to_numpy()) / grid.res).astype(int)
        c = np.floor((t["longitude"].to_numpy() - grid.lon_min) / grid.res).astype(int)
        k = (r >= 0) & (r < grid.ny) & (c >= 0) & (c < grid.nx)
        if not k.all():
            log.warning("%s: %d of %d fixes are outside the grid", f, int((~k).sum()), len(k))
        hit[r[k], c[k]] = True
    if not hit.any():
        raise ValueError("mask.tracks: no fix falls inside the grid")
    m = distance_transform_edt(~hit, sampling=(grid.dy_km(), float(np.mean(grid.dx_km())))) <= float(spec["buffer_km"])
    os.makedirs(cfg["work_dir"], exist_ok=True)
    tmp = f"{p}.{os.getpid()}.tmp.npz"                   # stages run in parallel; each writes the same content
    np.savez_compressed(tmp, bits=np.packbits(m), key=np.array(key))
    os.replace(tmp, p)
    log.info("mask: %d of %d cells within %s km of a fix", int(m.sum()), m.size, spec["buffer_km"])
    return m


def _save_npy(path, a, mask=None):
    """Float32 cache file; with ``mask`` only the masked cells, as a vector."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npy"
    np.save(tmp, (a if mask is None else a[mask]).astype(np.float32))
    os.replace(tmp, path)


def _load_npy(path, mask=None):
    a = np.load(path)
    if mask is None or a.ndim != 1:
        return a
    out = np.full(mask.shape, np.nan, np.float32)
    out[mask] = a
    return out


# ------------------------------------------------------------------------------------------------ static
def terrain_from_elevation(elev, grid):
    """Slope (deg), aspect sin / cos from centred differences on the target grid (km spacing per row)."""
    dy = grid.dy_km() * 1000.0
    dx = (grid.dx_km() * 1000.0)[:, None]
    e = elev.astype(np.float64)
    gy, gx = np.gradient(e)          # per cell; rows grow southward
    dzdx = gx / dx
    dzdy = -gy / dy                  # northward gradient
    slope = np.rad2deg(np.arctan(np.hypot(dzdx, dzdy)))
    aspect = np.arctan2(-dzdx, -dzdy)   # downslope direction, clockwise from north
    return slope.astype(np.float32), np.sin(aspect).astype(np.float32), np.cos(aspect).astype(np.float32)


def build_static(cfg, force=False):
    grid = make_grid(cfg)
    out = os.path.join(cfg["work_dir"], "static.npz")
    if os.path.exists(out) and not force:
        log.info("static exists: %s", out)
        return dict(np.load(out))
    dem = (cfg.get("static") or {}).get("dem")
    layers = {}
    if dem:
        files = _glob(dem["paths"])
        s = np.zeros(grid.shape)
        ss = np.zeros(grid.shape)
        n = np.zeros(grid.shape)
        for p in files:
            try:
                a = aggregate_raster(p, grid, band=int(dem.get("band", 1)), stats=("sum", "count", "std", "mean"))
            except Exception as e:  # noqa: BLE001 - warn and continue
                log.warning("DEM tile %s failed: %s", p, e)
                continue
            c = a["count"]
            ok = c > 0
            s[ok] += a["sum"][ok]
            sd = np.nan_to_num(a["std"])
            ss[ok] += (sd[ok] ** 2 + a["mean"][ok] ** 2) * c[ok]
            n[ok] += c[ok]
        with np.errstate(invalid="ignore", divide="ignore"):
            elev = np.where(n > 0, s / n, np.nan)
            rug = np.where(n > 1, np.sqrt(np.maximum(ss / n - elev ** 2, 0)), np.nan)
        slope, asin, acos = terrain_from_elevation(np.nan_to_num(elev, nan=np.nanmean(elev) if np.isfinite(elev).any()
                                                                 else 0.0), grid)
        bad = ~np.isfinite(elev)
        for a in (slope, asin, acos):
            a[bad] = np.nan
        layers = dict(elevation=elev.astype(np.float32), slope=slope, aspect_sin=asin, aspect_cos=acos,
                      ruggedness=rug.astype(np.float32))
    else:
        log.warning("no static.dem configured; no terrain layers")
    os.makedirs(cfg["work_dir"], exist_ok=True)
    np.savez(out, **layers)
    return layers


# ------------------------------------------------------------------------------------------------ dynamic
def _masked_tmp(val_path, qa_path, qa_good, work):
    """Write a float32 GeoTIFF of val with QA-rejected pixels set to NaN (same raster grid required)."""
    import rasterio
    with rasterio.open(val_path) as v, rasterio.open(qa_path) as q:
        if (v.width, v.height) != (q.width, q.height) or v.transform != q.transform:
            raise ValueError(f"QA raster {qa_path} is not on the grid of {val_path}")
        x = v.read(1).astype(np.float32)
        if v.nodata is not None:
            x[x == v.nodata] = np.nan
        qa = q.read(1)
        x[~np.isin(qa, qa_good)] = np.nan
        prof = v.profile.copy()
        prof.update(dtype="float32", nodata=np.nan, count=1, compress="deflate")
    os.makedirs(work, exist_ok=True)
    tmp = os.path.join(work, os.path.basename(val_path) + ".qa.tif")
    with rasterio.open(tmp, "w", **prof) as d:
        d.write(x, 1)
    return tmp


def _pair_qa(files, qa_files):
    by_date = {}
    for q in qa_files:
        d = parse_date(q)
        if d is not None:
            by_date.setdefault(d, []).append(q)
    out = {}
    for f in files:
        d = parse_date(f)
        cands = by_date.get(d, [])
        # same tile / prefix when several QA files share a date
        stem = os.path.basename(f).split("_doy")[0].split(".A")[0]
        best = [q for q in cands if os.path.basename(q).split("_doy")[0].split(".A")[0][:8] == stem[:8]] or cands
        out[f] = best[0] if best else None
    return out


def _is_empty(path):
    """True for a cached raster without one valid cell (or an unreadable one)."""
    try:
        return not np.isfinite(np.load(path)).any()
    except Exception:  # noqa: BLE001 - truncated file
        return True


def _valid_count(a):
    """Valid pixels per cell; an interpolated coarse raster without a usable count gets 1 wherever it has a value."""
    c = a["count"]
    return np.where(np.isfinite(c), c, np.isfinite(a["sum"]).astype(c.dtype))


def build_dynamic(cfg, channel=None, year=None, force=False):
    """Cache one raster per (channel, date). Cached rasters without any valid cell are rebuilt; a date whose files all
    fail to read is not cached. Exits with an error when files were processed but no raster has a valid cell."""
    grid, mask = make_grid(cfg), near_tracks(cfg)
    dyn = cfg.get("dynamic") or {}
    chans = [channel] if channel else list(dyn)
    work = os.path.join(cfg["work_dir"], "tmp")
    jobs = []
    for ch in chans:
        spec = dyn.get(ch)
        if spec is None:
            log.warning("dynamic channel %s not configured", ch)
            continue
        files = [f for f in _glob(spec["paths"]) if parse_date(f) is not None]
        if year:
            files = [f for f in files if parse_date(f).year == int(year)]
        qa = _pair_qa(files, _glob(spec["qa_paths"])) if spec.get("qa_paths") else {}
        by_date = {}
        for f in files:
            by_date.setdefault(parse_date(f), []).append(f)       # several tiles per date are mosaicked
        for d, fs in sorted(by_date.items()):
            cp = cache_path(cfg, ch, d)
            if os.path.exists(cp) and not force and not _is_empty(cp):
                continue
            jobs.append((ch, spec, d, fs, qa, cp))
    log.info("dynamic: %d (channel, date) rasters to aggregate", len(jobs))

    def one(job):
        ch, spec, d, fs, qa, cp = job
        lo, hi = spec.get("valid_range", (-np.inf, np.inf))
        scale, off = float(spec.get("scale", 1.0)), float(spec.get("offset", 0.0))
        if spec.get("scale_if_integer", True) and scale != 1.0 and fs:
            # AppEEARS may deliver scaled float32 (product API DataType) or raw integers: scale raw only
            import rasterio
            with rasterio.open(fs[0]) as s0:
                if np.issubdtype(np.dtype(s0.dtypes[0]), np.floating):
                    lo, hi = lo * scale + off, hi * scale + off
                    scale, off = 1.0, 0.0

        def func(x):
            return np.where((x >= lo) & (x <= hi), x * scale + off, np.nan)
        s, n = np.zeros(grid.shape), np.zeros(grid.shape)
        n_read = 0
        for f in fs:
            tmp = None
            try:
                src = f
                if qa.get(f):
                    tmp = src = _masked_tmp(f, qa[f], spec.get("qa_good", [0]), work)
                a = aggregate_raster(src, grid, func=func, stats=("sum", "count"))
                c = _valid_count(a)
                ok = c > 0
                s[ok] += a["sum"][ok]
                n[ok] += c[ok]
                n_read += 1
            except Exception as e:  # noqa: BLE001
                log.warning("%s %s: %s failed: %s", ch, d.date(), f, e)
            finally:
                if tmp and os.path.exists(tmp):
                    os.remove(tmp)
        with np.errstate(invalid="ignore", divide="ignore"):
            if n_read:
                _save_npy(cp, np.where(n > 0, s / n, np.nan), mask)
            elif os.path.exists(cp):
                os.remove(cp)                      # an old empty raster: leave nothing, so a rerun retries it
        return ch, d, n_read, float((n > 0).mean())

    res = {}
    with ThreadPoolExecutor(max_workers=int(cfg.get("workers", 4))) as ex:
        for ch, d, n_read, share in ex.map(one, jobs):
            log.info("%s %s %s: %.0f%% of cells valid", "cached" if n_read else "NOT cached (every file failed)", ch,
                     d.date(), 100 * share)
            res.setdefault(ch, []).append((n_read, share))
    bad = []
    for ch, v in res.items():
        n_fail, n_empty = sum(k == 0 for k, _ in v), sum(k > 0 and x == 0 for k, x in v)
        log.info("%s: %d dates processed, %d failed to read, %d without a valid cell, mean valid share %.2f", ch, len(v),
                 n_fail, n_empty, np.mean([x for _, x in v]))
        if n_fail + n_empty == len(v) and len(v) > 1:      # a single fully clouded date is normal
            bad.append(f"{ch}: {n_fail} of {len(v)} dates failed to read, {n_empty} have no valid cell")
    if bad:
        raise SystemExit("ERROR: no usable raster produced (" + "; ".join(bad) + "). Diagnose with: python -m "
                         "naturenet.environment.terrestrial_env.pipeline check -y <this config>")
    return len(jobs)


def check_dynamic(cfg, channel=None):
    """Print, per dynamic channel, what is on disk and how many valid cells survive each step for one middle date.
    Writes nothing except a temporary QA-masked raster."""
    import inspect
    import tempfile

    import rasterio
    from naturenet.environment.cmems_env import grid as gmod
    grid = make_grid(cfg)
    src = inspect.getsource(gmod._interp_coarse_raster)
    print(f"pipeline.py : {__file__}\ngrid.py     : {gmod.__file__}")
    print(f"grid.py fix : count for coarse rasters {'yes' if 'isfinite(v)' in src else 'NO'}, "
          f"padding without boundless reads {'yes' if 'boundless=True' not in src else 'NO'}")
    print(f"rasterio {rasterio.__version__}, GDAL {rasterio.__gdal_version__}; grid {grid.shape}, {grid.res} deg")
    for ch, spec in (cfg.get("dynamic") or {}).items():
        if channel and ch != channel:
            continue
        found = _glob(spec["paths"])
        files = [f for f in found if parse_date(f) is not None]
        qa_files = _glob(spec["qa_paths"]) if spec.get("qa_paths") else []
        _, cf = _cached_dates(cfg, ch)
        some = cf[:: max(1, len(cf) // 20)]
        print(f"\n[{ch}] {len(found)} files ({len(files)} with a date), {len(qa_files)} QA files; {len(cf)} cached rasters, "
              f"{sum(_is_empty(f) for f in some)} of {len(some)} sampled are empty")
        if some:
            print(f"  newest cached raster written {pd.Timestamp(max(os.path.getmtime(f) for f in cf), unit='s')} UTC")
        if not files:
            continue
        f = files[len(files) // 2]
        q = _pair_qa([f], qa_files).get(f)
        print(f"  file: {f}\n  QA  : {q}")
        try:
            with rasterio.open(f) as r:
                x = r.read(1)
                print(f"  raw : {r.dtypes[0]} {x.shape} nodata={r.nodata} crs={r.crs} pixel={r.transform.a:.6f} "
                      f"bounds={tuple(round(b, 3) for b in r.bounds)} min={np.nanmin(x)} max={np.nanmax(x)}")
                ok = np.isfinite(x) & (x != r.nodata if r.nodata is not None else True)
                print(f"  not nodata      : {ok.mean():.2f}")
                floating = np.issubdtype(x.dtype, np.floating)
            lo, hi = spec.get("valid_range", (-np.inf, np.inf))
            k = float(spec.get("scale", 1.0)) if floating and spec.get("scale_if_integer", True) else 1.0
            o = float(spec.get("offset", 0.0)) if k != 1.0 else 0.0
            ok &= (x >= lo * k + o) & (x <= hi * k + o)
            print(f"  + valid range   : {ok.mean():.2f}")
            src_p = f
            with tempfile.TemporaryDirectory() as td:
                if q:
                    with rasterio.open(q) as r:
                        qa = r.read(1)
                    v, n = np.unique(qa, return_counts=True)
                    print("  QA codes        : " + ", ".join(f"{a}={b / qa.size:.2f}" for a, b in zip(v, n))
                          + f"; kept {spec.get('qa_good', [0])}")
                    print(f"  + QA            : {(ok & np.isin(qa, spec.get('qa_good', [0]))).mean():.2f}")
                    src_p = _masked_tmp(f, q, spec.get("qa_good", [0]), td)
                a = aggregate_raster(src_p, grid, stats=("sum", "count"),
                                     func=lambda z: np.where((z >= lo * k + o) & (z <= hi * k + o), z, np.nan))
            print(f"  on the grid     : {(_valid_count(a) > 0).mean():.2f}")
        except Exception:  # noqa: BLE001 - this is the diagnosis
            import traceback
            print("  FAILED here:")
            traceback.print_exc(file=sys.stdout)


# ------------------------------------------------------------------------------------------------ land cover
def _lc_dir(cfg):
    """Cache dir for land-cover fractions: work/landcover/<product>/ (flat work/landcover/ when no product is set, the
    legacy layout). Keying by product keeps e.g. LC100 and MCD12Q1 fractions from ever being mixed in one stack."""
    prod = (cfg.get("landcover") or {}).get("product")
    return os.path.join(cfg["work_dir"], "landcover", *([str(prod)] if prod else []))


def landcover_sources(lc):
    """{year: path}. ``paths`` is either a {year: path-or-glob} map, or a template with {year} (or a glob containing
    {year}) together with ``years: [first, last]``."""
    ps = lc.get("paths") or {}
    if isinstance(ps, dict):
        items = {int(y): p for y, p in ps.items()}
    else:
        y0, y1 = (lc.get("years") or [None, None])[:2]
        if y0 is None:
            raise ValueError("landcover.paths given as a template needs landcover.years: [first, last]")
        items = {y: str(ps).format(year=y) for y in range(int(y0), int(y1) + 1)}
    out = {}
    for y, p in sorted(items.items()):
        hits = sorted(glob.glob(os.path.expanduser(str(p)))) if any(c in str(p) for c in "*?[") else [p]
        out[y] = hits[0] if hits else str(p)
    return out


def build_landcover(cfg, year=None, force=False):
    grid = make_grid(cfg)
    lc = cfg.get("landcover") or {}
    classes = lc.get("classes", {})
    nodata = lc.get("nodata")          # e.g. [255] for MCD12Q1: fractions are over valid pixels only
    done = []
    for y, p in landcover_sources(lc).items():
        if year and int(y) != int(year):
            continue
        cp = os.path.join(_lc_dir(cfg), f"lc_{int(y)}.npz")
        if os.path.exists(cp) and not force:
            done.append(int(y))
            continue
        if not os.path.exists(p):
            log.warning("land cover %s for %s missing; skipped", p, y)
            continue
        valid = None
        if nodata is not None:
            nd = np.asarray(nodata)
            valid = aggregate_raster(p, grid, func=lambda x: (~np.isin(x, nd)).astype(np.float64),
                                     stats=("mean",))["mean"]
            valid = np.where(valid > 0, valid, np.nan)
        out = {}
        for name, codes in classes.items():
            codes = np.asarray(codes)
            a = aggregate_raster(p, grid, func=lambda x, c=codes: np.isin(x, c).astype(np.float64),
                                 stats=("mean",))["mean"]
            out[f"lc_{name}"] = (a / valid if valid is not None else a).astype(np.float32)
        os.makedirs(os.path.dirname(cp), exist_ok=True)
        tmp = cp + ".tmp.npz"
        np.savez(tmp, **out)
        os.replace(tmp, cp)
        done.append(int(y))
    return done


def _load_landcover(cfg):
    d = _lc_dir(cfg)
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "lc_*.npz"))):
        b = os.path.basename(p)
        if ".tmp." in b:
            continue
        out[int(b[3:7])] = dict(np.load(p))
    return out


# ------------------------------------------------------------------------------------------------ epochs
def _epoch_files(spec):
    out = {}
    for y, p in sorted((spec.get("paths") or {}).items()):
        fs = _glob(p)
        if fs:
            out[int(y)] = fs
        else:
            log.warning("epoch %s: no files", y)
    return out


def _pixel_area_m2(path, lat):
    """Area (m2) of one EPSG:4326 pixel of `path` at latitudes `lat` (ny,)."""
    import rasterio
    with rasterio.open(path) as s:
        rx, ry = abs(s.transform.a), abs(s.transform.e)
    return (rx * KM_PER_DEG * np.cos(np.deg2rad(lat))) * (ry * KM_PER_DEG) * 1.0e6


def build_epochs(cfg, channel=None, year=None, force=False):
    """Continuous epoch rasters (several tiles per epoch are mosaicked) -> work_dir/epochs/<name>_<year>.npy.

    ``value: area_m2`` (GHSL BUILT-S, m2 built-up per pixel) is turned into a built-up fraction of each target cell
    from the source pixel area; otherwise x * scale + offset within valid_range is averaged.
    """
    grid, mask = make_grid(cfg), near_tracks(cfg)
    done = []
    for name, spec in (cfg.get("epochs") or {}).items():
        if channel and name != channel:
            continue
        lo, hi = spec.get("valid_range", (-np.inf, np.inf))
        scale, off = float(spec.get("scale", 1.0)), float(spec.get("offset", 0.0))
        for y, fs in _epoch_files(spec).items():
            if year and int(y) != int(year):
                continue
            cp = os.path.join(cfg["work_dir"], "epochs", f"{name}_{y}.npy")
            if os.path.exists(cp) and not force:
                done.append((name, y))
                continue
            s, n = np.zeros(grid.shape), np.zeros(grid.shape)
            for f in fs:
                try:
                    a = aggregate_raster(f, grid, func=lambda x: np.where((x >= lo) & (x <= hi), x * scale + off,
                                                                           np.nan), stats=("sum", "count"))
                except Exception as e:  # noqa: BLE001 - warn and continue
                    log.warning("epoch %s %s: %s failed: %s", name, y, f, e)
                    continue
                ok = a["count"] > 0
                v = a["sum"].astype(np.float64)
                if spec.get("value") == "area_m2":
                    v = v / _pixel_area_m2(f, grid.lat)[:, None]
                s[ok] += v[ok]
                n[ok] += a["count"][ok]
            if not (n > 0).any():
                log.warning("epoch %s %s: no valid pixels on the grid; not cached (rerun retries)", name, y)
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                m = np.where(n > 0, s / n, np.nan)
            if spec.get("value") == "area_m2":
                m = np.clip(m, 0.0, 1.0)
            _save_npy(cp, m, mask)
            done.append((name, y))
            log.info("cached epoch %s %s", name, y)
    return done


def _load_epochs(cfg):
    out = {}
    for p in sorted(glob.glob(os.path.join(cfg["work_dir"], "epochs", "*.npy"))):
        if p.endswith(".tmp.npy"):
            continue
        name, y = os.path.basename(p)[:-4].rsplit("_", 1)
        if name in (cfg.get("epochs") or {}):
            out.setdefault(name, {})[int(y)] = p
    return out


def select_epoch(years, t_year, policy="latest_before"):
    """Epoch year for a scene year: latest epoch <= t_year (else the earliest), or the nearest one."""
    years = np.array(sorted(years))
    if policy == "nearest":
        return int(years[np.argmin(np.abs(years - t_year))])
    before = years[years <= t_year]
    return int(before[-1] if len(before) else years[0])


# ------------------------------------------------------------------------------------------------ disturbance
def _dist_path(spec, y):
    p = spec["paths"]
    if isinstance(p, dict):
        q = p.get(y, p.get(str(y)))
        return _glob(q) if q else []
    if "{year}" in str(p):
        return _glob(str(p).format(year=y))
    return [f for f in _glob(p) if re.search(rf"(?<!\d){y}(?!\d)", os.path.basename(f))]


def _dist_years(spec):
    y0, y1 = spec.get("years", [1985, 2015])
    return list(range(int(y0), int(y1) + 1))


def build_disturbance(cfg, year=None, force=False):
    """Per-year fraction of each target cell in each disturbance class -> work_dir/disturbance/<cls>_<year>.npy."""
    spec = cfg.get("disturbance") or {}
    if not spec:
        return []
    grid, mask = make_grid(cfg), near_tracks(cfg)
    classes = spec.get("classes", {})
    valid = np.asarray(spec.get("valid_codes", []))
    jobs = []
    for y in _dist_years(spec):
        if year and y != int(year):
            continue
        todo = [c for c in classes if force or not os.path.exists(
            os.path.join(cfg["work_dir"], "disturbance", f"{c}_{y}.npy"))]
        if not todo:
            continue
        fs = _dist_path(spec, y)
        if not fs:
            log.warning("disturbance %s: no raster; years in this window will count as missing", y)
            continue
        jobs.append((y, fs, todo))

    def one(job):
        y, fs, todo = job
        for c in todo:
            codes = np.asarray(classes[c])
            s, n = np.zeros(grid.shape), np.zeros(grid.shape)
            for f in fs:
                try:
                    def func(x, codes=codes):
                        ok = np.isin(x, valid) if valid.size else np.ones(x.shape, bool)
                        return np.where(ok, np.isin(x, codes).astype(np.float64), np.nan)
                    a = aggregate_raster(f, grid, func=func, stats=("sum", "count"))
                except Exception as e:  # noqa: BLE001
                    log.warning("disturbance %s %s: %s failed: %s", c, y, f, e)
                    continue
                ok = a["count"] > 0
                s[ok] += a["sum"][ok]
                n[ok] += a["count"][ok]
            if not (n > 0).any():
                log.warning("disturbance %s %s: no valid pixels on the grid; not cached (rerun retries)", c, y)
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                _save_npy(os.path.join(cfg["work_dir"], "disturbance", f"{c}_{y}.npy"), np.where(n > 0, s / n, np.nan),
                          mask)
        return y

    with ThreadPoolExecutor(max_workers=int(cfg.get("workers", 4))) as ex:
        for y in ex.map(one, jobs):
            log.info("cached disturbance %s", y)
    return [j[0] for j in jobs]


def disturbance_channels(spec):
    out = []
    for c, wins in (spec.get("windows") or {}).items():
        out += [f"{c}_frac_{int(a)}_{int(b)}y" for a, b in wins]
    out += [f"years_since_{c}" for c in (spec.get("years_since") or {})]
    return out + (["dist_missing_years"] if out else [])


def disturbance_features(cfg, t_year, cache):
    """Past-only features for a scene in t_year from layers of years strictly before it.

    <cls>_frac_<a>_<b>y: summed per-year class fraction over layer years t_year-b .. t_year-a (clipped to 1);
    years_since_<cls>: lag to the most recent year with fraction > 0 (cap when none); dist_missing_years: number of
    configured layer years missing (failed / absent) in the longest window (missing years contribute nothing).
    """
    spec = cfg.get("disturbance") or {}
    grid = make_grid(cfg)
    out = {}

    def layer(c, y):
        key = (c, y)
        if key not in cache:
            p = os.path.join(cfg["work_dir"], "disturbance", f"{c}_{y}.npy")
            cache[key] = _load_npy(p, cache.get("_mask")) if os.path.exists(p) else None
        return cache[key]

    lags = [int(b) for w in (spec.get("windows") or {}).values() for _, b in w]
    lags += [int(v) for v in (spec.get("years_since") or {}).values()]
    max_lag = max(lags) if lags else 0
    classes = set(spec.get("windows") or {}) | set(spec.get("years_since") or {})
    rec = set(_dist_years(spec))           # years before the configured record are not counted as missing
    missing = sum(all(layer(c, t_year - k) is None for c in classes) for k in range(1, max_lag + 1)
                  if t_year - k in rec)
    for c, wins in (spec.get("windows") or {}).items():
        for a, b in wins:
            acc = np.zeros(grid.shape, np.float64)
            seen = np.zeros(grid.shape, bool)
            for k in range(int(a), int(b) + 1):
                x = layer(c, t_year - k)
                if x is None:
                    continue
                ok = np.isfinite(x)
                acc[ok] += x[ok]
                seen |= ok
            out[f"{c}_frac_{int(a)}_{int(b)}y"] = np.where(seen, np.clip(acc, 0, 1), np.nan).astype(np.float32)
    for c, cap in (spec.get("years_since") or {}).items():
        ys = np.full(grid.shape, np.nan, np.float32)
        seen = np.zeros(grid.shape, bool)
        for k in range(1, int(cap) + 1):
            x = layer(c, t_year - k)
            if x is None:
                continue
            hit = np.isfinite(x) & (x > 0) & np.isnan(ys)
            ys[hit] = k
            seen |= np.isfinite(x)
        ys[seen & np.isnan(ys)] = float(cap)
        out[f"years_since_{c}"] = ys
    if out:
        out["dist_missing_years"] = np.full(grid.shape, missing, np.float32)
    return out


# ------------------------------------------------------------------------------------------------ roads
def road_sources(rs):
    """A road set's sources: ``sources: [{paths, layer_pattern, where}, ...]`` or the flat single-source form."""
    if rs.get("sources"):
        return [dict(s) for s in rs["sources"]]
    return [{k: rs.get(k) for k in ("paths", "layer_pattern", "where")}]


def _road_frames(rs, bbox_ll):
    import geopandas as gpd
    import pyogrio
    import shapely
    from shapely.geometry import box
    # a GeoSeries (not a tuple) so files in a projected CRS (e.g. BC Albers, EPSG:3005) are filtered correctly
    bb = gpd.GeoSeries([box(*bbox_ll)], crs="EPSG:4326")
    frames = []
    for src in road_sources(rs):
        for p in _glob(src.get("paths") or []):
            try:
                layers = [l[0] for l in pyogrio.list_layers(p)]
                pat = src.get("layer_pattern")
                use = [l for l in layers if not pat or pat.lower() in l.lower()] or ([] if pat else layers[:1])
                if not use:
                    log.warning("roads %s: no layer matches %s (layers: %s)", p, pat, layers)
                for l in use:
                    g = gpd.read_file(p, layer=l, bbox=bb, where=src.get("where"))
                    g = g[["geometry"]].to_crs(rs.get("_crs"))
                    g["geometry"] = shapely.force_2d(g.geometry.values)
                    log.info("roads %s [%s]: %d features", os.path.basename(p.rstrip("/")), l, len(g))
                    frames.append(g)
            except Exception as e:  # noqa: BLE001 - warn and continue
                log.warning("roads %s failed: %s", p, e)
    return frames


def _roads_signature(spec):
    """Hash of the roads config and of every matched source file (name, size, mtime)."""
    import hashlib
    files = []
    for rs in (spec.get("sets") or {}).values():
        for src in road_sources(rs):
            for p in sorted(glob.glob(os.path.expanduser(str(q))) for q in (src.get("paths") or [])):
                for f in p:
                    st = os.stat(f)
                    files.append(f"{f}:{st.st_size}:{int(st.st_mtime)}")
    blob = json.dumps(dict(spec=spec, files=sorted(set(files))), sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()


def build_roads(cfg, force=False):
    """Vector roads -> per-set distance (m) and road-mask GeoTIFFs in a metric CRS -> roads.npz on the grid.

    Channels: road_dist_km_<set> (mean distance to the nearest road over the cell) and road_frac_<set> (fraction of
    road pixels at res_m: a density proxy). Roads outside the provided files (other provinces, the US) are absent,
    so distances near those borders are upper bounds.
    """
    spec = cfg.get("roads") or {}
    out = os.path.join(cfg["work_dir"], "roads.npz")
    if not spec:
        return {}
    sig = _roads_signature(spec)
    if os.path.exists(out) and not force:
        old = dict(np.load(out))
        if str(old.pop("_signature", "")) == sig:
            log.info("roads exist: %s", out)
            return old
        log.info("road sources or filters changed since %s was written: rebuilding", out)
    import rasterio
    from rasterio import features
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds
    from scipy import ndimage
    grid = make_grid(cfg)
    crs = spec.get("crs", "EPSG:3978")
    res = float(spec.get("res_m", 250))
    buf = float(spec.get("buffer_km", 25)) * 1000.0
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", crs, grid.lon_min, grid.lat_min, grid.lon_max, grid.lat_max,
                                      densify_pts=21)
    x0, y0, x1, y1 = x0 - buf, y0 - buf, x1 + buf, y1 + buf
    W, H = int(np.ceil((x1 - x0) / res)), int(np.ceil((y1 - y0) / res))
    tr = from_origin(x0, y1, res, res)
    dlon = buf / 1000.0 / (KM_PER_DEG * max(np.cos(np.deg2rad(grid.lat_max)), 0.1))
    bbox_ll = (grid.lon_min - dlon, grid.lat_min - buf / 1000.0 / KM_PER_DEG, grid.lon_max + dlon,
               grid.lat_max + buf / 1000.0 / KM_PER_DEG)
    rdir = os.path.join(cfg["work_dir"], "roads")
    os.makedirs(rdir, exist_ok=True)
    layers, complete = {}, True
    prof = dict(driver="GTiff", height=H, width=W, count=1, crs=crs, transform=tr, compress="deflate", tiled=True)
    for name, rs in (spec.get("sets") or {}).items():
        frames = _road_frames({**rs, "_crs": crs}, bbox_ll)
        geoms = [g for f in frames for g in f.geometry if g is not None and not g.is_empty]
        if not geoms:
            log.warning("roads %s: no geometries; channels will be NaN", name)
            layers[f"road_dist_km_{name}"] = np.full(grid.shape, np.nan, np.float32)
            layers[f"road_frac_{name}"] = np.full(grid.shape, np.nan, np.float32)
            complete = False
            continue
        mask = features.rasterize(((g, 1) for g in geoms), out_shape=(H, W), transform=tr, fill=0,
                                  all_touched=True, dtype="uint8")
        dist = (ndimage.distance_transform_edt(mask == 0) * res).astype(np.float32)
        paths = {}
        for k, a, dt in (("mask", mask, "uint8"), ("dist_m", dist, "float32")):
            paths[k] = os.path.join(rdir, f"{name}_{k}.tif")
            tmp = paths[k] + ".part.tif"
            with rasterio.open(tmp, "w", dtype=dt, **prof) as d:
                d.write(a.astype(dt), 1)
            os.replace(tmp, paths[k])
        layers[f"road_dist_km_{name}"] = (aggregate_raster(paths["dist_m"], grid, stats=("mean",))["mean"]
                                          / 1000.0).astype(np.float32)
        layers[f"road_frac_{name}"] = aggregate_raster(paths["mask"], grid, func=lambda x: x.astype(np.float64),
                                                       stats=("mean",))["mean"].astype(np.float32)
        log.info("roads %s: %d geometries", name, len(geoms))
    if complete:
        np.savez(out, _signature=np.array(sig), **layers)
    else:
        log.warning("roads incomplete: %s not written, so a rerun retries the missing sets", out)
    return layers


# ------------------------------------------------------------------------------------------------ assemble
def _cached_dates(cfg, ch):
    files = sorted(glob.glob(os.path.join(cfg["work_dir"], "cache", ch, "*.npy")))
    files = [f for f in files if not f.endswith(".tmp.npy")]
    return pd.DatetimeIndex([pd.Timestamp(os.path.basename(f)[:8]) for f in files]), files


def _latest(dates, files, t, max_age_days):
    i = dates.searchsorted(t, side="right") - 1
    if i < 0 or (t - dates[i]).days > max_age_days:
        return None, None
    return files[i], (t - dates[i]).days


def _latest_valid(dates, files, t, max_age_days, return_age=False, mask=None):
    """Per cell, the newest valid value at or before t within max_age_days (fills cloud gaps from the past only).
    return_age: also the age in days of the value used in each cell (NaN where nothing was found)."""
    out = age = None
    for i in range(dates.searchsorted(t, side="right") - 1, -1, -1):
        a_days = (t - dates[i]).days
        if a_days > max_age_days:
            break
        a = _load_npy(files[i], mask)
        if out is None:
            out, age = np.full(a.shape, np.nan, np.float32), np.full(a.shape, np.nan, np.float32)
        new = ~np.isfinite(out) & np.isfinite(a)
        out[new], age[new] = a[new], a_days
        if np.isfinite(out).all():
            break
    return (out, age) if return_age else out


def _anomaly_of_filled(values, age, t, clim, bin_days=16):
    """values minus the climatology of the day-of-year bin each value was OBSERVED in. The scene date's own bin would
    compare an autumn value with the winter mean, and has no mean at all where winter is never cloud / snow free."""
    out = np.full(values.shape, np.nan, np.float32)
    for a in np.unique(age[np.isfinite(age)]):
        b = ((t - pd.Timedelta(days=int(a))).day_of_year - 1) // bin_days
        if b in clim:
            m = age == a
            out[m] = values[m] - clim[b][m]
    return out


def _climatology(dates, files, bin_days=16, mask=None):
    """Mean per day-of-year bin over every cached year (uses all years: retrospective by construction)."""
    sums, cnts = {}, {}
    for d, f in zip(dates, files):
        b = (d.day_of_year - 1) // bin_days
        a = _load_npy(f, mask)
        ok = np.isfinite(a)
        if b not in sums:
            sums[b], cnts[b] = np.zeros(a.shape), np.zeros(a.shape)
        sums[b][ok] += a[ok]
        cnts[b][ok] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return {b: np.where(cnts[b] > 0, sums[b] / cnts[b], np.nan).astype(np.float32) for b in sums}


def channel_info(cfg):
    info = {}
    for ch, spec in (cfg.get("dynamic") or {}).items():
        w = int(spec.get("window_days", 1))
        info[ch] = dict(kind="dynamic", window_days=w, max_age_days=int(spec.get("max_age_days", 2 * w)),
                        future_information="within_window" if w > 1 else "none")
    feats = cfg.get("features") or {}
    if feats.get("snow_persistence"):
        info["snow_persistence"] = dict(kind="derived", window_days=0, future_information="none",
                                        days=int(feats["snow_persistence"].get("days", 30)))
    if feats.get("ndvi_anomaly"):
        info["ndvi_anomaly"] = dict(kind="derived", future_information="retrospective",
                                    note="climatology uses every cached year")
    for name, spec in (cfg.get("epochs") or {}).items():
        info[name] = dict(kind="epoch", future_information="epoch", select=spec.get("select", "latest_before"),
                          note=spec.get("note", ""))
        info[f"{name}_epoch_gap_years"] = dict(kind="derived", future_information="none")
    dspec = cfg.get("disturbance") or {}
    for c in disturbance_channels(dspec):
        info[c] = dict(kind="disturbance", future_information="none",
                       note="layers of years strictly before the scene year")
    for name in ((cfg.get("roads") or {}).get("sets") or {}):
        for c in (f"road_dist_km_{name}", f"road_frac_{name}"):
            info[c] = dict(kind="snapshot", future_information="snapshot",
                           note="present-day road network applied to every scene date")
    return info


def inputs_fingerprint(cfg):
    """Hash of every cached input (name, size, mtime) under work_dir: changes when a missing input is filled in."""
    import hashlib
    h = hashlib.sha1()
    w = cfg["work_dir"]
    for root, _, files in sorted(os.walk(w)):
        if os.path.relpath(root, w).split(os.sep)[0] in ("tmp", "roads"):
            continue
        for f in sorted(files):
            if f.endswith((".npy", ".npz")) and ".tmp." not in f:
                st = os.stat(os.path.join(root, f))
                h.update(f"{os.path.relpath(os.path.join(root, f), w)}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()


def assemble(cfg, force=False):
    grid = make_grid(cfg)
    tag, od = cfg["tag"], cfg["out_dir"]
    os.makedirs(od, exist_ok=True)
    tcfg = cfg["time"]
    t0 = pd.Timestamp(tcfg["start"])
    days = pd.date_range(t0, pd.Timestamp(tcfg["end"]), freq=f"{int(tcfg.get('every_days', 8))}D")
    fillv = float((cfg.get("output") or {}).get("fill_value", -9999.0))
    static_p = os.path.join(cfg["work_dir"], "static.npz")
    static = dict(np.load(static_p)) if os.path.exists(static_p) else {}
    if not static:
        log.warning("no static layers (run the static stage first)")
    lcs = _load_landcover(cfg)
    lc_names = sorted({k for v in lcs.values() for k in v})
    epochs = _load_epochs(cfg)
    for name in (cfg.get("epochs") or {}):
        if name not in epochs:
            log.warning("epoch channel %s has no cached rasters (run the epochs stage); it will be NaN", name)
    epoch_names = list(cfg.get("epochs") or {})
    dist_names = disturbance_channels(cfg.get("disturbance") or {})
    mask = near_tracks(cfg)
    dist_cache = {"_mask": mask}
    roads_p = os.path.join(cfg["work_dir"], "roads.npz")
    roads = ({k: v for k, v in np.load(roads_p).items() if not k.startswith("_")} if os.path.exists(roads_p)
             else {})
    for name in ((cfg.get("roads") or {}).get("sets") or {}):
        for c in (f"road_dist_km_{name}", f"road_frac_{name}"):
            if c not in roads:
                log.warning("road channel %s missing (run the roads stage); it will be NaN", c)
                roads[c] = np.full(grid.shape, np.nan, np.float32)
    dyn = cfg.get("dynamic") or {}
    feats = cfg.get("features") or {}
    cached = {ch: _cached_dates(cfg, ch) for ch in dyn}
    for ch, (dts, _) in cached.items():
        if not len(dts):
            log.warning("dynamic channel %s has no cached rasters; it will be NaN", ch)
    info = channel_info(cfg)
    order = list(dyn)
    if feats.get("snow_persistence"):
        order.append("snow_persistence")
    clim = None
    if feats.get("ndvi_anomaly"):
        src = feats["ndvi_anomaly"].get("source", "ndvi")
        clim = (_climatology(*cached[src], mask=mask) if src in cached and len(cached[src][0]) else {}), src
        order.append("ndvi_anomaly")
    age = bool(feats.get("age_channels"))
    if age:
        order += [f"{ch}_age_days" for ch in dyn]
    order += lc_names + (["lc_epoch_gap_years"] if lc_names else [])
    order += epoch_names + [f"{n}_epoch_gap_years" for n in epoch_names] + dist_names + list(roads) + list(static)
    static_names = list(static)
    old_meta = os.path.join(od, f"{tag}_env_meta.json")
    fp = inputs_fingerprint(cfg)
    if not force and os.path.exists(old_meta):
        try:
            om = json.load(open(old_meta))
        except ValueError:
            om = {}
        old = om.get("channels")
        if old is not None and old != order:
            log.warning("channel list changed (%d -> %d channels): rewriting every scene", len(old), len(order))
            force = True
        elif old is not None and (om.get("sources") or {}).get("dynamic") not in (None, json.loads(json.dumps(dyn))):
            log.info("dynamic settings changed since the last assemble: rewriting every scene")
            force = True
        elif om.get("inputs_fingerprint") not in (None, fp):
            log.info("cached inputs changed since the last assemble: rewriting every scene")
            force = True
    scene_dir = os.path.join(od, "scenes")
    os.makedirs(scene_dir, exist_ok=True)
    rows, cover, ages = [], [], []
    for d in days:
        # t = days since time.start ({i} of env_data_format scene_file_template; date in the scene index)
        path = os.path.join(scene_dir, f"{tag}_t{int((d - t0).days)}.zarr")
        layers, complete, cell_age = {}, True, {}
        for ch in dyn:
            dts, fs = cached[ch]
            f, a = _latest(dts, fs, d, info[ch]["max_age_days"]) if len(dts) else (None, None)
            if f and dyn[ch].get("gap_fill"):
                layers[ch], cell_age[ch] = _latest_valid(dts, fs, d, info[ch]["max_age_days"], return_age=True,
                                                          mask=mask)
            else:
                layers[ch] = _load_npy(f, mask) if f else np.full(grid.shape, np.nan, np.float32)
            if f is None or not np.isfinite(layers[ch]).any():
                complete = False
            if age:
                layers[f"{ch}_age_days"] = cell_age.get(ch, np.full(grid.shape, np.nan if a is None else a, np.float32))
        if feats.get("snow_persistence"):
            sp = feats["snow_persistence"]
            dts, fs = cached.get(sp.get("source", "snow"), (pd.DatetimeIndex([]), []))
            m = (dts <= d) & (dts > d - pd.Timedelta(days=int(sp.get("days", 30))))
            if m.any():
                st = np.stack([_load_npy(f, mask) for f, k in zip(fs, m) if k])
                with np.errstate(invalid="ignore"):
                    frac = np.nanmean(np.where(np.isfinite(st), st > float(sp.get("threshold", 0.1)), np.nan), 0)
                layers["snow_persistence"] = frac.astype(np.float32)
            else:
                layers["snow_persistence"] = np.full(grid.shape, np.nan, np.float32)
        if clim is not None:
            cl, src = clim
            b = (d.day_of_year - 1) // 16
            if src in cell_age:
                layers["ndvi_anomaly"] = _anomaly_of_filled(layers[src], cell_age[src], d, cl)
            else:
                layers["ndvi_anomaly"] = (layers[src] - cl[b]) if b in cl else np.full(grid.shape, np.nan, np.float32)
        if lc_names:
            y = select_epoch(sorted(lcs), d.year, (cfg.get("landcover") or {}).get("select", "nearest"))
            for n in lc_names:
                layers[n] = lcs[y].get(n, np.full(grid.shape, np.nan, np.float32))
            layers["lc_epoch_gap_years"] = np.full(grid.shape, abs(d.year - y), np.float32)
        for n in epoch_names:
            ep = epochs.get(n, {})
            if ep:
                y = select_epoch(list(ep), d.year, (cfg["epochs"][n] or {}).get("select", "latest_before"))
                layers[n] = _load_npy(ep[y], mask)
                layers[f"{n}_epoch_gap_years"] = np.full(grid.shape, d.year - y, np.float32)
            else:
                layers[n] = layers[f"{n}_epoch_gap_years"] = np.full(grid.shape, np.nan, np.float32)
        if dist_names:
            if d.year not in dist_cache.setdefault("_feat", {}):
                dist_cache["_feat"][d.year] = disturbance_features(cfg, d.year, dist_cache)
            layers.update(dist_cache["_feat"][d.year])
        layers.update(roads)
        layers.update(static)
        ok_c = np.stack([np.isfinite(layers[c]) for c in order])
        inside = np.ones(grid.shape, bool) if mask is None else mask
        cover.append([*(ok_c[:, inside].mean(1)), ok_c[:, inside].all(0).mean()])
        ages.append({f"{ch}_mean_age_days": float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
                     for ch, v in cell_age.items()})
        if not os.path.exists(path) or force:
            cube = np.stack([np.asarray(layers[c], np.float32) for c in order])
            cube[~np.isfinite(cube)] = fillv
            if mask is not None:
                cube[:, ~mask] = fillv
            store.save_scene(path, cube, attrs=dict(date=str(d.date()), channels=order))
        rows.append(dict(t=int((d - t0).days), date=str(d.date()), path=path, complete=bool(complete)))
    _write_channel_coverage(cfg, order, rows, cover, ages)
    return _write_outputs(cfg, grid, order, static_names, rows, t0, fillv, info, fp)


def _write_channel_coverage(cfg, order, rows, cover, ages=None):
    """<tag>_channel_coverage.csv: share of valid cells per scene and channel, and of cells valid in every channel;
    <ch>_mean_age_days of the values used for gap-filled channels."""
    cv = pd.DataFrame(cover, columns=list(order) + ["all_channels"])
    cv.insert(0, "date", [r["date"] for r in rows])
    pd.concat([cv, pd.DataFrame(ages or [{}] * len(cv))], axis=1).to_csv(
        os.path.join(cfg["out_dir"], f"{cfg['tag']}_channel_coverage.csv"), index=False, float_format="%.4f")
    m = cv.drop(columns="date").mean()
    log.info("mean share of valid cells: %s", ", ".join(f"{c}={v:.2f}" for c, v in m.items()))
    empty = [c for c in order if m[c] == 0]
    if empty:
        log.warning("channels EMPTY in every scene: %s. Models drop cells and choices with any missing channel, so "
                    "nothing downstream can be fitted; fix or remove them first", empty)


def _write_outputs(cfg, grid, order, static_names, rows, t0, fillv, info, fingerprint=None):
    tag, od = cfg["tag"], cfg["out_dir"]
    idx = pd.DataFrame(rows, columns=["t", "date", "path", "complete"])
    idx.to_csv(os.path.join(od, f"{tag}_scene_index.csv"), index=False)
    for n in order:
        if n.startswith("lc_") and n != "lc_epoch_gap_years":
            info[n] = dict(kind="epoch", future_information="epoch")
        elif n in static_names:
            info[n] = dict(kind="static", future_information="none")
    meta = dict(tag=tag, channels=order, n_channels=len(order), static_channels=static_names,
                derived_channels=[c for c in order if info.get(c, {}).get("kind") == "derived"],
                grid=grid.to_dict(), mask=cfg.get("mask"), fill_value=fillv, time_start=str(t0.date()), t_definition="days since time_start",
                channel_info=info, sources=dict(static=(cfg.get("static") or {}), dynamic=(cfg.get("dynamic") or {}),
                                                landcover=(cfg.get("landcover") or {}),
                                                epochs=(cfg.get("epochs") or {}),
                                                disturbance=(cfg.get("disturbance") or {}),
                                                roads=(cfg.get("roads") or {})),
                features=cfg.get("features", {}), inputs_fingerprint=fingerprint)
    with open(os.path.join(od, f"{tag}_env_meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    ok = idx[idx["complete"]]
    every = int((cfg.get("output") or {}).get("train_every_days", 32))
    files = list(ok["path"])
    tr = [p for p, t in zip(files, ok["t"]) if t % every == 0] or files[:: max(1, len(files) // 50)]
    block = dict(data=dict(number_channels=len(order), fill_value=fillv,
                           valid_min=float((cfg.get("output") or {}).get("valid_min", -1000.0)), valid_max=1.0e8,
                           reader_type="zarr_to_numpy", chan_dim=0, files_train=tr, files_test=files))
    with open(os.path.join(od, f"{tag}_sitfuse_data_block.yaml"), "w") as f:
        f.write(f"# SIT-FUSE model config data: block. {len(order)} channels; order in {tag}_env_meta.json.\n"
                f"#   python -m naturenet.environment.sync_v2_configs sitfuse --model <model.yaml> --block <this>\n")
        yaml.safe_dump(block, f, sort_keys=False)
    log.info("wrote %d scenes (%d incomplete), %d channels", len(idx), int((~idx["complete"]).sum()), len(order))
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stage", choices=["static", "dynamic", "landcover", "epochs", "disturbance", "roads", "assemble",
                                      "all", "check"])
    ap.add_argument("--config", "-y", required=True)
    ap.add_argument("--channel")
    ap.add_argument("--year", type=int)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    if a.stage == "check":
        check_dynamic(cfg, a.channel)
        return
    if a.stage in ("static", "all"):
        build_static(cfg, a.force)
    if a.stage in ("dynamic", "all"):
        build_dynamic(cfg, a.channel, a.year, a.force)
    if a.stage in ("landcover", "all"):
        build_landcover(cfg, a.year, a.force)
    if a.stage in ("epochs", "all"):
        build_epochs(cfg, a.channel, a.year, a.force)
    if a.stage in ("disturbance", "all"):
        build_disturbance(cfg, a.year, a.force)
    if a.stage in ("roads", "all"):
        build_roads(cfg, a.force)
    if a.stage in ("assemble", "all"):
        assemble(cfg, a.force)


if __name__ == "__main__":
    main()
