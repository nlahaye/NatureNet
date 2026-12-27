"""
Which grid cell size suits a set of tracks? Compares candidate sizes on the observed steps and on measured terrain.

    python -m naturenet.telemetry.cell_size -y naturenet-terrestrial-studies/config/telemetry/cell_size.yaml [--dataset ID]

Per dataset, three tables (rerun skips the ones already written; --force redoes them):

``<id>_steps.csv``     per cell size, averaged over random grid offsets: share of steps that stay, move one cell or jump
                       further; entropy (bits) of the 9 actions; ``false_move`` = chance that an animal that has not
                       moved changes cell because of GPS error; distinct cells per choice set; cells to the 95 % step.
``<id>_terrain.csv``   per cell size: share of the 30 m terrain variance inside a choice set (observed end point and its
                       alternatives) that is left after averaging over the cell.
``<id>_choice.csv``    per cell size: held-out gain (log-probability per step, leave-animals-out) of terrain averaged to
                       the cell over movement alone, and the difference from the finest size, with intervals from
                       resampling animals. Same steps and alternatives at every size, so sizes are directly comparable.

Cells are squares in metres. GPS error: per-axis sigma of one fix; ``gps_sigma_m: null`` uses the mode of the short steps
(for a resting animal the step length is Rayleigh with mode sigma * sqrt(2)), an upper bound when animals rarely rest.

Config::

    out_dir: ...
    crs: "EPSG:3979"
    cells_m: [100, 250, 500, 1000]
    n_offsets: 20
    n_alt: 10
    max_strata: 40000          # random steps per dataset, spread over animals in proportion
    n_folds: 5
    seed: 0
    dem: {paths: [".../NASADEM_HGT_*.tif"]}    # or {url: "https://.../{ns}{lat:02d}...{ew}{lon:03d}....tif"} (1 degree tiles)
    datasets:
      - {id: canada_wolves, movement_csv: ..., step_h: 2, max_dt_h: 2.42, gps_sigma_m: null}
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd
import yaml

M_PER_DEG = 111195.0
TERRAIN = ["elev", "slope", "north", "tpi"]
SUMMARY = ["slope", "steep", "north", "relief"]


def rest_sigma(step_m, hi=150.0, bw=4.0):
    """Per-axis GPS sigma (m) from the mode of the short step lengths."""
    s = step_m[step_m < hi]
    if len(s) < 200:
        return np.nan
    h = np.bincount(np.floor(s).astype(int), minlength=int(hi)).astype(float)
    x = np.arange(int(hi)) + 0.5
    k = np.exp(-0.5 * ((x[:, None] - x[None]) / bw) ** 2)
    k /= k.sum(0, keepdims=True)
    return float(x[np.argmax(k @ h)] / np.sqrt(2))


def false_move(cell, sigma, rng, n=200000):
    """P(cell changes | animal did not move) for two fixes with independent errors, position uniform in the cell."""
    p = rng.uniform(0, cell, (n, 2))
    a, b = (np.floor((p + rng.normal(0, sigma, (n, 2))) / cell) for _ in range(2))
    return float(np.mean((a != b).any(1)))


def step_metrics(x0, y0, x1, y1, cells, sigma, n_offsets, rng):
    rows = []
    d = np.hypot(x1 - x0, y1 - y0)
    for c in cells:
        acc = []
        for ox, oy in rng.uniform(0, c, (n_offsets, 2)):
            dx = np.floor((x1 + ox) / c) - np.floor((x0 + ox) / c)
            dy = np.floor((y1 + oy) / c) - np.floor((y0 + oy) / c)
            ch = np.maximum(np.abs(dx), np.abs(dy))
            p = np.bincount((np.sign(dy) * 3 + np.sign(dx) + 4).astype(int), minlength=9) / len(dx)
            p = p[p > 0]
            acc.append([np.mean(ch == 0), np.mean(ch == 1), np.mean(ch > 1), -(p * np.log2(p)).sum()])
        a = np.mean(acc, 0)
        rows.append(dict(cell_m=c, stay=a[0], one_cell=a[1], multi_cell=a[2], action_bits=a[3],
                         false_move=false_move(c, sigma, rng), cells_to_p50=np.quantile(d, .5) / c,
                         cells_to_p95=np.quantile(d, .95) / c, cells_to_p99=np.quantile(d, .99) / c))
    return pd.DataFrame(rows)


def _dem_sources(dem, w, s, e, n):
    if dem.get("url"):
        out = []
        for la in range(int(np.floor(s)), int(np.floor(n)) + 1):
            for lo in range(int(np.floor(w)), int(np.floor(e)) + 1):
                out.append(dem["url"].format(ns="N" if la >= 0 else "S", lat=abs(la), ew="E" if lo >= 0 else "W", lon=abs(lo)))
        return out
    return sorted(p for g in dem["paths"] for p in glob.glob(g))


def _read_block(dem, w, s, e, n, cache):
    """DEM (float32, NaN outside), its top-left corner and pixel size, for a lon / lat box."""
    import rasterio
    from rasterio.merge import merge
    from rasterio.errors import RasterioIOError
    ds = []
    for p in _dem_sources(dem, w, s, e, n):
        if p not in cache:
            try:
                cache[p] = rasterio.open(p)
            except RasterioIOError as err:
                print(f"WARNING: elevation tile not available: {p} ({err})")
                cache[p] = None
        d = cache[p]
        if d is not None and d.bounds.left < e and d.bounds.right > w and d.bounds.bottom < n and d.bounds.top > s:
            ds.append(d)
    if not ds:
        return None
    a, tr = merge(ds, bounds=(w, s, e, n), nodata=np.nan, dtype="float32")
    a = a[0]
    a[a < -500] = np.nan
    return a, tr


def terrain_at(lat, lon, cells, dem, block_deg=0.5, margin_deg=0.05, tpi_m=1000.0):
    """{cell: (n, 4) array of elevation, slope (deg), northness, topographic position averaged over that cell}.
    Cell 0 = the 30 m pixel itself."""
    from scipy.ndimage import uniform_filter
    out = {c: np.full((len(lat), len(TERRAIN)), np.nan, np.float32) for c in cells}
    by, bx = np.floor(lat / block_deg).astype(int), np.floor(lon / block_deg).astype(int)
    cache = {}
    groups = pd.DataFrame(dict(by=by, bx=bx)).groupby(["by", "bx"]).indices
    for (i, j), q in groups.items():
        s, w = i * block_deg - margin_deg, j * block_deg - margin_deg
        r = _read_block(dem, w, s, w + block_deg + 2 * margin_deg, s + block_deg + 2 * margin_deg, cache)
        if r is None:
            continue
        z, tr = r
        dy = -tr.e * M_PER_DEG
        dx = tr.a * M_PER_DEG * np.cos(np.deg2rad((i + 0.5) * block_deg))
        gy, gx = np.gradient(z, dy, dx)                                        # rows run north to south
        g = np.hypot(gx, gy)
        slope = np.rad2deg(np.arctan(g))
        north = gy / np.sqrt(1 + g ** 2)                                       # sin(slope) * cos(aspect), > 0 = faces north
        ok = np.isfinite(z)
        size = (2 * int(round(tpi_m / dy)) + 1, 2 * int(round(tpi_m / dx)) + 1)
        m = uniform_filter(np.where(ok, z, 0).astype(np.float64), size) / np.maximum(uniform_filter(ok.astype(np.float64), size), 1e-9)
        lay = [z, slope, north, (z - m).astype(np.float32)]
        ro = np.clip(((tr.f - lat[q]) / -tr.e).astype(int), 0, z.shape[0] - 1)
        co = np.clip(((lon[q] - tr.c) / tr.a).astype(int), 0, z.shape[1] - 1)
        rows, cols = np.arange(z.shape[0]), np.arange(z.shape[1])
        for c in cells:
            if c == 0:
                for v, a in enumerate(lay):
                    out[c][q, v] = a[ro, co]
                continue
            R, C = (rows * dy // c).astype(int), (cols * dx // c).astype(int)
            rs, cs = np.flatnonzero(np.r_[True, np.diff(R) > 0]), np.flatnonzero(np.r_[True, np.diff(C) > 0])
            cnt = np.add.reduceat(np.add.reduceat(np.isfinite(slope).astype(np.float64), rs, 0), cs, 1)
            for v, a in enumerate(lay):
                t = np.add.reduceat(np.add.reduceat(np.where(np.isfinite(slope), a, 0).astype(np.float64), rs, 0), cs, 1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[c][q, v] = (t / cnt)[R[ro], C[co]]
    for d in cache.values():
        if d is not None:
            d.close()
    return out


def terrain_in_cells(row, col, grid, dem, steep_deg=20.0, flat_deg=5.0, block_cells=200):
    """(n, 4) array for map cells (``SUMMARY``): mean slope (deg), share of the cell steeper than ``steep_deg``, share that
    faces north (within 45 degrees, slope over ``flat_deg``) and height range (m), from the elevation pixels inside the cell.
    ``grid``: lon_min, lat_max, res (degrees). Values depend on the cell only, so a model over map cells can use them."""
    row, col = np.asarray(row), np.asarray(col)
    out = np.full((len(row), len(SUMMARY)), np.nan, np.float32)
    res, cache = float(grid["res"]), {}
    m = 3 / 3600                                                               # a few pixels, so slopes at the edge are complete
    groups = pd.DataFrame(dict(b=row // block_cells, d=col // block_cells)).groupby(["b", "d"]).indices
    for (b, d), q in groups.items():
        r0, r1, c0, c1 = row[q].min(), row[q].max() + 1, col[q].min(), col[q].max() + 1
        n, w = grid["lat_max"] - r0 * res, grid["lon_min"] + c0 * res
        s, e = grid["lat_max"] - r1 * res, grid["lon_min"] + c1 * res
        r = _read_block(dem, w - m, s - m, e + m, n + m, cache)
        if r is None:
            continue
        z, tr = r
        dy, dx = -tr.e * M_PER_DEG, tr.a * M_PER_DEG * np.cos(np.deg2rad((n + s) / 2))
        gy, gx = np.gradient(z, dy, dx)                                        # rows run north to south
        g = np.hypot(gx, gy)
        slope = np.rad2deg(np.arctan(g))
        R = np.floor((n - (tr.f + (np.arange(z.shape[0]) + 0.5) * tr.e)) / res).astype(int)
        C = np.floor((tr.c + (np.arange(z.shape[1]) + 0.5) * tr.a - w) / res).astype(int)
        kr, kc = np.flatnonzero((R >= 0) & (R < r1 - r0)), np.flatnonzero((C >= 0) & (C < c1 - c0))
        if not len(kr) or not len(kc):
            continue
        R, C = R[kr], C[kc]
        rs, cs = np.flatnonzero(np.r_[True, np.diff(R) > 0]), np.flatnonzero(np.r_[True, np.diff(C) > 0])
        ok = np.isfinite(slope)

        def per_cell(a, f=np.add):
            t = np.full((r1 - r0, c1 - c0), np.nan)
            t[np.ix_(R[rs], C[cs])] = f.reduceat(f.reduceat(a[np.ix_(kr, kc)].astype(np.float64), rs, 0), cs, 1)
            return t

        cnt = per_cell(ok)
        faces_north = (gy >= g * np.cos(np.pi / 4)) & (slope > flat_deg)       # gy > 0: ground falls to the north
        hi, lo = per_cell(np.where(ok, z, -np.inf), np.maximum), per_cell(np.where(ok, z, np.inf), np.minimum)
        full = cnt >= 0.5 * np.nanmax(cnt) if np.nanmax(cnt) > 0 else np.zeros_like(cnt, bool)
        i, j = row[q] - r0, col[q] - c0
        with np.errstate(invalid="ignore", divide="ignore"):
            lay = [per_cell(np.where(ok, slope, 0)) / cnt, per_cell(ok & (slope > steep_deg)) / cnt,
                   per_cell(ok & faces_north) / cnt, hi - lo]
        for v, a in enumerate(lay):
            out[q, v] = np.where(full, a, np.nan)[i, j]
    for d in cache.values():
        if d is not None:
            d.close()
    return out


def sample_strata(tab, n, rng):
    s = tab.loc[tab["chosen"] == 1, "stratum_id"].to_numpy()
    return tab if len(s) <= n else tab[tab["stratum_id"].isin(rng.choice(s, n, replace=False))]


def _terrain_columns(tab, end, start):
    d = tab[["stratum_id", "alt_id", "chosen", "uid", "sl", "log_sl", "cos_ta"]].copy()
    e, s, n, t = (end[:, k].astype(float) for k in range(4))
    ang = 2 * np.pi * pd.to_datetime(tab["time"]).dt.day_of_year.to_numpy() / 365.25
    ze, zs = (e - np.nanmean(e)) / np.nanstd(e), (s - np.nanmean(s)) / np.nanstd(s)
    new = dict(elev=ze, elev_sq=ze ** 2, slope=zs, slope_sq=zs ** 2, north=n, tpi=t, climb=np.abs(e - start[:, 0]) / 1000,
               elev_sin=ze * np.sin(ang), elev_cos=ze * np.cos(ang), slope_sin=zs * np.sin(ang), slope_cos=zs * np.cos(ang))
    return d.assign(**new), list(new)


def choice_gain(tab, ends, starts, cells, n_folds, seed, l2=1.0, n_boot=1000):
    from naturenet.models.ssf import clogit
    from naturenet.models.ssf.run_choice_benchmark import group_folds
    move = ["sl", "log_sl", "cos_ta"]
    folds = group_folds(tab["uid"], n_folds, seed)
    sc = {}
    for c in [None, *cells]:
        d, cols = _terrain_columns(tab, ends[c if c is not None else cells[0]], starts[c if c is not None else cells[0]])
        f = move if c is None else move + cols
        d[f] = (d[f] - d[f].mean()) / d[f].std().replace(0, 1)
        parts = []
        for te in folds:
            m = d["uid"].astype(str).isin(te)
            parts.append(clogit.score(d[m], clogit.fit(d[~m], f, l2=l2))[["stratum_id", "uid", "logp"]])
        sc[c] = pd.concat(parts).set_index("stratum_id").sort_index()
    uid = sc[None]["uid"].astype(str)
    codes, _ = pd.factorize(uid)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, codes.max() + 1, (n_boot, codes.max() + 1))
    n = np.bincount(codes)

    def ci(g):
        t = np.bincount(codes, g)
        b = t[pick].sum(1) / n[pick].sum(1)
        return float(g.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))
    rows = []
    for c in cells:
        g = (sc[c]["logp"] - sc[None]["logp"]).to_numpy()
        h = (sc[c]["logp"] - sc[cells[0]]["logp"]).to_numpy()
        a, b = ci(g), ci(h)
        rows.append(dict(cell_m=c or 30, gain=a[0], gain_lo=a[1], gain_hi=a[2], vs_finest=b[0], vs_finest_lo=b[1],
                         vs_finest_hi=b[2], n_steps=len(g), n_animals=len(n)))
    return pd.DataFrame(rows)


def run_dataset(ds, cfg, force=False):
    from pyproj import Transformer
    from naturenet.models.ssf.candidates import build_candidates, fit_tentative
    od, i = cfg["out_dir"], ds["id"]
    os.makedirs(od, exist_ok=True)
    fn = {k: os.path.join(od, f"{i}_{k}.csv") for k in ("steps", "terrain", "choice")}
    if all(map(os.path.exists, fn.values())) and not force:
        print(f"exists: {fn['choice']}")
        return
    if not os.path.exists(ds["movement_csv"]):
        print(f"WARNING: {i}: {ds['movement_csv']} not found, skipped")
        return
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    tr = pd.read_csv(ds["movement_csv"], parse_dates=["timestamp"], dtype={"uid": str}).sort_values(["uid", "timestamp"])
    x, y = Transformer.from_crs("EPSG:4326", cfg["crs"], always_xy=True).transform(tr["longitude"].to_numpy(), tr["latitude"].to_numpy())
    dt = tr["timestamp"].diff().dt.total_seconds().to_numpy()[1:] / 3600
    ok = (tr["uid"].to_numpy()[1:] == tr["uid"].to_numpy()[:-1]) & (dt <= ds["max_dt_h"]) & (dt >= ds["step_h"] * 0.8 - 1e-6)
    x0, y0, x1, y1 = x[:-1][ok], y[:-1][ok], x[1:][ok], y[1:][ok]
    d = np.hypot(x1 - x0, y1 - y0)
    auto = rest_sigma(d)
    sig = float(ds.get("gps_sigma_m") or auto)
    st = step_metrics(x0, y0, x1, y1, cfg["cells_m"], sig, int(cfg.get("n_offsets", 20)), rng)
    st.insert(0, "dataset", i)
    st["gps_sigma_m"], st["n_steps"] = sig, len(d)
    for q in (25, 50, 75, 95):
        st[f"step_p{q}_m"] = np.quantile(d, q / 100)
    tab = build_candidates(tr, fit_tentative(tr), int(cfg.get("n_alt", 10)), int(cfg.get("seed", 0)), max_dt_h=ds["max_dt_h"])
    tab = sample_strata(tab, int(cfg.get("max_strata", 40000)), rng).sort_values(["stratum_id", "alt_id"]).reset_index(drop=True)
    T = Transformer.from_crs("EPSG:4326", cfg["crs"], always_xy=True)
    ex, ey = T.transform(tab["longitude"].to_numpy(), tab["latitude"].to_numpy())
    st["cells_in_choice_set"] = [pd.DataFrame(dict(s=tab["stratum_id"], k=np.floor(ex / c) * 1e6 + np.floor(ey / c)))
                                 .groupby("s")["k"].nunique().mean() for c in cfg["cells_m"]]
    st.to_csv(fn["steps"], index=False)
    print(st.round(3).to_string())
    cells = [0, *cfg["cells_m"]]
    ends = terrain_at(tab["latitude"].to_numpy(), tab["longitude"].to_numpy(), cells, cfg["dem"])
    starts = terrain_at(tab["lat_start"].to_numpy(), tab["lon_start"].to_numpy(), cells, cfg["dem"])
    bad = np.zeros(len(tab), bool)
    for c in cells:
        bad |= ~np.isfinite(ends[c]).all(1) | ~np.isfinite(starts[c]).all(1)
    drop = tab["stratum_id"].isin(set(tab.loc[bad, "stratum_id"])).to_numpy()
    tab, ends, starts = tab[~drop].reset_index(drop=True), {c: v[~drop] for c, v in ends.items()}, {c: v[~drop] for c, v in starts.items()}
    print(f"{i}: {tab['stratum_id'].nunique()} steps with terrain, {drop.mean():.1%} dropped")
    if tab["uid"].nunique() < 2:
        print(f"WARNING: {i}: no terrain at the choice sets (check dem); only {fn['steps']} was written")
        return
    sid, rows = tab["stratum_id"].to_numpy(), []
    var = {c: pd.DataFrame(ends[c].astype(float)).groupby(sid).var().mean().to_numpy() for c in cells}
    for c in cells:
        rows.append(dict(dataset=i, cell_m=c or 30, **{t: v for t, v in zip(TERRAIN, var[c] / var[0])}))
    pd.DataFrame(rows).to_csv(fn["terrain"], index=False)
    print(pd.DataFrame(rows).round(3).to_string())
    g = choice_gain(tab, ends, starts, cells, int(cfg.get("n_folds", 5)), int(cfg.get("seed", 0)))
    g.insert(0, "dataset", i)
    g.to_csv(fn["choice"], index=False)
    print(g.round(4).to_string(), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--dataset", nargs="*", help="only these dataset ids")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    for ds in cfg["datasets"]:
        if not a.dataset or ds["id"] in a.dataset:
            run_dataset(ds, cfg, a.force)


if __name__ == "__main__":
    main()
