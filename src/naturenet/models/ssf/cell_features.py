"""
Which grid cell size suits a set of tracks on gridded fields (ocean scenes, seafloor)? Counterpart of
``naturenet.telemetry.cell_size`` (30 m terrain, cells in metres) for daily scenes and cells in degrees.

    python -m naturenet.models.ssf.cell_features -y naturenet-marine-studies/config/diagnostics/nes_cell_size.yaml

The steps, alternatives and folds of an existing choice table are kept; only the area over which the environment is averaged
changes, so sizes are directly comparable. Outputs in ``out_dir`` (finished ones are kept unless --force):

``steps.csv``            per step length and cell size, averaged over random grid offsets: share of steps that stay, move
                         one cell or jump further; entropy (bits) of the 9 actions
``error.csv``            per cell size: share of fixes that land in another cell when their location error is redrawn
                         (original against its __aug copies)
``<table>_cells.parquet``  stratum_id, alt_id and ``<variable>__c<size in 1/1000 degree>`` for every end point (c0 = one
                         pixel of the elevation file); join table for run_choice_benchmark
``<table>_variation.csv``  variance between the alternatives of a choice set, relative to the smallest size

Config::

    out_dir: ...
    cells_deg: [0.05, 0.1, 0.25, 0.5, 1.0]
    n_offsets: 20
    seed: 0
    steps:                                     # movement_csv (max_dt_h) or the chosen steps of a choice table
      6h: {movement_csv: ..., min_dt_h: 4.8, max_dt_h: 7.5}
      24h: {choices: .../nes_track3h_issf_choices.csv}
    error: {augmented_csv: ..., max_fixes: 300000}
    tables: {h24: .../nes_track3h_issf_choices.csv}
    elevation: {paths: [.../gebco*.tif]}       # negative = below sea level; land pixels are left out of the averages
    scenes: {scene_index_csv: ..., env_meta_json: ..., mode: past_only, max_age_days: 1, time_col: time_start,
             channels: [sst, adt], square: [sst]}
    workers: 8

A scene cannot show anything finer than its own grid: sizes below it are skipped for scene channels. Cells start at whole
degrees, so scene bounds and cell sizes must fit together (checked).
"""
from __future__ import annotations

import argparse
import glob
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

BLOCK = 5            # degrees read at once from the elevation files


def tag(cell):
    return f"c{int(round(cell * 1000))}"


def _whole(x, what):
    k = int(round(x))
    if k < 1 or abs(x - k) > 1e-3 * max(k, 1):
        raise SystemExit(f"{what}: {x:.4f} is not a whole number")
    return k


# --- steps and location error ------------------------------------------------------------------------------------------
def step_metrics(lat0, lon0, lat1, lon1, cells, n_offsets, rng):
    rows = []
    for c in cells:
        acc = []
        for oy, ox in rng.uniform(0, c, (n_offsets, 2)):
            dy = np.floor((lat1 + oy) / c) - np.floor((lat0 + oy) / c)
            dx = np.floor((lon1 + ox) / c) - np.floor((lon0 + ox) / c)
            far = np.maximum(np.abs(dx), np.abs(dy))
            p = np.bincount((np.sign(dy) * 3 + np.sign(dx) + 4).astype(int), minlength=9) / len(dx)
            p = p[p > 0]
            acc.append([np.mean(far == 0), np.mean(far == 1), np.mean(far > 1), -(p * np.log2(p)).sum()])
        rows.append(dict(zip(("cell_deg", "stay", "one_cell", "multi_cell", "action_bits"), (c, *np.mean(acc, 0)))))
    return pd.DataFrame(rows)


def _steps_of(spec):
    if spec.get("choices"):
        d = pd.read_csv(spec["choices"], usecols=["chosen", "lat_start", "lon_start", "latitude", "longitude"])
        d = d[d["chosen"] == 1]
        return [d[c].to_numpy(float) for c in ("lat_start", "lon_start", "latitude", "longitude")]
    d = pd.read_csv(spec["movement_csv"], usecols=["uid", "timestamp", "latitude", "longitude"], dtype={"uid": str},
                    parse_dates=["timestamp"]).sort_values(["uid", "timestamp"])
    dt = d["timestamp"].diff().dt.total_seconds().to_numpy()[1:] / 3600
    u = d["uid"].to_numpy()
    ok = (u[1:] == u[:-1]) & (dt >= spec.get("min_dt_h", 0)) & (dt <= spec["max_dt_h"])
    la, lo = d["latitude"].to_numpy(float), d["longitude"].to_numpy(float)
    return [la[:-1][ok], lo[:-1][ok], la[1:][ok], lo[1:][ok]]


def error_metrics(path, cells, n_offsets, rng, max_fixes=300000):
    """Share of fixes in another cell after redrawing the location error; error size in km."""
    d = pd.read_csv(path, usecols=["uid", "timestamp", "latitude", "longitude"], dtype={"uid": str})
    s = d["uid"].str.split("__aug", n=1, expand=True).reindex(columns=[0, 1])
    d["base"], copy = s[0], s[1].notna()
    key = ["base", "timestamp"]
    m = d[copy].merge(d[~copy].drop_duplicates(key)[key + ["latitude", "longitude"]], on=key, suffixes=("", "_o"))
    if m.empty:
        print(f"WARNING: no __aug copies matched to originals in {path}; no error table")
        return None
    if len(m) > max_fixes:
        m = m.sample(max_fixes, random_state=0)
    la, lo, lao, loo = (m[c].to_numpy(float) for c in ("latitude", "longitude", "latitude_o", "longitude_o"))
    km = np.hypot((la - lao), (lo - loo) * np.cos(np.deg2rad(lao))) * 111.195
    t = step_metrics(lao, loo, la, lo, cells, n_offsets, rng)
    return pd.DataFrame(dict(cell_deg=t["cell_deg"], wrong_cell=1 - t["stay"], error_km_p50=np.median(km),
                             error_km_p95=np.quantile(km, .95), n=len(m)))


# --- environment averaged to cells ------------------------------------------------------------------------------------
def block_mean(a, k):
    """Mean over k x k blocks of (..., H, W), NaN left out; H and W are padded to whole blocks."""
    if k == 1:
        return a
    h, w = a.shape[-2:]
    pad = [(0, 0)] * (a.ndim - 2) + [(0, -h % k), (0, -w % k)]
    a = np.pad(a, pad, constant_values=np.nan)
    a = a.reshape(*a.shape[:-2], a.shape[-2] // k, k, a.shape[-1] // k, k)
    ok = np.isfinite(a)
    n = ok.sum((-3, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.where(ok, a, 0).sum((-3, -1), dtype=np.float64) / n, np.nan).astype(np.float32)


def seafloor_at(lat, lon, cells, paths):
    """{column: values} of log10_depth and slope_deg averaged to each cell size; 0 = the pixel itself."""
    import rasterio
    from rasterio.windows import Window
    files = sorted(p for g in paths for p in glob.glob(g))
    out = {f"{v}__{tag(c)}": np.full(len(lat), np.nan, np.float32) for c in cells for v in ("log10_depth", "slope_deg")}
    if not files:
        print(f"WARNING: no elevation file matches {paths}; seafloor columns are left out")
        return {}
    by, bx = np.floor(lat / BLOCK).astype(int), np.floor(lon / BLOCK).astype(int)
    groups = pd.DataFrame(dict(y=by, x=bx)).groupby(["y", "x"]).indices
    for f in files:
        with rasterio.open(f) as ds:
            n = _whole(1 / ds.res[0], f"{f}: pixels per degree")
            b = ds.bounds
            here = (lon >= b.left) & (lon < b.right) & (lat > b.bottom) & (lat <= b.top)
            for (i, j), q in groups.items():
                q = q[here[q]]
                if not len(q):
                    continue
                top, left = (i + 1) * BLOCK, j * BLOCK
                r0, c0 = int(round((b.top - top) * n)), int(round((left - b.left) * n))
                z = ds.read(1, window=Window(c0 - 1, r0 - 1, BLOCK * n + 2, BLOCK * n + 2), boundless=True,
                            fill_value=-32767).astype(np.float32)
                z[z <= -20000] = np.nan
                m = 111195.0 / n
                gy, gx = np.gradient(z)
                rows = top - (np.arange(z.shape[0]) - 0.5) / n
                s = np.rad2deg(np.arctan(np.hypot(gy / m, gx / (m * np.cos(np.deg2rad(rows)))[:, None])))[1:-1, 1:-1]
                z = z[1:-1, 1:-1]
                sea = z < 0
                z, s = np.where(sea, -z, np.nan), np.where(sea, s, np.nan)
                r = np.clip(((top - lat[q]) * n).astype(int), 0, BLOCK * n - 1)
                c = np.clip(((lon[q] - left) * n).astype(int), 0, BLOCK * n - 1)
                for cell in cells:
                    k = 1 if cell == 0 else _whole(cell * n, f"pixels per {cell} degree cell")
                    d = block_mean(z, k)[r // k, c // k]
                    out[f"log10_depth__{tag(cell)}"][q] = np.log10(np.maximum(d, 1))
                    out[f"slope_deg__{tag(cell)}"][q] = block_mean(s, k)[r // k, c // k]
    return out


def scenes_at(lat, lon, times, cells, sc, workers=8):
    from naturenet.environment.scene_stack import SceneStack
    st = SceneStack(sc["scene_index_csv"], sc["env_meta_json"], mode=sc.get("mode", "past_only"),
                    max_age_days=sc.get("max_age_days"), cache_size=1)
    chans = [c for c in sc["channels"] if c in st.channels]
    if len(chans) < len(sc["channels"]):
        print(f"WARNING: channels not in the scenes, dropped: {sorted(set(sc['channels']) - set(chans))}")
    use = [c for c in cells if c >= st.res * 0.999]
    ks = {c: _whole(c / st.res, f"scene cells per {c} degree cell") for c in use}
    for v, what in ((st.lat_max, "lat_max"), (st.lon_min, "lon_min")):
        if abs(v / max(use) - round(v / max(use))) > 1e-6:
            raise SystemExit(f"scene {what} {v} does not start at a {max(use)} degree cell")
    ci, fillv = [st.channels.index(c) for c in chans], st.meta.get("fill_value")
    out = {(ch, c): np.full(len(lat), np.nan, np.float32) for ch in chans for c in use}
    r, c, inside = st.rowcol(lat, lon)
    pick, _ = st.scene_for(times)
    pick = np.where(inside, pick, -1)
    todo = pd.Series(np.arange(len(lat)))[pick >= 0].groupby(pick[pick >= 0]).indices
    sel = np.flatnonzero(pick >= 0)

    def one(j):
        q = sel[todo[j]]
        a = st._read_uncached(j)[ci]
        a = np.where(a == fillv, np.nan, a) if fillv is not None else a
        for cell, k in ks.items():
            v = block_mean(a, k)[:, r[q] // k, c[q] // k]
            for i, ch in enumerate(chans):
                out[ch, cell][q] = v[i]

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    if (pick < 0).any():
        print(f"WARNING: {(pick < 0).mean():.1%} of the end points have no usable scene")
    cols = {f"{ch}__{tag(c)}": v for (ch, c), v in out.items()}
    for ch in sc.get("square") or []:
        cols.update({f"{ch}_sq__{tag(c)}": out[ch, c] ** 2 for c in use if (ch, c) in out})
    return cols


def variation(tab, sizes):
    """Mean variance within a choice set per variable and size, relative to the smallest size of that variable."""
    cols = [c for c in tab.columns if "__c" in c]
    ok = np.isfinite(tab[cols]).all(axis=1)
    v = tab[ok].groupby("stratum_id")[cols].var().mean()
    d = pd.DataFrame(dict(variable=[c.rsplit("__c", 1)[0] for c in cols], cell_deg=[int(c.rsplit("__c", 1)[1]) / 1000 for c in cols],
                          variance=v.to_numpy()))
    d = d[~d["variable"].str.endswith("_sq")].sort_values(["variable", "cell_deg"])
    d["share_of_finest"] = d["variance"] / d.groupby("variable")["variance"].transform("first")
    return d


# --- driver ----------------------------------------------------------------------------------------------------------
def run(cfg, force=False):
    od, cells = cfg["out_dir"], [float(c) for c in cfg["cells_deg"]]
    os.makedirs(od, exist_ok=True)
    rng, n_off = np.random.default_rng(int(cfg.get("seed", 0))), int(cfg.get("n_offsets", 20))

    def missing(p):
        if os.path.exists(p):
            return False
        print(f"WARNING: not found, skipped: {p}")
        return True

    p = os.path.join(od, "steps.csv")
    if force or not os.path.exists(p):
        rows = []
        for name, spec in (cfg.get("steps") or {}).items():
            if not missing(spec.get("choices") or spec["movement_csv"]):
                xy = _steps_of(spec)
                rows.append(step_metrics(*xy, cells, n_off, rng).assign(step=name, n_steps=len(xy[0])))
        if rows:
            t = pd.concat(rows)
            t.to_csv(p, index=False, float_format="%.5f")
            print(t.round(3).to_string(index=False))
    p, e = os.path.join(od, "error.csv"), cfg.get("error")
    if e and (force or not os.path.exists(p)) and not missing(e["augmented_csv"]):
        t = error_metrics(e["augmented_csv"], cells, n_off, rng, int(e.get("max_fixes", 300000)))
        if t is not None:
            t.to_csv(p, index=False, float_format="%.5f")
            print(t.round(3).to_string(index=False))
    n = 0
    for name, path in (cfg.get("tables") or {}).items():
        out, vp = os.path.join(od, f"{name}_cells.parquet"), os.path.join(od, f"{name}_variation.csv")
        if os.path.exists(out) and os.path.exists(vp) and not force:
            print(f"exists: {out}")
            n += 1
            continue
        if missing(path):
            continue
        sc = cfg.get("scenes")
        tc = (sc or {}).get("time_col", "time")
        d = pd.read_csv(path, usecols=["stratum_id", "alt_id", "latitude", "longitude", tc], parse_dates=[tc])
        la, lo = d["latitude"].to_numpy(float), d["longitude"].to_numpy(float)
        cols = {}
        if cfg.get("elevation"):
            cols.update(seafloor_at(la, lo, [0.0, *cells], cfg["elevation"]["paths"]))
        if sc and not missing(sc["scene_index_csv"]):
            cols.update(scenes_at(la, lo, d[tc].to_numpy(), cells, sc, int(cfg.get("workers", 8))))
        if not cols:
            print(f"WARNING: {name}: no environment, nothing written")
            continue
        t = pd.concat([d[["stratum_id", "alt_id"]], pd.DataFrame(cols, index=d.index)], axis=1)
        v = variation(t, cells)
        v.to_csv(vp, index=False, float_format="%.6g")
        t.to_parquet(out + ".tmp", index=False, compression="zstd")
        os.replace(out + ".tmp", out)
        print(f"{name}: {len(t)} end points, {len(cols)} columns -> {out}")
        print(v.pivot(index="variable", columns="cell_deg", values="share_of_finest").round(2).to_string())
        n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    if cfg.get("tables") and not run(cfg, a.force):
        raise SystemExit("STOP: none of the choice tables could be used")


if __name__ == "__main__":
    main()
