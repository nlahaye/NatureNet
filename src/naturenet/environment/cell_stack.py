"""
Scenes averaged to coarse cells, for models that need the whole map at every decision (models.irl.cell_reward).

    python -m naturenet.environment.cell_stack -y <config>.yaml

Config::

    scene_index_csv: ...
    env_meta_json: ...
    factor: 4                        # scene cells per coarse cell side (0.25 deg -> 1 deg)
    min_water: 0.25                  # share of its scene cells a coarse cell needs to be usable
    valid_channel: log10_depth       # finite there = usable (water)
    static: [log10_depth, slope_deg]
    variables: [sst, ...]            # averaged per scene
    squares: [sst]                   # optional: also the square of the cell mean, as <name>_sq
    labels: null                     # or: replace every variable by its mean over a label map before averaging:
      template: ".../cop_env_nes_t{t}...clust.data_*clusters.no_geo.tif"      # one label raster per scene ...
      scale: 1000
      # composites: {scene_map: ..._seascape_scene_map.csv, period_days: 8, max_age_days: 8}   # ... or the last
      #                              composite that was complete on the scene day (only past information)
      fit_every: 10                  # label means come from every 10th scene
      min_cells: 1000
    scenes_from: [steps.parquet]     # tables whose columns t and t_wrong list the scenes needed
    workers: 8
    out: .../cells_ocean.npz

The npz holds ``t`` (T), ``X`` (T, cells, variables), ``static`` (cells, statics), ``names``, ``static_names``, ``lat``,
``lon`` (cell centres), ``water`` (cells), ``shape``. Gaps on water take the value of the nearest cell with data, so every
model sees the same cells; the share filled is reported.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml


def completed_composites(scene_map, dates, period_days, max_age_days):
    """Raster of the last composite that ended before each date. ``dates``: Series t -> day. Returns {t: path}.

    ``scene_map``: csv of environment.seascapes (t, date, composite = first day of the composite, path). None = no
    composite ended within ``max_age_days`` before the date, or its raster is missing."""
    if not os.path.exists(scene_map):
        return {int(t): None for t in dates.index}
    m = pd.read_csv(scene_map)
    m["composite"] = pd.to_datetime(m["composite"], errors="coerce")
    m = m[m["composite"].notna() & m["path"].map(os.path.exists)]
    c = m.drop_duplicates("composite").sort_values("composite")
    start, path = c["composite"].to_numpy("datetime64[ns]"), c["path"].to_numpy()
    out = {}
    for t, d in dates.items():
        last = np.datetime64(pd.Timestamp(d)) - np.timedelta64(int(period_days), "D")
        i = np.searchsorted(start, last, side="right") - 1
        out[int(t)] = path[i] if i >= 0 and last - start[i] <= np.timedelta64(int(max_age_days), "D") else None
    return out


def read_labels(path, scale=1, shape=None):
    """Integer labels, -1 = none. Rasters that stop before the last rows or columns are filled up to ``shape`` with -1."""
    import rasterio
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(path) as r:
            a = r.read(1).astype(np.float64)
    if shape is not None and a.shape != tuple(shape):
        if min(np.array(shape) - a.shape) < 0 or max(np.array(shape) - a.shape) > 64:
            raise ValueError(f"{path} has shape {a.shape}, the grid has {tuple(shape)}")
        a = np.pad(a, [(0, n - m) for n, m in zip(shape, a.shape)], constant_values=-1.0)
    return np.where(np.isfinite(a) & (a >= 0), np.rint(a * float(scale)), -1).astype(np.int64)


def _blocks(a, f):
    ny, nx = a.shape[-2] // f, a.shape[-1] // f
    b = a[..., :ny * f, :nx * f].reshape(a.shape[:-2] + (ny, f, nx, f))
    return np.moveaxis(b, -3, -2).reshape(a.shape[:-2] + (ny * nx, f * f))


def block_mean(a, f):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(_blocks(a, f), axis=-1)


class Labels:
    """Label map per scene and the mean of every variable per label."""

    def __init__(self, spec, index, read, shape):
        self.spec, self.read, self.shape = spec, read, tuple(shape)
        dates = pd.Series(pd.to_datetime(index["date"]).to_numpy(), index=index["t"])
        co = spec.get("composites")
        self.paths = completed_composites(co["scene_map"], dates, co["period_days"], co["max_age_days"]) if co else None
        self.means = None

    def get(self, t):
        if self.paths is not None:
            p = self.paths.get(int(t))
        else:
            hits = glob.glob(self.spec["template"].replace("{t}", str(int(t))))
            p = max(hits, key=os.path.getmtime) if hits else None
        return None if p is None else read_labels(p, self.spec.get("scale", 1), self.shape)

    def fit(self, ts):
        s, n = {}, {}
        for t in ts:
            lab = self.get(t)
            if lab is None:
                continue
            v = self.read(t)
            ok = lab >= 0
            u, i = np.unique(lab[ok], return_inverse=True)
            for k, x in enumerate(v):
                x = x[ok]
                g = np.isfinite(x)
                a, b = np.bincount(i[g], x[g], len(u)), np.bincount(i[g], minlength=len(u))
                for q, l in enumerate(u):
                    s.setdefault(int(l), np.zeros(len(v)))[k] += a[q]
                    n.setdefault(int(l), np.zeros(len(v)))[k] += b[q]
        if not s:
            return False
        keys = np.array(sorted(s))
        S, C = np.array([s[k] for k in keys]), np.array([n[k] for k in keys])
        self.keys = keys
        self.means = np.where(C >= int(self.spec.get("min_cells", 1000)), S / np.maximum(C, 1), np.nan)
        print(f"{len(keys)} labels, {int(np.isfinite(self.means).all(1).sum())} with means of every variable")
        return True

    def apply(self, t, nv):
        lab = self.get(t)
        if lab is None:
            return None
        pos = np.clip(np.searchsorted(self.keys, lab), 0, len(self.keys) - 1)
        ok = (lab >= 0) & (self.keys[pos] == lab)
        return np.moveaxis(np.where(ok[..., None], self.means[pos], np.nan), -1, 0)[:nv]


def fill_nearest(x, near):
    """Fill NaN cells of (cells, variables) from the nearest cell with data; ``near``: cells sorted by distance."""
    for k in range(x.shape[1]):
        bad = np.flatnonzero(~np.isfinite(x[:, k]))
        if len(bad) and len(bad) < len(x):
            c = near[bad]
            hit = np.isfinite(x[:, k])[c]
            first = hit.argmax(1)
            x[bad, k] = np.where(hit.any(1), x[c[np.arange(len(bad)), first], k], np.nanmean(x[:, k]))
    return x


def build(cfg, force=False):
    import zarr
    out = cfg["out"]
    if os.path.exists(out) and not force:
        print(f"exists: {out}")
        return out
    with open(cfg["env_meta_json"]) as f:
        meta = json.load(f)
    g, f, fill = meta["grid"], int(cfg.get("factor", 4)), meta.get("fill_value")
    idx = pd.read_csv(cfg["scene_index_csv"])
    path, ch = idx.set_index("t")["path"], list(meta["channels"])
    need = set()
    for p in cfg["scenes_from"]:
        d = pd.read_parquet(p)
        for c in ("t", "t_wrong"):
            if c in d:
                need |= set(d[c].dropna().astype(int))
    ts = sorted(t for t in need if t >= 0 and t in path.index and os.path.exists(path[t]))
    if not ts:
        raise SystemExit("STOP: none of the scenes needed exists")
    V, S, sq = list(cfg["variables"]), list(cfg.get("static") or []), list(cfg.get("squares") or [])

    def read(t, names=V):
        a = np.asarray(zarr.open_array(path[t], mode="r")[...], np.float32)[[ch.index(c) for c in names]]
        return a if fill is None else np.where(a == fill, np.nan, a)

    ny, nx = g["shape"][0] // f, g["shape"][1] // f
    st = read(ts[0], S + [cfg["valid_channel"]])
    water = np.isfinite(_blocks(st[-1], f)).mean(-1) >= float(cfg.get("min_water", 0.25))
    res = float(g["res_deg"]) * f
    lat = np.repeat(g["lat_bounds"][1] - res * (np.arange(ny) + .5), nx)
    lon = np.tile(g["lon_bounds"][0] + res * (np.arange(nx) + .5), ny)
    w = np.flatnonzero(water)
    k = np.cos(np.deg2rad(lat[w]))
    d2 = (lat[w][:, None] - lat[w][None]) ** 2 + ((lon[w][:, None] - lon[w][None]) * k[:, None]) ** 2
    near = np.argsort(d2, axis=1)[:, 1:]
    lab = None
    if cfg.get("labels"):
        lab = Labels(cfg["labels"], idx[idx["t"].isin(ts)], read, g["shape"])
        if not lab.fit(ts[::int(cfg["labels"].get("fit_every", 10))]):
            print("WARNING: no label raster found; nothing written")
            return None
    X = np.full((len(ts), ny * nx, len(V) + len(sq)), np.nan, np.float32)

    def one(i):
        v = read(ts[i]) if lab is None else lab.apply(ts[i], len(V))
        if v is None:
            return 1.0
        x = block_mean(v, f).T[w]
        gap = float((~np.isfinite(x)).mean())
        x = fill_nearest(x, near)
        X[i, w] = np.concatenate([x, x[:, [V.index(c) for c in sq]] ** 2], 1)
        return gap

    with ThreadPoolExecutor(int(cfg.get("workers", 8))) as ex:
        gaps = np.array(list(ex.map(one, range(len(ts)))))
    has = np.isfinite(X[:, w]).all((1, 2))
    print(f"{len(ts)} scenes, {len(w)} of {ny * nx} cells usable; {gaps[has].mean() if has.any() else 1:.1%} of the values "
          f"filled from the nearest cell; {(~has).sum()} scenes without a complete map left out")
    if not has.any():
        print("WARNING: no complete map; nothing written")
        return None
    sx = np.full((ny * nx, len(S)), np.nan, np.float32)
    if S:
        sx[w] = fill_nearest(block_mean(st[:-1], f).T[w], near)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out + ".tmp.npz", t=np.array(ts)[has], X=X[has], static=sx, names=np.array(V + [c + "_sq" for c in sq]),
                        static_names=np.array(S), lat=lat, lon=lon, water=water, shape=np.array([ny, nx]), res=res,
                        lat_max=g["lat_bounds"][1], lon_min=g["lon_bounds"][0])
    os.replace(out + ".tmp.npz", out)
    print(f"-> {out}")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-y", "--yaml", required=True)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    with open(a.yaml) as f:
        build(yaml.safe_load(f), a.force)


if __name__ == "__main__":
    main()
