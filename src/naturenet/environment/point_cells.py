"""
SIT-FUSE continuous features on coarse map cells: the encoder output, its inputs and the cluster probabilities averaged per
cell and scene, in the layout of cell_stack, so the models on map cells (destination_reward views) can use them.

    python -m naturenet.environment.point_cells points -y <config>.yaml      # scene pixels to export
    cd SIT_FUSE/src/sit_fuse && python -m sit_fuse.inference.export_point_features -y <model>.yaml -c <export>.yaml
    python -m naturenet.environment.point_cells cells  -y <config>.yaml      # their mean per cell -> npz

The full maps of the encoder are never written: only ``pixels`` x ``pixels`` scene pixels per coarse cell (evenly spread
inside it) for the scenes the steps need (columns t and t_wrong). The geometry (cells, water, static features) is taken from
an existing cell_stack file, so every model sees the same cells.

Config::

    geometry: .../cells_ocean.npz          # cell_stack output on the same scene grid
    factor: 4                              # scene pixels per coarse cell side, as in that file
    pixels: 2                              # per side and cell: 1 = the centre pixel, 2 = 4 pixels, up to factor
    scenes_from: [.../steps.parquet]       # columns t and t_wrong list the scenes needed
    max_points: 60000000                   # STOP above this (the export writes one row per point)
    points: .../cells_points.parquet
    features: [.../cells_features.parquet]  # export_point_features output(s) for the points table
    columns: ["emb_*", "head_*", "raww_*", state_prob]     # what to average (patterns)
    remove_features: true                  # delete the exported points once the cells are written (disk)
    out: .../cells_sitfuse.npz

The npz holds ``t``, ``X`` (T, cells, columns), ``names`` and the geometry of the ``geometry`` file. Water cells without a
point that has features take the value of the nearest cell with data (share reported); scenes without any are left out.
The exported points are read in batches and summed per scene and cell, so memory is that of the npz.
"""
from __future__ import annotations

import argparse
import fnmatch
import os

import numpy as np
import pandas as pd
import yaml

KEY = ["t", "row", "col"]


def needed_scenes(cfg, have):
    need = set()
    for p in cfg["scenes_from"]:
        if not os.path.exists(p):
            print(f"WARNING: {p} missing; its scenes are left out")
            continue
        d = pd.read_parquet(p, columns=None)
        for c in ("t", "t_wrong"):
            if c in d:
                need |= set(d[c].dropna().astype(int))
    return sorted(t for t in need if t >= 0 and t in have)


def points(cfg, force=False):
    out = cfg["points"]
    if os.path.exists(out) and not force:
        print(f"exists: {out}")
        return out
    g = dict(np.load(cfg["geometry"], allow_pickle=False))
    ny, nx = (int(x) for x in g["shape"])
    f, p = int(cfg.get("factor", 4)), int(cfg.get("pixels", 2))
    if not 1 <= p <= f:
        raise SystemExit(f"STOP: pixels must be between 1 and factor ({f})")
    ts = needed_scenes(cfg, set(int(x) for x in g["t"]))
    if not ts:
        raise SystemExit("STOP: none of the scenes needed is in the geometry file")
    w = np.flatnonzero(g["water"])
    off = np.floor((np.arange(p) + 0.5) * f / p).astype(int)
    dr, dc = np.meshgrid(off, off, indexing="ij")
    r = (w // nx)[:, None] * f + dr.ravel()[None]
    c = (w % nx)[:, None] * f + dc.ravel()[None]
    n = len(ts) * r.size
    print(f"{len(ts)} scenes x {len(w)} water cells x {p * p} pixels = {n} points")
    if n > int(cfg.get("max_points", 60_000_000)):
        raise SystemExit(f"STOP: {n} points is more than max_points; lower pixels or raise max_points")
    cell = np.repeat(w, p * p)
    d = pd.DataFrame(dict(t=np.repeat(np.array(ts, np.int32), r.size), row=np.tile(r.ravel(), len(ts)).astype(np.int32),
                          col=np.tile(c.ravel(), len(ts)).astype(np.int32), cell=np.tile(cell, len(ts)).astype(np.int32)))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    d.to_parquet(out + ".tmp", index=False, compression="zstd")
    os.replace(out + ".tmp", out)
    print(f"-> {out}")
    return out


def nearest(lat, lon, w):
    k = np.cos(np.deg2rad(lat[w]))
    d2 = (lat[w][:, None] - lat[w][None]) ** 2 + ((lon[w][:, None] - lon[w][None]) * k[:, None]) ** 2
    return np.argsort(d2, axis=1)[:, 1:]


def cells(cfg, force=False):
    from .cell_stack import fill_nearest
    out = cfg["out"]
    if os.path.exists(out) and not force:
        print(f"exists: {out}")
        return out
    feats = [p for p in cfg["features"] if os.path.exists(p)]
    if not feats:
        raise SystemExit(f"STOP: no exported features yet: {cfg['features']}")
    if len(feats) < len(cfg["features"]):
        print(f"WARNING: missing, left out: {sorted(set(cfg['features']) - set(feats))}")
    import pyarrow.parquet as pq
    names = []
    for p in feats:
        for c in pq.read_schema(p).names:
            if c not in KEY and c not in names and any(fnmatch.fnmatchcase(c, x) for x in cfg.get("columns") or ["emb_*"]):
                names.append(c)
    if not names:
        raise SystemExit(f"STOP: none of the columns {cfg.get('columns')} is in {feats}")
    g = dict(np.load(cfg["geometry"], allow_pickle=False))
    nx, f = int(g["shape"][1]), int(cfg.get("factor", 4))
    w = np.flatnonzero(g["water"])
    ts = np.array(sorted(pd.read_parquet(cfg["points"], columns=["t"])["t"].unique()))
    S = np.zeros((len(ts), len(g["water"]), len(names)), np.float64)
    N = np.zeros_like(S)
    for p in feats:                                           # in batches: the exported points do not fit in memory at once
        cols = [c for c in names if c in pq.read_schema(p).names]
        j = [names.index(c) for c in cols]
        for b in pq.ParquetFile(p).iter_batches(batch_size=1_000_000, columns=KEY + cols):
            q = b.to_pandas()
            ti = pd.Index(ts).get_indexer(q["t"].to_numpy())
            ce = (q["row"].to_numpy() // f) * nx + q["col"].to_numpy() // f
            v = q[cols].to_numpy(np.float64)
            k = (ti >= 0) & (ce >= 0) & (ce < S.shape[1])
            v, ti, ce = v[k], ti[k], ce[k]
            good = np.isfinite(v)
            flat, size = ti * S.shape[1] + ce, S.shape[0] * S.shape[1]
            for a, jj in enumerate(j):
                u = good[:, a]
                S[:, :, jj] += np.bincount(flat[u], v[u, a], size).reshape(S.shape[:2])
                N[:, :, jj] += np.bincount(flat[u], None, size).reshape(S.shape[:2])
    X = np.where(N > 0, S / np.maximum(N, 1), np.nan).astype(np.float32)
    del S, N
    has = np.isfinite(X[:, w]).any((1, 2))
    if not has.any():
        raise SystemExit("STOP: no point with features in a water cell")
    ts, X = ts[has], X[has]
    near, gaps = nearest(g["lat"], g["lon"], w), []
    for i in range(len(ts)):
        x = X[i, w]
        gaps.append(float((~np.isfinite(x)).mean()))
        X[i, w] = fill_nearest(x, near)
    print(f"{len(ts)} scenes, {len(names)} columns; {np.mean(gaps):.1%} of the water cell values filled from the nearest cell")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    keep = {k: g[k] for k in ("static", "static_names", "lat", "lon", "water", "shape", "res", "lat_max", "lon_min")}
    np.savez_compressed(out + ".tmp.npz", t=ts, X=X, names=np.array(names), **keep)
    os.replace(out + ".tmp.npz", out)
    print(f"-> {out}")
    if cfg.get("remove_features"):
        for p in feats:
            os.remove(p)
            print(f"removed {p}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["points", "cells"])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    (points if a.stage == "points" else cells)(cfg, a.force)


if __name__ == "__main__":
    main()
