"""
Forest, seismic-line and snow columns for ring choice tables on map cells.

    python -m naturenet.models.ssf.layer_features -y <config> --area               # study area for the downloads
    python -m naturenet.models.ssf.layer_features -y <config> --maps cover_2004    # one map set -> values per cell
    python -m naturenet.models.ssf.layer_features -y <config> --group forest       # columns next to every choice table
    python -m naturenet.models.ssf.layer_features -y <config> --group seismic
    python -m naturenet.models.ssf.layer_features -y <config> --group snow
    python -m naturenet.models.ssf.layer_features -y <config> --group paths      # lines along the straight path of each step (line_paths)

``--group`` writes ``layers_<group>.parquet`` (keys stratum_id, alt_id) and ``layers_<group>.json`` beside each table in
``manifests``. ``map_swirl`` reads them with ``own_join``. The choice tables themselves are not changed.

forest   mean over the map cell of the 30 m pixels in it, from the newest map of a year BEFORE the year of the step. ``fo_*``
         are the columns; ``fx_*`` are the same maps read ``placebo_rows`` cells to the north: as smooth as the real ones,
         but not what the animal is in. They should add nothing.
seismic  ``sl_cell_km`` log(1 + km of line per km2) in the cell, ``sl_near_km`` the same within about 1 km, ``sl_dist_log``
         log distance (km) to the nearest cell with a line. Lines have no reliable cutting date: this is a snapshot.
snow     ``sn_log`` log(1 + mm snow water) of the cell on the day before the step, ``sn_here`` that of the current cell.

Config::

    manifests: [.../canada_wolves_c250k400_rings_reward/canada_wolves_issf_manifest.json, ...]
    environment: {env_meta_json: ...}              # the map grid of the tables
    out_dir: .../layers
    area: {margin_deg: 0.15, tile_deg: 0.25}
    forest:
      placebo_rows: 40
      maps:                                        # one entry per kind of map
        cover: {years: [1999, 2015], files: {conifer: ".../cog_SCANFI_treed_coniferous_{year}_*_crop.tif"}, spread: [conifer]}
        height: {epochs: [1995, 2000, 2005], files: {height: ".../SCANFI_att_height_{year}_*_crop.tif"}}
      delete_maps: true                            # delete the downloaded rasters once their cell values are stored
    seismic: {dir: ..., sources: {alberta: [-120.1, 48.9, -109.9, 60.1]}, near_km: 1, max_km: 20, date_field: FEATURE_TYPE_DATE}
    snow: {files: ".../DAYMET*swe*.tif", max_age_days: 5}
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import re

import numpy as np
import pandas as pd
import yaml

KM = 111.195                                       # km per degree of latitude
COLS = ["stratum_id", "alt_id", "row", "col", "time_start", "lat_start", "lon_start"]


def grid_of(cfg):
    with open(cfg["environment"]["env_meta_json"]) as f:
        g = json.load(f)["grid"]
    return dict(lon_min=g["lon_bounds"][0], lat_max=g["lat_bounds"][1], res=float(g["res_deg"]), ny=g["shape"][0], nx=g["shape"][1])


def centres(cell, g):
    return (g["lat_max"] - (cell // g["nx"] + 0.5) * g["res"], g["lon_min"] + (cell % g["nx"] + 0.5) * g["res"])


def tables(cfg):
    """(folder, table) of every manifest that exists; ``cell`` = row * nx + col, -1 outside the mapped area."""
    g, n = grid_of(cfg), 0
    for p in cfg["manifests"]:
        if not os.path.exists(p):
            print(f"WARNING: no choice table {p}; skipped")
            continue
        with open(p) as f:
            t = pd.read_parquet(json.load(f)["choices"], columns=COLS)
        t["cell"] = np.where((t["row"] >= 0) & (t["col"] >= 0), t["row"].to_numpy(np.int64) * g["nx"] + t["col"], -1)
        t["time_start"] = pd.to_datetime(t["time_start"], utc=True).dt.tz_convert(None)
        n += 1
        yield os.path.dirname(p), t
    if not n:
        raise SystemExit("no choice table found; run plans 14 and 16 first")


def store(df, path, info=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)
    if info is not None:
        with open(os.path.splitext(path)[0] + ".json", "w") as f:
            json.dump(info, f, indent=1, default=float)


def write_group(folder, t, new, name, info):
    d = pd.concat([t[["stratum_id", "alt_id"]], pd.DataFrame(new, index=t.index).astype(np.float32)], axis=1)
    miss = {c: float(d[c].isna().mean()) for c in new}
    store(d, os.path.join(folder, f"layers_{name}.parquet"), dict(info, n_steps=int(t["stratum_id"].nunique()), missing_share=miss,
                                                                 mean={c: float(d[c].mean()) for c in new}))
    print(f"{os.path.basename(folder)}: {name}, missing share {json.dumps({k: round(v, 4) for k, v in miss.items()})}")
    if max(miss.values()) > 0.2:
        print(f"WARNING: {name}: more than 20 % missing in {os.path.basename(folder)}; such cells count as average in the fits")


# --- area ---------------------------------------------------------------------------------------------------------------

def area(cfg):
    o, g = cfg.get("area") or {}, grid_of(cfg)
    m, d = float(o.get("margin_deg", 0.15)), float(o.get("tile_deg", 0.25))
    cell = np.unique(np.concatenate([t["cell"].unique() for _, t in tables(cfg)]))
    lat, lon = centres(cell[cell >= 0], g)
    box = [float(np.floor((lon.min() - m) * 20) / 20), float(np.floor((lat.min() - m) * 20) / 20),
           float(np.ceil((lon.max() + m) * 20) / 20), float(np.ceil((lat.max() + m) * 20) / 20)]
    k = set()
    for a in (-m, 0, m):                                                  # tiles that hold a cell or lie within the margin
        for b in (-m, 0, m):
            k |= set(map(tuple, np.unique(np.c_[np.floor((lon + a) / d), np.floor((lat + b) / d)].astype(int), axis=0)))
    out = dict(bbox=[round(x, 4) for x in box], tile_deg=d, tiles=[[i * d, j * d, (i + 1) * d, (j + 1) * d] for i, j in sorted(k)], n_cells=len(lat))
    os.makedirs(cfg["out_dir"], exist_ok=True)
    p = os.path.join(cfg["out_dir"], "area.json")
    with open(p + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(p + ".tmp", p)
    print(f"{p}: bbox {out['bbox']}, {len(out['tiles'])} tiles, {len(lat)} cells")
    return out


# --- forest -------------------------------------------------------------------------------------------------------------

def map_years(m):
    return sorted(m["epochs"]) if m.get("epochs") else list(range(m["years"][0], m["years"][1] + 1))


def map_for(years, step_year):
    """Newest map year before the year of the step (0 = none)."""
    y = np.asarray(years)
    i = np.searchsorted(y, np.asarray(step_year), side="left") - 1
    return np.where(i >= 0, y[np.clip(i, 0, None)], 0)


def shifted(cell, g, rows):
    s = cell - rows * g["nx"]
    return np.where((cell >= 0) & (s >= 0), s, -1)


def pixels_in_cells(path, cell, g, block=1500, n=(10, 7)):
    """(mean, sd, share of valid) per map cell from the pixels on an ``n`` (rows, columns) lattice of points inside it."""
    import rasterio
    from rasterio.windows import Window
    from pyproj import Transformer
    lat, lon = centres(cell, g)
    mean, sd, ok = (np.full(len(cell), np.nan, np.float32) for _ in range(3))
    with rasterio.open(path) as ds:
        tr = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
        inv = ~ds.transform
        # straight lines inside a cell of 250 m: centre and the shift per half cell to the east and to the south
        h = g["res"] / 2
        p0, pe, ps = (np.stack(inv * tr.transform(a, b)) for a, b in ((lon, lat), (lon + h, lat), (lon, lat - h)))
        u, v = (np.arange(n[1]) + 0.5) / n[1] * 2 - 1, (np.arange(n[0]) + 0.5) / n[0] * 2 - 1
        ug, vg = (a.ravel() for a in np.meshgrid(u, v))
        inside = (p0[0] >= 0) & (p0[0] < ds.width) & (p0[1] >= 0) & (p0[1] < ds.height)
        q = np.flatnonzero(inside)
        by = pd.DataFrame(dict(r=p0[1][q] // block, c=p0[0][q] // block)).groupby(["r", "c"]).indices
        for k in by.values():
            i = q[k]
            x, y = ((p0[a][i, None] + (pe - p0)[a][i, None] * ug + (ps - p0)[a][i, None] * vg) for a in (0, 1))
            x, y = np.floor(x).astype(int), np.floor(y).astype(int)
            c0, r0 = max(x.min(), 0), max(y.min(), 0)
            c1, r1 = min(x.max() + 1, ds.width), min(y.max() + 1, ds.height)
            z = ds.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(np.float32)
            if ds.nodata is not None:
                z[z == ds.nodata] = np.nan
            good = (x >= c0) & (x < c1) & (y >= r0) & (y < r1)
            w = np.where(good, z[np.clip(y, r0, r1 - 1) - r0, np.clip(x, c0, c1 - 1) - c0], np.nan)
            f = np.isfinite(w)
            cnt = f.sum(1)
            w = np.where(f, w, 0).astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                a = w.sum(1) / cnt
                s = np.sqrt(np.maximum((w ** 2).sum(1) / cnt - a ** 2, 0))
            half = cnt >= len(ug) / 2
            mean[i], sd[i], ok[i] = np.where(half, a, np.nan), np.where(half, s, np.nan), cnt / len(ug)
    return mean, sd, ok


def find_map(pattern, year):
    f = sorted(p for p in glob.glob(pattern.replace("{year}", str(year))) if not p.endswith(".part"))
    return f[-1] if f else None


def forest_maps(cfg, kind, year, only_unused=False):
    """Cell values of one map set for the steps that use it, then (``delete_maps``) remove the rasters.

    ``only_unused``: store the empty table when no step uses the map, so that it is not downloaded; else do nothing."""
    fo, g = cfg["forest"], grid_of(cfg)
    m, need = fo["maps"][kind], []
    out = os.path.join(cfg["out_dir"], "forest", f"{kind}_{year}.parquet")
    if os.path.exists(out):
        print(f"exists: {out}")
        return
    for _, t in tables(cfg):
        c = t["cell"].to_numpy()[map_for(map_years(m), t["time_start"].dt.year) == year]
        c = np.unique(c[c >= 0])
        need += [c, shifted(c, g, int(fo.get("placebo_rows", 40)))]
    cell = np.unique(np.concatenate(need))
    cell = cell[cell >= 0]
    if only_unused and len(cell):
        return
    paths = {k: find_map(p, year) for k, p in m["files"].items()}
    lost = [k for k, p in paths.items() if p is None]
    if lost and len(cell):
        raise SystemExit(f"{kind} {year}: no file for {lost}; run the download again")
    new = dict(cell=cell)
    for k, p in paths.items():
        if len(cell):
            a, s, _ = pixels_in_cells(p, cell, g)
            new[k] = a
            if k in (m.get("spread") or []):
                new[f"{k}_sd"] = s
    d = pd.DataFrame(new)
    store(d, out)
    print(f"{out}: {len(d)} cells" + (f", missing {d.isna().mean().round(4).to_dict()}" if len(d) else " (no step needs this map)"))
    if fo.get("delete_maps"):
        for p in paths.values():
            if p:
                os.remove(p)
        print("downloaded rasters deleted; the cell values are kept")


def forest_group(cfg):
    fo, g = cfg["forest"], grid_of(cfg)
    for folder, t in tables(cfg):
        cell, yr, new, used = t["cell"].to_numpy(), t["time_start"].dt.year.to_numpy(), {}, {}
        other = shifted(cell, g, int(fo.get("placebo_rows", 40)))
        for kind, m in fo["maps"].items():
            names = [n for k in m["files"] for n in ([k, f"{k}_sd"] if k in (m.get("spread") or []) else [k])]
            for n in names:
                new[f"fo_{n}"], new[f"fx_{n}"] = (np.full(len(t), np.nan, np.float32) for _ in range(2))
            pick = map_for(map_years(m), yr)
            for y in np.unique(pick[pick > 0]):
                p = os.path.join(cfg["out_dir"], "forest", f"{kind}_{y}.parquet")
                if not os.path.exists(p):
                    print(f"WARNING: {p} not found; its steps have no {kind} values")
                    continue
                d, q = pd.read_parquet(p).set_index("cell"), np.flatnonzero(pick == y)
                for pre, c in (("fo_", cell[q]), ("fx_", other[q])):
                    v = d.reindex(c)
                    for n in names:
                        if n in v:
                            new[pre + n][q] = v[n].to_numpy()
                used[f"{kind}_{y}"] = int(t["stratum_id"].to_numpy()[q].size)
        write_group(folder, t, new, "forest", dict(rows_per_map=used, future_information="none by map year; the maps are smoothed over years"))


# --- seismic lines ------------------------------------------------------------------------------------------------------

def read_lines(cfg, detail=False):
    """(lon, lat, km) of short pieces of every line once, the tiles that were downloaded, and the line length per year.
    ``detail``: three more columns per piece, its east and north direction (unit vector) and the year in ``date_field`` (0 = none)."""
    o = cfg["seismic"]
    xs, seen, tiles, dates, dup = [], set(), {}, {}, 0
    for sid in o["sources"]:
        for p in sorted(glob.glob(os.path.join(o["dir"], sid, "tile_*.json.gz"))):
            with gzip.open(p, "rt") as f:
                d = json.load(f)
            tiles.setdefault(sid, []).append(d["tile"])
            for oid, prop, parts in d["features"]:
                if (sid, oid) in seen:
                    dup += 1
                    continue
                seen.add((sid, oid))
                km = 0.0
                y = str((prop or {}).get(o.get("date_field")) or "")[:4]
                y = int(y) if y.isdigit() and int(y) > 1900 else 0
                for xy in parts:
                    a = np.asarray(xy, float)
                    if len(a) < 2:
                        continue
                    b, e = a[:-1], a[1:]
                    s = np.hypot((e[:, 0] - b[:, 0]) * KM * np.cos(np.deg2rad(b[:, 1])), (e[:, 1] - b[:, 1]) * KM)
                    n = np.maximum(1, np.ceil(s / 0.025).astype(int))
                    j = np.repeat(np.arange(len(s)), n)
                    w = (np.arange(len(j)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[j]
                    piece = np.c_[b[j] + (e - b)[j] * w[:, None], s[j] / n[j]]
                    if detail:
                        dx, dy = (e[:, 0] - b[:, 0]) * KM * np.cos(np.deg2rad(b[:, 1])), (e[:, 1] - b[:, 1]) * KM
                        piece = np.c_[piece, (dx / np.maximum(s, 1e-9))[j], (dy / np.maximum(s, 1e-9))[j], np.full(len(j), y)]
                    xs.append(piece)
                    km += float(s.sum())
                dates[y] = dates.get(y, 0.0) + km
    return (np.concatenate(xs) if xs else np.zeros((0, 6 if detail else 3))), tiles, dates, dict(n_lines=len(seen), n_repeated=dup)


def inside_boxes(lon, lat, boxes, deg):
    k = {(int(round(b[0] / deg)), int(round(b[1] / deg))) for b in boxes}
    u, back = np.unique(np.c_[np.floor(lon / deg), np.floor(lat / deg)].astype(int), axis=0, return_inverse=True)
    return np.array([tuple(x) in k for x in u], bool)[back.ravel()]


def unit(lat, lon):
    a, o = np.deg2rad(lat), np.deg2rad(lon)
    return np.c_[np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)] * 6371.0


def seismic_group(cfg):
    from scipy.ndimage import uniform_filter
    from scipy.spatial import cKDTree
    o, g = cfg["seismic"], grid_of(cfg)
    x, tiles, dates, info = read_lines(cfg)
    if not tiles:
        raise SystemExit(f"no line tiles in {o['dir']}; run the download first")
    with open(os.path.join(cfg["out_dir"], "area.json")) as f:
        ar = json.load(f)
    r, c = np.floor((g["lat_max"] - x[:, 1]) / g["res"]).astype(int), np.floor((x[:, 0] - g["lon_min"]) / g["res"]).astype(int)
    k = (r >= 0) & (r < g["ny"]) & (c >= 0) & (c < g["nx"])
    km = np.zeros((g["ny"], g["nx"]), np.float32)
    np.add.at(km, (r[k], c[k]), x[k, 2])
    lat = g["lat_max"] - (np.arange(g["ny"]) + 0.5) * g["res"]
    cell_km2 = (g["res"] * KM) ** 2 * np.cos(np.deg2rad(lat))
    rad = float(o.get("near_km", 1)) / (g["res"] * KM)
    size = (2 * int(round(rad)) + 1, 2 * int(round(rad / np.cos(np.deg2rad(lat.mean())))) + 1)
    near = uniform_filter(km, size, mode="constant") / cell_km2[:, None]
    dens = km / cell_km2[:, None]
    lr, lc = np.nonzero(km > 0)
    tree = cKDTree(unit(lat[lr], g["lon_min"] + (lc + 0.5) * g["res"])) if len(lr) else None
    total = sum(dates.values()) or 1.0
    info.update(km_total=float(total), share_without_year=dates.get(0, 0.0) / total,
                share_dated_after={y: sum(v for k, v in dates.items() if k > y) / total for y in (2000, 2005, 2010, 2015)},
                tiles={s: len(v) for s, v in tiles.items()}, future_information="snapshot: lines cut after the step cannot be told apart")
    for folder, t in tables(cfg):
        u, back = np.unique(t["cell"].to_numpy(), return_inverse=True)
        la, lo = centres(u, g)
        ok = u >= 0
        for sid, box in o["sources"].items():                            # every tile that was asked for must have arrived
            asked = (lo >= box[0]) & (lo < box[2]) & (la >= box[1]) & (la < box[3])
            ok &= ~asked | inside_boxes(lo, la, tiles.get(sid, []), ar["tile_deg"])
        q = np.clip(u, 0, None)
        dist = np.full(len(u), float(o.get("max_km", 20)))
        if tree is not None:
            dist = np.minimum(tree.query(unit(la, lo))[0], dist)
        v = np.c_[np.log1p(dens.ravel()[q]), np.log1p(np.maximum(near.ravel()[q], 0)), np.log(dist + 0.1)]
        v[~ok] = np.nan
        first = (t["alt_id"] == 0).to_numpy()
        write_group(folder, t, dict(zip(("sl_cell_km", "sl_near_km", "sl_dist_log"), v[back].T)), "seismic",
                    dict(info, share_of_steps_within_1km=float((v[back][first, 2] < np.log(1.1)).mean())))


# --- snow ---------------------------------------------------------------------------------------------------------------

def snow_files(pattern):
    out = {}
    for p in glob.glob(pattern, recursive=True):
        m = re.search(r"doy(\d{4})(\d{3})", os.path.basename(p))
        if m:
            out[np.datetime64(f"{m[1]}-01-01") + np.timedelta64(int(m[2]) - 1, "D")] = p
    d = np.array(sorted(out), "datetime64[D]")
    return d, [out[k] for k in d]


def snow_group(cfg):
    import rasterio
    from pyproj import Transformer
    o, g = cfg["snow"], grid_of(cfg)
    days, paths = snow_files(o["files"])
    if not len(days):
        raise SystemExit(f"no snow files match {o['files']}; run the download first")
    tabs = [(f, t) for f, t in tables(cfg)]
    vals, picks = [np.full((len(t), 2), np.nan, np.float32) for _, t in tabs], []
    for _, t in tabs:
        want = t["time_start"].to_numpy("datetime64[D]") - np.timedelta64(1, "D")
        i = np.searchsorted(days, want, side="right") - 1
        age = (want - days[np.clip(i, 0, None)]).astype(int)
        picks.append(np.where((i >= 0) & (age <= int(o.get("max_age_days", 5))), i, -1))
    where = [pd.Series(np.arange(len(p))).groupby(p).indices for p in picks]
    pts = [np.c_[centres(t["cell"].to_numpy(), g)] for _, t in tabs]
    for i in sorted({k for w in where for k in w if k >= 0}):
        try:
            with rasterio.open(paths[i]) as ds:
                z = ds.read(1).astype(np.float32)
                z[(z < 0) | (z == (ds.nodata if ds.nodata is not None else -9999))] = np.nan
                inv, geo = ~ds.transform, ds.crs is None or ds.crs.is_geographic
                tr = None if geo else Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
        except rasterio.errors.RasterioError as ex:
            print(f"WARNING: {paths[i]}: {ex}")
            continue
        for k, (_, t) in enumerate(tabs):
            q = where[k].get(i)
            if q is None:
                continue
            for j, (la, lo) in enumerate(((pts[k][q, 0], pts[k][q, 1]), (t["lat_start"].to_numpy()[q], t["lon_start"].to_numpy()[q]))):
                x, y = inv * ((lo, la) if tr is None else tr.transform(lo, la))
                x, y = np.floor(x).astype(int), np.floor(y).astype(int)
                f = (x >= 0) & (x < z.shape[1]) & (y >= 0) & (y < z.shape[0])
                vals[k][q[f], j] = z[y[f], x[f]]
    for k, (folder, t) in enumerate(tabs):
        vals[k][t["cell"].to_numpy() < 0, 0] = np.nan
        v = np.log1p(vals[k])
        s = pd.Series(v[:, 0]).groupby(t["stratum_id"].to_numpy()).std()
        write_group(folder, t, dict(sn_log=v[:, 0], sn_here=v[:, 1]), "snow",
                    dict(n_days=len(days), first_day=str(days[0]), last_day=str(days[-1]), future_information="none: the day before the step",
                         sd_within_step=float(s.mean()), sd_overall=float(np.nanstd(v[:, 0])),
                         share_of_steps_with_snow=float(np.nanmean(vals[k][(t["alt_id"] == 0).to_numpy(), 1] > 5))))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--area", action="store_true")
    ap.add_argument("--maps", action="append", default=[], help="<kind>_<year>, e.g. cover_2004")
    ap.add_argument("--unused", action="store_true", help="store empty tables for the forest maps no step uses; run before downloading")
    ap.add_argument("--group", action="append", default=[], choices=["forest", "seismic", "snow", "paths"])
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    if a.area:
        area(cfg)
    if a.unused:
        for kind, m in cfg["forest"]["maps"].items():
            for y in map_years(m):
                forest_maps(cfg, kind, y, only_unused=True)
    for m in a.maps:
        kind, y = m.rsplit("_", 1)
        forest_maps(cfg, kind, int(y))
    for n in a.group:
        if n == "paths":
            from naturenet.models.ssf.line_paths import path_group
            path_group(cfg)
        else:
            dict(forest=forest_group, seismic=seismic_group, snow=snow_group)[n](cfg)


if __name__ == "__main__":
    main()
