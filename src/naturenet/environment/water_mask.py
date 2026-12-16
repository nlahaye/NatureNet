"""
Water-mask GeoTIFF for a study domain (uint8, 1 = water, 0 = land, 255 = no data, EPSG:4326), in the convention of
cmems_env `mask:` (water_value: 1) and the land re-jitter (naturenet.environment.jitter_bad_points.WaterMask).

    python -m naturenet.environment.water_mask -y config/environment/water_mask_nepac.yaml

Config::

    out: /data/nlahaye/remoteSensing/marine/watermask_nepac_gebco2026.tif
    bbox: [-180.0, -115.0, 15.0, 62.0]     # lon_min, lon_max, lat_min, lat_max
    res_deg: 0.008333333333333333          # 30 arc-sec (~0.9 km); GEBCO native is 1/240 deg
    source: gebco                          # gebco | cmems_static
    gebco_tiles: [/data/.../gebco_2026_n90.0_s0.0_w-180.0_e-90.0.tif]   # globs allowed (eo-data-pull gebco config)
    max_elevation_m: 0.0                   # water where cell-mean elevation < this
    cmems_static: {dataset_id: cmems_mod_glo_phy_my_0.083deg_static, variable: deptho}   # source: cmems_static

GEBCO ice-surface elevation treats floating ice shelves as land (correct for seal positions). The CMEMS static
fallback (1/12 deg) is fine for cmems_env scenes but too coarse for land re-jitter near coasts. Skipped when `out`
exists (``--force`` to rebuild); missing tiles warn and the job writes nothing (so the launcher retries it).
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np

from naturenet.config_io import read_yaml


def _grid(bbox, res):
    x0, x1, y0, y1 = (float(v) for v in bbox)
    nx, ny = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    return x0, y1, nx, ny


def _write(out, arr, bbox, res):
    import rasterio
    from rasterio.transform import from_origin
    x0, y1, nx, ny = _grid(bbox, res)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp.tif"
    with rasterio.open(tmp, "w", driver="GTiff", height=ny, width=nx, count=1, dtype="uint8", crs="EPSG:4326",
                       transform=from_origin(x0, y1, res, res), nodata=255, compress="deflate", tiled=True) as dst:
        dst.write(arr.astype(np.uint8), 1)
    os.replace(tmp, out)


def from_gebco(tiles, bbox, res, max_elev=0.0):
    """Cell-mean elevation from GEBCO tiles (average resampling) -> water / land / no data."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    x0, y1, nx, ny = _grid(bbox, res)
    elev = np.full((ny, nx), np.nan, dtype=np.float32)
    for t in tiles:
        with rasterio.open(t) as src:
            b = src.bounds
            ox0, ox1 = max(x0, b.left), min(x0 + nx * res, b.right)
            oy0, oy1 = max(y1 - ny * res, b.bottom), min(y1, b.top)
            if ox1 <= ox0 or oy1 <= oy0:
                continue
            j0, j1 = int(round((ox0 - x0) / res)), int(round((ox1 - x0) / res))
            i0, i1 = int(round((y1 - oy1) / res)), int(round((y1 - oy0) / res))
            if j1 <= j0 or i1 <= i0:
                continue
            win = from_bounds(x0 + j0 * res, y1 - i1 * res, x0 + j1 * res, y1 - i0 * res, src.transform)
            a = src.read(1, window=win, out_shape=(i1 - i0, j1 - j0), resampling=Resampling.average,
                         boundless=True, fill_value=src.nodata if src.nodata is not None else -32768,
                         masked=True).astype(np.float32).filled(np.nan)
            sub = elev[i0:i1, j0:j1]
            elev[i0:i1, j0:j1] = np.where(np.isfinite(a), a, sub)
    out = np.full(elev.shape, 255, dtype=np.uint8)
    ok = np.isfinite(elev)
    out[ok] = (elev[ok] < float(max_elev)).astype(np.uint8)
    return out


def from_cmems_static(cfg, bbox, res):
    from naturenet.environment.cmems_env.sources import open_lazy
    c = dict(cfg or {})
    var = c.get("variable", "deptho")
    ds = open_lazy(c.get("dataset_id", "cmems_mod_glo_phy_my_0.083deg_static"), list(bbox), 0.25, [var])
    x0, y1, nx, ny = _grid(bbox, res)
    lon = x0 + (np.arange(nx) + 0.5) * res
    lat = y1 - (np.arange(ny) + 0.5) * res
    lat_name = "latitude" if "latitude" in ds.coords else "lat"
    lon_name = "longitude" if "longitude" in ds.coords else "lon"
    d = ds[var]
    if "depth" in d.dims:
        d = d.isel(depth=0)
    d = d.sel({lat_name: lat, lon_name: lon}, method="nearest").values
    return np.where(np.isfinite(d) & (d > 0), 1, 0).astype(np.uint8)


def run(cfg, force=False):
    out = cfg["out"]
    if os.path.exists(out) and not force:
        print(f"{out}: exists")
        return out
    bbox, res = cfg["bbox"], float(cfg.get("res_deg", 1.0 / 120.0))
    src = cfg.get("source", "gebco")
    if src == "gebco":
        tiles = sorted({p for g in cfg.get("gebco_tiles", []) for p in glob.glob(os.path.expanduser(str(g)))})
        if not tiles:
            print(f"WARNING: no GEBCO tiles found for {cfg.get('gebco_tiles')}; {out} not written "
                  "(run the eo-data-pull gebco config first)")
            return None
        arr = from_gebco(tiles, bbox, res, cfg.get("max_elevation_m", 0.0))
    elif src == "cmems_static":
        arr = from_cmems_static(cfg.get("cmems_static"), bbox, res)
    else:
        raise ValueError(f"unknown water-mask source {src!r} (gebco | cmems_static)")
    nod = float((arr == 255).mean())
    if nod > 0.0:
        print(f"WARNING: {100 * nod:.2f}% of {out} has no data (tiles do not cover the bbox)")
    _write(out, arr, bbox, res)
    print(f"{out}: water fraction {float((arr == 1).mean()):.3f}, {arr.shape[1]} x {arr.shape[0]}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    run(read_yaml(a.yaml), a.force)


if __name__ == "__main__":
    main()
