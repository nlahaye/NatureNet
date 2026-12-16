"""
Environmental-product coverage audit: do the pulled products cover every telemetry fix in time and space, and
which products would leak future information into a forecast-style evaluation?

    python -m naturenet.telemetry.env_coverage -y naturenet-terrestrial-studies/config/environment/coverage_canada.yaml

Config::

    telemetry: {wolves: /data/.../canada_wolves_manifest.json, caribou: /data/.../canada_caribou_manifest.json}
    product_manifests: [/data/.../eo/canada_product_manifest.csv]   # eo-data-pull product_manifest output
    products:                     # what each product is (time semantics drive the leakage flags)
      MOD13Q1.061: {kind: composite, window_days: 16, centered: false, role: ndvi}
      MOD10A1.061: {kind: daily, role: snow}
      LC100.v3:    {kind: epoch, epoch_years: [2015, 2016, 2017, 2018, 2019], role: landcover, max_epoch_gap_years: 2}
      COP-DEM-GLO-90: {kind: static, role: terrain}
      SNOW_PERSISTENCE: {kind: retrospective, window_days: 365, role: snow}   # derived from a whole season
    out_dir: /data/.../audit/env_coverage

The product manifest is the file contract with eo-data-pull (no import): CSV columns product, granule_id,
time_start, time_end, lon_min, lon_max, lat_min, lat_max, path, status. Outputs ``coverage_<dataset>.csv``
(per product: fraction of fixes covered in time, in space, both; epoch-gap stats) and ``coverage_summary.json``
with ``future_information`` flags per product (``none`` | ``within_window`` | ``retrospective`` | ``epoch`` |
``snapshot``; a product may set ``future_information`` explicitly). ``kind: snapshot`` (one present-day layer,
e.g. roads) covers every date; ``kind: epoch`` with ``select: latest_before`` measures the gap to the latest epoch
at or before the fix year.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from .ingest import read_tracks
from .provenance import code_versions, now_utc
from .schema import read_manifest

MANIFEST_COLUMNS = ["product", "granule_id", "time_start", "time_end", "lon_min", "lon_max", "lat_min",
                    "lat_max", "path", "status"]


def load_product_manifests(paths):
    frames = []
    for p in paths:
        if not os.path.exists(p):
            print(f"WARNING: product manifest {p} missing; skipped")
            continue
        d = pd.read_csv(p)
        miss = [c for c in MANIFEST_COLUMNS if c not in d.columns]
        if miss:
            print(f"WARNING: {p} lacks columns {miss}; skipped")
            continue
        frames.append(d)
    if not frames:
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    d = pd.concat(frames, ignore_index=True)
    for c in ("time_start", "time_end"):  # mixed 'Z' (earthaccess) and naive dates -> naive UTC
        d[c] = pd.to_datetime(d[c], errors="coerce", utc=True, format="mixed").dt.tz_convert(None)
    # A date-only time_end (AppEEARS / file-name dates: 2005-03-17 00:00) means "through the end of that day";
    # taken literally, every fix after midnight of the last day would count as uncovered.
    te = d["time_end"]
    date_only = te.notna() & (te == te.dt.normalize())
    d.loc[date_only, "time_end"] = te[date_only] + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    return fill_missing_bbox(d)


def vector_bbox(path):
    """(lon_min, lon_max, lat_min, lat_max) of a vector file (all layers), in EPSG:4326; Nones when unreadable."""
    try:
        import pyogrio
        from pyproj import CRS, Transformer
        boxes = []
        for name, _ in pyogrio.list_layers(path):
            info = pyogrio.read_info(path, layer=name)
            b = info.get("total_bounds")
            if b is None or not np.all(np.isfinite(b)):
                continue
            crs = CRS.from_user_input(info["crs"]) if info.get("crs") else CRS.from_epsg(4326)
            if not crs.is_geographic:
                tr = Transformer.from_crs(crs, 4326, always_xy=True)
                b = tr.transform_bounds(*b, densify_pts=21)
            boxes.append(b)
        if not boxes:
            return None, None, None, None
        b = np.array(boxes, float)
        return float(b[:, 0].min()), float(b[:, 2].max()), float(b[:, 1].min()), float(b[:, 3].max())
    except Exception as ex:  # noqa: BLE001 - pyogrio missing / not a vector file
        print(f"WARNING: no bounding box for {path} ({type(ex).__name__}: {ex})")
        return None, None, None, None


VECTOR_EXT = (".gpkg", ".shp", ".geojson", ".json", ".gdb", ".fgb")


def fill_missing_bbox(d):
    """Vector granules (e.g. NRN road GeoPackages) have no bbox in the product manifest: read it from the file."""
    miss = d[["lon_min", "lon_max", "lat_min", "lat_max"]].isna().any(axis=1)
    for i in d.index[miss]:
        p = str(d.at[i, "path"])
        if p.lower().endswith(VECTOR_EXT) and os.path.exists(p):
            b = vector_bbox(p)
            if b[0] is not None:
                d.loc[i, ["lon_min", "lon_max", "lat_min", "lat_max"]] = b
    return d


def future_information(spec):
    if spec.get("future_information"):          # explicit override (e.g. past-only features from annual layers)
        return str(spec["future_information"])
    k = spec.get("kind", "daily")
    if k == "snapshot":                         # one present-day layer applied to every date (e.g. road network)
        return "snapshot"
    if k in ("daily", "static"):
        return "none"
    if k == "composite":
        # a composite labelled by its start date contains up to window_days of later observations
        return "within_window"
    if k == "epoch":
        return "epoch"
    return "retrospective"


def fix_coverage(fixes, gran, spec):
    """Boolean (time_ok, space_ok, both) per fix for one product."""
    n = len(fixes)
    if not len(gran):
        z = np.zeros(n, bool)
        return z, z, z
    lat, lon = fixes["latitude"].to_numpy(), fixes["longitude"].to_numpy()
    t = fixes["timestamp"].to_numpy("datetime64[ns]")
    ok = gran["status"].astype(str).str.lower().isin(("ok", "exists", "downloaded", "skipped_exists"))
    g = gran[ok]
    kind = spec.get("kind", "daily")
    if kind in ("static", "snapshot"):
        time_ok = np.ones(n, bool)
    elif kind == "epoch":
        years = np.array(sorted(set(spec.get("epoch_years") or g["time_start"].dt.year.dropna().astype(int))))
        fy = pd.DatetimeIndex(t).year.to_numpy()
        if not len(years):
            gap = np.full(n, 99)
        elif spec.get("select") == "latest_before":   # latest epoch <= fix year, else the earliest epoch
            d = fy[:, None] - years[None, :]
            gap = np.where((d >= 0).any(1), np.where(d >= 0, d, 9999).min(1), years[0] - fy)
        else:
            gap = np.min(np.abs(fy[:, None] - years[None, :]), axis=1)
        time_ok = gap <= int(spec.get("max_epoch_gap_years", 1))
    else:
        ts, te = g["time_start"].to_numpy("datetime64[ns]"), g["time_end"].to_numpy("datetime64[ns]")
        o = np.argsort(ts)
        ts, te = ts[o], te[o]
        i = np.searchsorted(ts, t, side="right") - 1
        time_ok = (i >= 0) & (t <= te[np.clip(i, 0, None)]) if len(ts) else np.zeros(n, bool)
    space_ok = np.zeros(n, bool)
    for r in g[["lon_min", "lon_max", "lat_min", "lat_max"]].drop_duplicates().itertuples(index=False):
        space_ok |= (lon >= r.lon_min) & (lon <= r.lon_max) & (lat >= r.lat_min) & (lat <= r.lat_max)
    if kind not in ("static", "snapshot", "epoch"):
        # both: the granule covering the fix in time must also cover it in space
        both = np.zeros(n, bool)
        for r in g.itertuples(index=False):
            m = ((t >= np.datetime64(r.time_start)) & (t <= np.datetime64(r.time_end)) & (lon >= r.lon_min) &
                 (lon <= r.lon_max) & (lat >= r.lat_min) & (lat <= r.lat_max))
            both |= m
    else:
        both = time_ok & space_ok
    return time_ok, space_ok, both


def run(cfg, force=False):
    od = cfg["out_dir"]
    os.makedirs(od, exist_ok=True)
    sp = os.path.join(od, "coverage_summary.json")
    if os.path.exists(sp) and not force:
        print(f"coverage exists ({sp})")
        return json.load(open(sp))
    gran = load_product_manifests(cfg.get("product_manifests", []))
    products = cfg.get("products", {})
    summary = dict(products={p: dict(spec, future_information=future_information(spec)) for p, spec in
                             products.items()}, datasets={}, created=now_utc(), code_versions=code_versions())
    for name, mpath in cfg.get("telemetry", {}).items():
        if not os.path.exists(mpath):
            print(f"WARNING: telemetry manifest {mpath} missing; {name} skipped")
            continue
        fixes = read_tracks(read_manifest(mpath)["tracks"])
        rows = []
        for p, spec in products.items():
            g = gran[gran["product"] == p]
            if not len(g) and spec.get("kind") not in ("static", "snapshot"):
                print(f"WARNING: no granules for {p} in product manifests")
            t_ok, s_ok, both = fix_coverage(fixes, g, spec)
            miss = fixes.loc[~both, "timestamp"]
            rows.append(dict(product=p, role=spec.get("role"), kind=spec.get("kind"), n_fixes=len(fixes),
                             time_frac=float(t_ok.mean()) if len(fixes) else np.nan,
                             space_frac=float(s_ok.mean()) if len(fixes) else np.nan,
                             both_frac=float(both.mean()) if len(fixes) else np.nan,
                             n_granules=int(len(g)), n_failed=int((~g["status"].astype(str).str.lower()
                                                                     .isin(("ok", "exists", "downloaded",
                                                                            "skipped_exists"))).sum()),
                             first_uncovered=str(miss.min()) if len(miss) else None,
                             future_information=future_information(spec)))
        cov = pd.DataFrame(rows)
        cov.to_csv(os.path.join(od, f"coverage_{name}.csv"), index=False)
        summary["datasets"][name] = cov.set_index("product")[["both_frac", "future_information"]].to_dict("index")
    with open(sp, "w") as f:
        json.dump(summary, f, indent=1, default=str)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        run(yaml.safe_load(f), force=a.force)


if __name__ == "__main__":
    main()
