"""
Sample a monthly gridded product (e.g. NOAA WhaleWatch blue whale predictions, eo-data-pull pull_whalewatch.py
stack_nc) at track fixes, keeping the location-error replicas so the spread of the sampled value across replicas is
reported with the mean.

    python -m naturenet.environment.sample_monthly -y config/environment/whalewatch_bw_gps.yaml

Each fix takes the nearest grid cell in the month of its timestamp (no interpolation in time). Fixes outside the
grid, in a month that is not in the stack, or on a NaN cell are kept with status off_grid | no_month | nan.
Outputs (skipped when newer than the product and every track file, unless --force):
  <out_prefix>_fixes.parquet   one row per input row: uid, animal, replica, timestamp, month, <vars>, status
  <out_prefix>_summary.csv     per animal and month: n fixes (replica 0), coverage, mean of each var at the fixes
                               (replica 0), sd across replica means (location-error spread), month-wide grid mean
                               (the availability baseline) and the ratio mean / grid mean
  <out_prefix>_months.csv      per month: fixes, coverage, grid mean, mean at fixes; months in `trained_years`
                               are flagged in_sample (product fitted to those tags)

YAML
  tracks: [{path, label}]          augmented or plain track CSV / parquet (uid, timestamp, latitude, longitude;
                                   uid "<id>__augN" = augmentation path N of animal <id>, no suffix =
                                   original (path 0); augmentation_id is the fallback)
  product: path to the monthly netCDF (time, lat, lon)
  variables: [fitmean, sdfit]
  out_prefix: /data/.../whalewatch_bw_gps
  animal_prefix: year              optional: prefix the animal id with the track year (tag numbers repeat)
  trained_years: [1994, 2008]      optional inclusive range
Missing track files warn and are skipped.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import yaml


def read_tracks(path):
    t = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path, low_memory=False)
    t["timestamp"] = pd.to_datetime(t["timestamp"], utc=True, format="mixed")
    uid = t["uid"].astype(str)
    suf = uid.str.extract(r"__aug(\d+)$")[0]          # "<uid>__augN" = augmentation path N (1..n); none = original
    rep = t["augmentation_id"] if "augmentation_id" in t else pd.Series(np.nan, index=t.index)
    rep = pd.to_numeric(rep, errors="coerce")
    t["replica"] = pd.to_numeric(suf, errors="coerce").fillna(rep).fillna(0).astype(int)
    bad = suf.notna() & rep.notna() & (pd.to_numeric(suf, errors="coerce") != rep)
    if bad.any():
        print(f"sample_monthly: WARNING {int(bad.sum())} rows where the uid __aug suffix != augmentation_id; "
              "using the uid suffix")
    t["animal"] = uid.str.replace(r"__aug\d+$", "", regex=True)
    return t


def sample(tracks, ds, variables):
    """Nearest-cell monthly values -> copy of tracks with <variables>, month, status."""
    lat = ds["lat"].values
    lon = ds["lon"].values
    months = pd.DatetimeIndex(ds["time"].values).to_period("M")
    tidx = {p: k for k, p in enumerate(months)}
    out = tracks.copy()
    out["month"] = out["timestamp"].dt.tz_convert(None).dt.to_period("M")
    dlat = abs(lat[1] - lat[0])
    dlon = abs(lon[1] - lon[0])
    iy = np.rint((out["latitude"].to_numpy(float) - lat[0]) / (lat[1] - lat[0])).astype(int)
    ix = np.rint((out["longitude"].to_numpy(float) - lon[0]) / (lon[1] - lon[0])).astype(int)
    on = ((iy >= 0) & (iy < len(lat)) & (ix >= 0) & (ix < len(lon))
          & (np.abs(out["latitude"].to_numpy(float) - lat[iy.clip(0, len(lat) - 1)]) <= dlat / 2 + 1e-9)
          & (np.abs(out["longitude"].to_numpy(float) - lon[ix.clip(0, len(lon) - 1)]) <= dlon / 2 + 1e-9))
    it = out["month"].map(tidx).fillna(-1).astype(int).to_numpy()
    ok = on & (it >= 0)
    for v in variables:
        a = ds[v].values
        vals = np.full(len(out), np.nan)
        vals[ok] = a[it[ok], iy[ok], ix[ok]]
        out[v] = vals
    st = np.where(~on, "off_grid", np.where(it < 0, "no_month", "ok")).astype(object)
    st[(st == "ok") & ~np.isfinite(out[variables[0]].to_numpy())] = "nan"
    out["status"] = st
    return out


def summarise(fx, ds, variables, trained=None):
    grid_mean = {v: pd.Series(np.nanmean(ds[v].values.reshape(len(ds.time), -1), axis=1),
                              index=pd.DatetimeIndex(ds["time"].values).to_period("M")) for v in variables}
    rows = []
    for (a, m), g in fx.groupby(["animal", "month"], sort=True):
        g0 = g[g["replica"] == 0]
        r = dict(animal=a, month=str(m), n_fixes=len(g0), coverage=float((g0["status"] == "ok").mean()) if len(g0)
                 else np.nan, n_replicas=int(g["replica"].nunique()))
        for v in variables:
            mu = g0[v].mean()
            rep_means = g[g["replica"] > 0].groupby("replica")[v].mean()
            gm = grid_mean[v].get(m, np.nan)
            r.update({f"{v}_mean": mu, f"{v}_rep_sd": rep_means.std() if len(rep_means) > 1 else np.nan,
                      f"{v}_grid_mean": gm, f"{v}_ratio": mu / gm if gm and np.isfinite(gm) else np.nan})
        rows.append(r)
    summ = pd.DataFrame(rows)
    f0 = fx[fx["replica"] == 0]
    mon = f0.groupby("month").agg(n_fixes=("status", "size"), coverage=("status", lambda s: (s == "ok").mean()))
    for v in variables:
        mon[f"{v}_mean"] = f0.groupby("month")[v].mean()
        mon[f"{v}_grid_mean"] = [grid_mean[v].get(m, np.nan) for m in mon.index]
    mon = mon.reset_index()
    mon["in_sample"] = [bool(trained) and trained[0] <= m.year <= trained[1] for m in mon["month"]]
    mon["month"] = mon["month"].astype(str)
    return summ, mon


def run(cfg, force=False):
    import xarray as xr
    prefix = cfg["out_prefix"]
    outs = [f"{prefix}_fixes.parquet", f"{prefix}_summary.csv", f"{prefix}_months.csv"]
    paths = [t["path"] if isinstance(t, dict) else t for t in cfg["tracks"]] + [cfg["product"]]
    newest = max((os.path.getmtime(p) for p in paths if os.path.exists(p)), default=0)
    if not force and all(os.path.exists(p) and os.path.getmtime(p) >= newest for p in outs):
        print(f"sample_monthly: outputs up to date ({prefix}_*), skipping")
        return 0
    if not os.path.exists(cfg["product"]):
        print(f"sample_monthly: WARNING product {cfg['product']} missing; nothing to do")
        return 3
    variables = list(cfg.get("variables", ["fitmean", "sdfit"]))
    frames = []
    for t in cfg["tracks"]:
        t = t if isinstance(t, dict) else {"path": t}
        if not os.path.exists(t["path"]):
            print(f"sample_monthly: WARNING missing tracks {t['path']}; skipped")
            continue
        tr = read_tracks(t["path"])
        tr["track_set"] = t.get("label", os.path.basename(t["path"]))
        if cfg.get("animal_prefix") == "year":
            first = tr.groupby("animal")["timestamp"].transform("min").dt.year.astype(str)
            tr["animal"] = first + "_" + tr["animal"]
        frames.append(tr)
    if not frames:
        print("sample_monthly: WARNING no track files found")
        return 3
    tr = pd.concat(frames, ignore_index=True)
    with xr.open_dataset(cfg["product"]) as ds:
        ds = ds[variables].load()
    fx = sample(tr, ds, variables)
    summ, mon = summarise(fx, ds, variables, cfg.get("trained_years"))
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    keep = ["track_set", "animal", "uid", "replica", "timestamp", "latitude", "longitude", "month", "status"]
    fx = fx[[c for c in keep if c in fx] + variables].assign(month=lambda d: d["month"].astype(str))
    fx.to_parquet(outs[0], index=False)
    summ.to_csv(outs[1], index=False)
    mon.to_csv(outs[2], index=False)
    f0 = fx[fx["replica"] == 0]
    print(f"sample_monthly: {len(f0)} fixes, {f0['status'].value_counts().to_dict()} -> {prefix}_*")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Sample a monthly gridded product at track fixes")
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    return run(yaml.safe_load(open(a.yaml)), a.force)


if __name__ == "__main__":
    sys.exit(main())
