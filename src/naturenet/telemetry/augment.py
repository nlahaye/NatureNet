"""
Location-error augmentation of canonical tracks (mixed Argos / GPS), reusing the existing jitter code:

    canonical tracks (ingest with `location_error:`)
      -> naturenet.environment.jitter_from_argos.augment_argos_tracks    (N replicas drawn from each fix's ellipse)
      -> naturenet.environment.jitter_bad_points.jitter_path_off_land    (re-draw replicas that fall on land)
      -> <out_csv>  (NatureNet movement CSV: uid, timestamp, latitude, longitude, semi_major, semi_minor, err_orient,
                     lc, err_source, is_augmented, augmentation_id, land_jitter_status, ...)

    python -m naturenet.telemetry.augment run       -y config/telemetry/augment_nes_curated.yaml
    python -m naturenet.telemetry.augment calibrate -y config/telemetry/lc_calibration_nes.yaml

Config (run)::

    manifest: /data/.../nes_curated_manifest.json
    out_csv: /data/.../nes_curated.augmented.land_jittered.csv
    n_augmented: 10
    seed: 123
    gps_error_m: 50
    uids: null                     # optional subset (smoke tests)
    land_rejitter:                 # optional; missing mask -> warning, replicas kept un-re-jittered
      mask: /data/.../watermask_nepac.tif
      water_value: 1
      max_tries: 100
      offraster_is_water: false
      skip_lc: [G]                 # keep these fixes where they are (50 m GPS error cannot move a beach fix to sea)

The run is skipped when `out_csv` and its `<out_csv>.json` summary exist with the same tracks checksum and settings.

Config (calibrate)::

    manifests: [/data/.../nes_curated_manifest.json]   # tracks with Argos and GPS fixes from the same tags
    max_dt_min: 5
    out_dir: /data/.../lc_calibration
    tag: nes

Writes <tag>_lc_pairs.parquet, <tag>_lc_table.csv and <tag>_lc_table.yaml; point `location_error.table` at the
YAML (68th percentile) or set `table_quantile: 0.95` with the CSV for a heavy-tail sensitivity run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
import yaml

from .ingest import read_tracks
from .provenance import code_versions, file_record, now_utc
from .schema import CapabilityError, read_manifest_or_warn, require, write_manifest


def _settings_sha(cfg, tracks_sha):
    keys = ("n_augmented", "seed", "gps_error_m", "uids", "land_rejitter")
    blob = json.dumps(dict({k: cfg.get(k) for k in keys}, tracks=tracks_sha), sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def land_rejitter(df, lr):
    """Re-draw replicas on land (jitter_path_off_land); rows whose lc is in skip_lc keep their position."""
    mask = os.path.expanduser(str(lr.get("mask") or ""))
    if not lr.get("mask") or not os.path.exists(mask):
        print(f"WARNING: land re-jitter mask not found ({lr.get('mask')}); replicas kept without land re-jitter")
        out = df.copy()
        out["land_jitter_status"] = -1
        return out, dict(skipped="mask_missing")
    from naturenet.environment.jitter_bad_points import jitter_path_off_land
    d = df.copy()
    d["_row"] = np.arange(len(d))
    pre = d[["_row", "longitude", "latitude"]].copy()
    out = jitter_path_off_land(d, mask, group_cols=["uid"], lon_col="longitude", lat_col="latitude",
                               semi_major_col="semi_major", semi_minor_col="semi_minor", orientation_col="err_orient",
                               id_col="uid", water_value=lr.get("water_value", 1),
                               max_tries=int(lr.get("max_tries", 100)), time_col="timestamp", lc_col="lc",
                               offraster_is_water=bool(lr.get("offraster_is_water", False)),
                               seed=int(lr.get("seed", 123)))
    skip = out["lc"].astype(str).isin([str(x) for x in lr.get("skip_lc", ["G"])])
    if skip.any():
        p = pre.set_index("_row").loc[out.loc[skip, "_row"]]
        out.loc[skip, "longitude"] = p["longitude"].to_numpy()
        out.loc[skip, "latitude"] = p["latitude"].to_numpy()
        out.loc[skip, "land_jitter_status"] = -2         # kept (skip_lc)
    out = out.sort_values("_row").drop(columns="_row").reset_index(drop=True)
    st = out["land_jitter_status"].value_counts().to_dict()
    return out, dict(status_counts={int(k): int(v) for k, v in st.items()},
                     note="0 water, 1 re-drawn, 2 fell back to previous fix, 3 first fix on land, -2 skip_lc kept")


def run(cfg, force=False):
    man = read_manifest_or_warn(cfg.get("manifest"), "augment")
    if man is None:
        return None
    try:
        require(man, "augment_location_error")
    except CapabilityError as e:
        print(f"WARNING: {e}; add a location_error block to the ingest config")
        return None
    out_csv = cfg["out_csv"]
    summ_path = out_csv + ".json"
    sha = _settings_sha(cfg, file_record(man["tracks"])["sha256"])
    if not force and os.path.exists(out_csv) and os.path.exists(summ_path):
        with open(summ_path) as f:
            if json.load(f).get("settings_sha") == sha:
                print(f"{out_csv}: up to date")
                return summ_path
    from naturenet.environment.jitter_from_argos import augment_argos_tracks
    df = read_tracks(man["tracks"])
    if cfg.get("uids"):
        df = df[df["uid"].isin([str(u) for u in cfg["uids"]])]
    df = df[np.isfinite(df["semi_major"].astype(float))].reset_index(drop=True)
    aug = augment_argos_tracks(df, group_cols=["uid"], n_augmented_per_group=int(cfg.get("n_augmented", 10)),
                               lon_col="longitude", lat_col="latitude", semi_major_col="semi_major",
                               semi_minor_col="semi_minor", orientation_col="err_orient", id_col="uid",
                               random_seed=int(cfg.get("seed", 123)), preserve_original=True, lc_col="lc",
                               gps_error_m=float(cfg.get("gps_error_m", 50.0)))
    land = dict(skipped="not_configured")
    if cfg.get("land_rejitter"):
        aug, land = land_rejitter(aug, cfg["land_rejitter"])
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    tmp = out_csv + ".tmp"
    aug.to_csv(tmp, index=False)
    os.replace(tmp, out_csv)
    summary = dict(dataset_id=man.get("dataset_id"), tracks=man["tracks"], out_csv=os.path.abspath(out_csv),
                   settings_sha=sha, n_rows=int(len(aug)), n_original=int((aug["is_augmented"] == 0).sum()),
                   n_augmented=int(cfg.get("n_augmented", 10)), by_err_source=aug.loc[aug["is_augmented"] == 0,
                   "err_source"].value_counts().to_dict(), land_rejitter=land, created=now_utc(),
                   code_versions=code_versions())
    write_manifest(summ_path, summary)
    print(f"{man.get('dataset_id')}: {summary['n_original']} fixes x (1 + {summary['n_augmented']}) -> {out_csv}")
    return summ_path


def calibrate(cfg):
    from .location_error import calibrate_lc_table
    out_dir, tag = cfg["out_dir"], cfg.get("tag", "calib")
    os.makedirs(out_dir, exist_ok=True)
    frames = []
    for m in cfg.get("manifests", []):
        man = read_manifest_or_warn(m, "calibrate")
        if man is not None:
            frames.append(read_tracks(man["tracks"]))
    if not frames:
        print("WARNING: calibrate: no manifests available; nothing written")
        return None
    df = pd.concat(frames, ignore_index=True)
    if "lc" not in df:
        print("WARNING: calibrate: tracks have no lc column (ingest without location_error); nothing written")
        return None
    pairs, table = calibrate_lc_table(df, float(cfg.get("max_dt_min", 5.0)), int(cfg.get("min_n", 20)))
    if table.empty:
        print("WARNING: calibrate: no Argos fixes within max_dt_min of a GPS fix; nothing written")
        return None
    pairs.to_parquet(os.path.join(out_dir, f"{tag}_lc_pairs.parquet"), index=False)
    table.to_csv(os.path.join(out_dir, f"{tag}_lc_table.csv"), index=False)
    ok = table[~table["low_n"]]
    with open(os.path.join(out_dir, f"{tag}_lc_table.yaml"), "w") as f:
        yaml.safe_dump(dict(quantile=0.68, source=f"{tag} Argos-GPS pairs within {cfg.get('max_dt_min', 5)} min",
                            radial_error_m={str(r.lc): round(float(r.r68_m), 1) for r in ok.itertuples()},
                            n_pairs={str(r.lc): int(r.n) for r in table.itertuples()}), f, sort_keys=False)
    print(table.to_string(index=False))
    return table


def main(argv=None):
    ap = argparse.ArgumentParser(description="Argos / GPS location-error augmentation")
    ap.add_argument("cmd", choices=["run", "calibrate"])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    run(cfg, a.force) if a.cmd == "run" else calibrate(cfg)


if __name__ == "__main__":
    main()
