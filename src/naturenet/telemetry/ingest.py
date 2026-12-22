"""
Source telemetry -> canonical track table + dataset manifest.

    python -m naturenet.telemetry.ingest -y naturenet-terrestrial-studies/config/telemetry/canada_wolves.yaml

Config (one dataset per file)::

    dataset_id: canada_wolves
    species: Canis lupus
    citation: {doi: 10.5441/001/1.662, repository: Movebank Data Repository, license: CC0}
    source:
      paths: [/data/.../ABoVE_ Hebblewhite Alberta-BC Wolves.csv]   # globs allowed; missing files warn
      exclude: ["*-reference-data.csv"]    # optional fnmatch patterns on file names removed from the glob hits
      format: movebank                     # movebank | csv | nes_netcdf | smru_diag | ssm_csv (marine_sources)
      group: CURATED_LOCATIONS             # nes_netcdf only: CURATED_LOCATIONS | RAW_ARGOS | RAW_GPS | TRACK
      columns: {}                          # extra source->canonical renames (applied after the Movebank map)
      time_format: null                    # pandas format string; default ISO / Movebank
      timezone: UTC
    filters:
      drop_invisible: true                 # Movebank `visible == false`
      drop_marked_outliers: true           # manually-marked / algorithm-marked outliers
      drop_mortality: false                # drop fixes whose Movebank mortality-status starts with "yes" (collar on a
                                           # dead animal); no-op when the column is absent
      sensor_types: [gps]                  # keep only these sensor-type values (case-insensitive); null = all
      taxa: null                           # keep only these taxa (e.g. [Canis latrans]) when one Movebank study
                                           # holds several species; matched case-insensitively against the
                                           # individual-taxon column or source.reference_csv (animal-id -> taxon)
      bounds: {lon: [-125, -110], lat: [49, 60]}    # optional coarse box
      time_window: [2002-01-01, 2015-12-31]         # optional
      species: [Balaenoptera musculus]     # optional: keep these individual-taxon-canonical-name values
    location_error: {...}                  # optional: per-fix Argos / GPS error (naturenet.telemetry.location_error)
    keep_columns: []                       # optional extra source columns to carry into the track table
    groups:                                # optional pack / herd ids for grouped CV
      column: null                         # source column holding the group, or
      map_csv: null                        # CSV with uid,group_id
    capabilities: {georeferenced_locations: true, timestamps: true, ordered_trajectories: true}
    out_dir: /data/nlahaye/NatureNet/terrestrial/telemetry/canada_wolves

Writes ``<out_dir>/<dataset_id>_tracks.parquet`` (CSV fallback if pyarrow is missing),
``<out_dir>/<dataset_id>_ingest_report.json`` and ``<out_dir>/<dataset_id>_manifest.json``. The step is skipped
when the manifest exists and the source checksums match (``--force`` to redo).
The skip also requires the same ``filters`` / ``location_error`` / ``keep_columns`` settings (``config_sha``).
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd
import yaml

from .provenance import code_versions, file_record, now_utc
from .schema import (LOCATION_ERROR_COLUMNS, TRACK_COLUMNS, describe_missing, infer_track_capabilities,
                     read_manifest, write_manifest)

# Movebank CSV export names -> canonical
MOVEBANK_COLUMNS = {
    "individual-local-identifier": "uid",
    "tag-local-identifier": "deployment_id",
    "timestamp": "timestamp",
    "location-lat": "latitude",
    "location-long": "longitude",
    "sensor-type": "sensor_type",
    "individual-taxon-canonical-name": "species_src",
    "study-name": "study_name",
    # Argos / GPS error inputs (naturenet.telemetry.location_error)
    "argos:lc": "lc_raw",
    "argos:semi-major": "semi_major_src",
    "argos:semi-minor": "semi_minor_src",
    "argos:orientation": "err_orient_src",
    "argos:error-radius": "err_radius_src",
    "gps:satellite-count": "n_satellites",
    "location-error-numerical": "loc_error_src",
}
MOVEBANK_FLAGS = ("visible", "manually-marked-outlier", "algorithm-marked-outlier", "import-marked-outlier",
                  "mortality-status")


def _truthy(s):
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin(("true", "t", "1", "yes"))


def resolve_paths(paths, exclude=None):
    """Expand globs; ``exclude`` drops matches whose file name fits any of these fnmatch patterns."""
    import fnmatch
    out, missing = [], []
    ex = list(exclude or [])
    for p in paths if isinstance(paths, (list, tuple)) else [paths]:
        hits = sorted(h for h in glob.glob(os.path.expanduser(str(p)))
                      if not any(fnmatch.fnmatch(os.path.basename(h), e) for e in ex))
        (out.extend(hits) if hits else missing.append(p))
    for m in missing:
        print(f"WARNING: telemetry source not found, skipping: {m} ({describe_missing(m)})")
    return out, missing


def read_source(path, fmt="movebank", columns=None, time_format=None, timezone="UTC", src_cfg=None):
    from .marine_sources import READERS, read_marine
    if fmt in READERS:
        df = read_marine(path, fmt, dict(src_cfg or {}, columns=None))
    else:
        df = pd.read_csv(path, low_memory=False)
    report = dict(path=path, n_rows_raw=int(len(df)))
    if fmt in READERS:
        pass
    elif fmt == "movebank":
        flags = {c: df[c] for c in MOVEBANK_FLAGS if c in df.columns}
        df = df.rename(columns={k: v for k, v in MOVEBANK_COLUMNS.items() if k in df.columns})
        for c, v in flags.items():
            df[f"flag_{c.replace('-', '_')}"] = v.values
    elif fmt != "csv":
        raise ValueError(f"unknown telemetry format {fmt!r}")
    if columns:
        df = df.rename(columns=dict(columns))
    missing = [c for c in ("uid", "timestamp", "latitude", "longitude") if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing required columns {missing} after renaming; have {list(df.columns)[:30]}")
    ts = df["timestamp"] if pd.api.types.is_datetime64_any_dtype(df["timestamp"]) else \
        pd.to_datetime(df["timestamp"], format=time_format, errors="coerce", utc=False)
    if getattr(ts.dt, "tz", None) is None:
        ts = ts.dt.tz_localize(timezone or "UTC")
    df["timestamp"] = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["uid"] = df["uid"].astype(str)
    df["source_row"] = np.arange(len(df))
    df["source_file"] = os.path.basename(path)
    return df, report


def apply_filters(df, filters, report):
    f = filters or {}
    steps = []

    def _drop(mask, why):
        n = int(mask.sum())
        steps.append(dict(step=why, dropped=n))
        return df[~mask]

    df = _drop(df["timestamp"].isna() | df["latitude"].isna() | df["longitude"].isna(), "missing_time_or_coords")
    df = _drop((df["latitude"].abs() > 90) | (df["longitude"].abs() > 180) |
               ((df["latitude"] == 0) & (df["longitude"] == 0)), "invalid_coords")
    if f.get("drop_invisible", True) and "flag_visible" in df:
        df = _drop(~_truthy(df["flag_visible"]), "movebank_invisible")
    if f.get("drop_marked_outliers", True):
        for c in ("flag_manually_marked_outlier", "flag_algorithm_marked_outlier", "flag_import_marked_outlier"):
            if c in df:
                df = _drop(_truthy(df[c]), c.replace("flag_", ""))
    if f.get("drop_mortality") and "flag_mortality_status" in df:
        df = _drop(df["flag_mortality_status"].astype(str).str.strip().str.lower().str.startswith("yes"),
                   "mortality_status")
    if f.get("sensor_types") and "sensor_type" in df:
        keep = {s.lower() for s in f["sensor_types"]}
        df = _drop(~df["sensor_type"].astype(str).str.lower().isin(keep), "sensor_type")
    if f.get("taxa"):
        keep = {str(t).strip().lower() for t in f["taxa"]}
        if "species_src" in df and df["species_src"].notna().any():
            df = _drop(~df["species_src"].astype(str).str.strip().str.lower().isin(keep), "taxa")
        else:
            print(f"WARNING: taxa filter {sorted(keep)} requested but the source has no taxon column "
                  "(set source.reference_csv); no taxon filter applied")
    if f.get("species") and "species_src" in df:
        keep = {s.lower() for s in f["species"]}
        df = _drop(~df["species_src"].astype(str).str.lower().isin(keep), "species")
    if f.get("bounds"):
        (x0, x1), (y0, y1) = f["bounds"]["lon"], f["bounds"]["lat"]
        df = _drop(~df["longitude"].between(x0, x1) | ~df["latitude"].between(y0, y1), "bounds")
    if f.get("time_window"):
        t0, t1 = (pd.Timestamp(t) for t in f["time_window"])
        df = _drop((df["timestamp"] < t0) | (df["timestamp"] > t1), "time_window")
    if "sensor_type" in df:       # same-second Argos + GPS fixes: keep the GPS one
        gps_first = ~df["sensor_type"].astype(str).str.lower().str.contains("gps")
        df = df.assign(_g=gps_first.astype(int)).sort_values(["uid", "timestamp", "_g"], kind="stable").drop(
            columns="_g")
    dup = df.duplicated(subset=["uid", "timestamp"], keep="first")
    df = _drop(dup, "duplicate_uid_timestamp")
    report["filters"] = steps
    return df


def attach_reference_taxa(df, reference_csv):
    """Fill species_src from a Movebank reference-data CSV (animal-id, animal-taxon) when the locations lack it."""
    if not reference_csv:
        return df
    hits = sorted(glob.glob(os.path.expanduser(str(reference_csv))))   # globs allowed (download names vary)
    reference_csv = hits[0] if hits else reference_csv
    if not os.path.exists(reference_csv):
        print(f"WARNING: reference data not found, taxa not attached: {reference_csv}")
        return df
    ref = pd.read_csv(reference_csv, dtype=str)
    idc = next((c for c in ("animal-id", "individual-local-identifier") if c in ref.columns), None)
    txc = next((c for c in ("animal-taxon", "individual-taxon-canonical-name") if c in ref.columns), None)
    if idc is None or txc is None:
        print(f"WARNING: {reference_csv} has no animal-id / animal-taxon columns; taxa not attached")
        return df
    m = ref.dropna(subset=[idc]).drop_duplicates(idc).set_index(idc)[txc]
    mapped = df["uid"].map(m)
    df["species_src"] = mapped.where(mapped.notna(), df["species_src"]) if "species_src" in df else mapped
    return df


def attach_groups(df, groups):
    g = groups or {}
    col = g.get("column")
    col = MOVEBANK_COLUMNS.get(col, col) if col and col not in df.columns else col
    if col and col in df.columns:
        df["group_id"] = df[col].astype(str)
    elif g.get("map_csv"):
        if os.path.exists(g["map_csv"]):
            m = pd.read_csv(g["map_csv"], dtype=str)
            df = df.merge(m[["uid", "group_id"]], on="uid", how="left")
        else:
            print(f"WARNING: group map {g['map_csv']} not found; group_id left empty")
    if "group_id" not in df.columns:
        df["group_id"] = pd.NA
    return df


def canonicalize(df, dataset_id, species, keep_columns=()):
    df = df.copy()
    df["dataset_id"] = dataset_id
    df["species"] = species if species else df.get("species_src", pd.Series(pd.NA, index=df.index))
    for c in TRACK_COLUMNS:
        if c not in df.columns:
            df[c] = pd.NA
    extra = [c for c in df.columns if c not in TRACK_COLUMNS and c.startswith(("flag_", "source_file"))]
    extra += [c for c in list(LOCATION_ERROR_COLUMNS) + list(keep_columns or ())
              if c in df.columns and c not in TRACK_COLUMNS and c not in extra]
    missing_keep = [c for c in keep_columns or () if c not in df.columns]
    if missing_keep:
        print(f"WARNING: keep_columns not in source, skipped: {missing_keep}")
    df = df[TRACK_COLUMNS + extra].sort_values(["uid", "timestamp"]).reset_index(drop=True)
    return df


def write_tracks(df, path_stub):
    try:
        df.to_parquet(path_stub + ".parquet", index=False)
        return path_stub + ".parquet"
    except Exception as e:  # noqa: BLE001 - pyarrow missing
        print(f"WARNING: parquet unavailable ({e}); writing CSV")
        df.to_csv(path_stub + ".csv", index=False)
        return path_stub + ".csv"


def read_tracks(path):
    df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["uid"] = df["uid"].astype(str)
    return df


def run(cfg, force=False):
    did = cfg["dataset_id"]
    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    man_path = os.path.join(out_dir, f"{did}_manifest.json")
    src = cfg["source"]
    paths, missing = resolve_paths(src.get("paths") or src.get("path"), src.get("exclude"))
    if not paths:
        print(f"WARNING: {did}: no telemetry files available; nothing ingested")
        return None
    files = [file_record(p) for p in paths]
    cfg_sha = _config_sha(cfg)
    if os.path.exists(man_path) and not force:
        old = read_manifest(man_path)
        if sorted(r["sha256"] for r in old.get("source_files", [])) == sorted(r["sha256"] for r in files) \
                and os.path.exists(old.get("tracks", "")) and old.get("config_sha", cfg_sha) == cfg_sha:
            print(f"{did}: up to date ({man_path})")
            return old
    frames, reports = [], []
    for p in paths:
        try:
            d, rep = read_source(p, src.get("format", "movebank"), src.get("columns"), src.get("time_format"),
                                 src.get("timezone", "UTC"), src_cfg=src)
        except Exception as e:  # noqa: BLE001 - warn and continue with other files
            print(f"WARNING: could not read {p}: {e}")
            continue
        frames.append(d)
        reports.append(rep)
    if not frames:
        print(f"WARNING: {did}: every source failed to read")
        return None
    df = pd.concat(frames, ignore_index=True)
    df = attach_reference_taxa(df, src.get("reference_csv"))
    report = dict(dataset_id=did, sources=reports, n_rows_raw=int(len(df)))
    df = apply_filters(df, cfg.get("filters"), report)
    df = attach_groups(df, cfg.get("groups"))
    if cfg.get("location_error") is not None:
        from .location_error import assign_location_error
        df, err_summary = assign_location_error(df, cfg["location_error"])
        report["location_error"] = err_summary
    df = canonicalize(df, did, cfg.get("species"), cfg.get("keep_columns"))
    tracks = write_tracks(df, os.path.join(out_dir, f"{did}_tracks"))
    caps = infer_track_capabilities(df, cfg.get("capabilities"))
    report.update(n_rows_clean=int(len(df)), n_individuals=int(df["uid"].nunique()),
                  n_groups=int(df["group_id"].nunique(dropna=True)),
                  time_range=[str(df["timestamp"].min()), str(df["timestamp"].max())],
                  bbox=dict(lon=[float(df["longitude"].min()), float(df["longitude"].max())],
                            lat=[float(df["latitude"].min()), float(df["latitude"].max())]))
    write_manifest(os.path.join(out_dir, f"{did}_ingest_report.json"), report)
    manifest = dict(dataset_id=did, species=cfg.get("species"), citation=cfg.get("citation", {}),
                    tracks=os.path.abspath(tracks), source_files=files, missing_sources=missing,
                    capabilities=caps.to_dict(), summary={k: report[k] for k in
                                                          ("n_rows_clean", "n_individuals", "n_groups",
                                                           "time_range", "bbox")},
                    config_sha=cfg_sha, created=now_utc(), code_versions=code_versions())
    if "location_error" in report:
        manifest["location_error"] = report["location_error"]
    write_manifest(man_path, manifest)
    print(f"{did}: {report['n_rows_clean']} fixes, {report['n_individuals']} individuals -> {tracks}")
    return manifest


def _config_sha(cfg):
    import hashlib
    import json
    keys = ("filters", "location_error", "keep_columns", "source", "groups", "species")
    blob = json.dumps({k: cfg.get(k) for k in keys}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    run(cfg, force=a.force)


if __name__ == "__main__":
    main()
