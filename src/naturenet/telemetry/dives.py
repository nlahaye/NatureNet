"""
Canonical dive tables and their link to tracks, for the dive-informed cases (state labels, drift-rate body
condition, lunge-feeding bouts).

    python -m naturenet.telemetry.dives -y config/telemetry/dives_nes.yaml

Formats (``source.format``):
  nes_tdr        NES Level 3 TDR groups (TDR1 / TDR2 / TDR3 or the 8 s TDRn_8S): DATE, MAXDEPTH, DURATION, BOTT_TIME,
                 DESC_RATE, ASC_RATE, PDI, WIGGLES_*, EFFICIENCY, LAT, LON ... (one file per TOPPID).
  movebank_dives Blue-Fin California Dives Data.csv (Movebank move.959): animal-id, DiveDateStart, DiveDateEnd, Lat,
                 Lon, DiveDuration (min), MaxDiveDepth, NumLunges, BoutIndicator.
  smru_dives     dive_metrics.csv (Green et al. 2025 SES): id, date, dive_dur, max_dep, surf_dur, bot_time, dr, ...
                 ``source.columns`` renames first, e.g. the filtered drift dives
                 (slimmingDive_filtered-drift-rates.csv): {ref: id, Date: date, NDE: dr, DIVE_DUR: dive_dur,
                 MAX_DEP: max_dep} (NDE = drift-segment vertical speed, m/s, negative = sinking).

Canonical columns: uid, dive_start, dive_end, duration_s, max_depth_m, bottom_time_s, desc_rate, asc_rate,
post_dive_s, n_lunges, bout_id, drift_rate, latitude, longitude (missing ones are NA) + any source columns listed in
``keep_columns``.

Daily drift rate (elephant seals): median drift rate per uid-day (``drift.column``; for SMRU the `dr` column of
drift dives), its rolling median (``drift.window_days``) and day-to-day change (ddr). Positive change = gaining
lipid (more buoyant), the body-condition signal of Biuw et al. (2003) and Green et al. (2025).

Config::

    dataset_id: nes_dives
    source: {paths: [/data/.../*_Processed.nc], format: nes_tdr, group: TDR1}
    out_dir: /data/.../telemetry/nes
    tracks_manifest: /data/.../nes_track3h_manifest.json     # optional: nearest-in-time track join
    join_tolerance_h: 3
    uid_pattern: null                                         # optional regex, e.g. "-Bmu-" (blue whales only)
    drift: {column: drift_rate, window_days: 5}               # optional
    keep_columns: [PDI, EFFICIENCY]

Writes <out_dir>/<dataset_id>_dives.parquet, _daily.parquet (if drift) and _dives_manifest.json; skips when the
manifest's source checksums and settings match.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
import yaml

from .ingest import read_tracks, resolve_paths
from .provenance import code_versions, file_record, now_utc
from .schema import read_manifest, read_manifest_or_warn, write_manifest

DIVE_COLUMNS = ["uid", "dive_start", "dive_end", "duration_s", "max_depth_m", "bottom_time_s", "desc_rate",
                "asc_rate", "post_dive_s", "n_lunges", "bout_id", "drift_rate", "latitude", "longitude"]
NES_TDR_MAP = dict(DATE="dive_start", MAXDEPTH="max_depth_m", DURATION="duration_s", BOTT_TIME="bottom_time_s",
                   DESC_RATE="desc_rate", ASC_RATE="asc_rate", PDI="post_dive_s", LAT="latitude", LON="longitude",
                   DRIFT_RATE="drift_rate")


def read_nes_tdr(path, group="TDR1", keep=()):
    from .marine_sources import _open_nc, _values, decode_time, toppid_from_path
    with _open_nc(path) as ds:
        if group not in ds.groups:
            raise KeyError(f"{path}: no group {group!r}; groups {list(ds.groups)}")
        g = ds.groups[group]
        cols, units = {}, None
        for v in set(NES_TDR_MAP) | set(keep):
            if v in g.variables:
                cols[NES_TDR_MAP.get(v, v)] = _values(g.variables[v])
                if v == "DATE":
                    units = getattr(g.variables[v], "units", None)
    n = min(len(v) for v in cols.values())
    df = pd.DataFrame({k: v[:n] for k, v in cols.items()})
    df["dive_start"] = decode_time(df["dive_start"].to_numpy(), units).to_numpy()
    df["uid"] = toppid_from_path(path)
    if "duration_s" in df:
        df["dive_end"] = df["dive_start"] + pd.to_timedelta(pd.to_numeric(df["duration_s"], errors="coerce"),
                                                            unit="s")
    return df


def read_movebank_dives(path, keep=()):
    d = pd.read_csv(path, low_memory=False)
    out = pd.DataFrame(dict(uid=d["animal-id"].astype(str),
                            dive_start=pd.to_datetime(d["DiveDateStart"], format="%m/%d/%Y %H:%M:%S",
                                                      errors="coerce"),
                            dive_end=pd.to_datetime(d["DiveDateEnd"], format="%m/%d/%Y %H:%M:%S", errors="coerce"),
                            duration_s=pd.to_numeric(d["DiveDuration"], errors="coerce") * 60.0,
                            max_depth_m=pd.to_numeric(d["MaxDiveDepth"], errors="coerce"),
                            n_lunges=pd.to_numeric(d.get("NumLunges"), errors="coerce"),
                            latitude=pd.to_numeric(d["Lat"], errors="coerce"),
                            longitude=pd.to_numeric(d["Lon"], errors="coerce")))
    if "BoutIndicator" in d:      # per-animal lunge-feeding bout number (0 = dive outside a bout; bouts CSV keys)
        out["bout_id"] = pd.to_numeric(d["BoutIndicator"], errors="coerce").fillna(0).astype(int).to_numpy()
    for k in keep:
        if k in d:
            out[k] = d[k].to_numpy()
    return out


def read_smru_dives(path, keep=(), columns=None):
    d = pd.read_csv(path, low_memory=False)
    if columns:                   # e.g. slimmingDive_filtered-drift-rates.csv: {ref: id, Date: date, NDE: dr}
        d = d.rename(columns=dict(columns))
    ren = dict(id="uid", date="dive_start", dive_dur="duration_s", max_dep="max_depth_m", surf_dur="post_dive_s",
               bot_time="bottom_time_s", desc_rate="desc_rate", asc_rate="asc_rate", dr="drift_rate", lat="latitude",
               lon="longitude")
    out = d.rename(columns={k: v for k, v in ren.items() if k in d})
    out["dive_start"] = pd.to_datetime(out["dive_start"], errors="coerce", utc=True).dt.tz_localize(None)
    out["uid"] = out["uid"].astype(str)
    if "duration_s" in out:
        out["dive_end"] = out["dive_start"] + pd.to_timedelta(pd.to_numeric(out["duration_s"], errors="coerce"),
                                                              unit="s")
    return out[[c for c in out.columns if c in DIVE_COLUMNS or c in keep]]


def canonical(df, keep=()):
    for c in DIVE_COLUMNS:
        if c not in df:
            df[c] = pd.NA
    extra = [c for c in keep if c in df and c not in DIVE_COLUMNS]
    return df[DIVE_COLUMNS + extra].dropna(subset=["dive_start"]).sort_values(["uid", "dive_start"]).reset_index(
        drop=True)


def join_nearest_track(dives, tracks, tol_h=3.0):
    """Fill dive latitude / longitude (where missing) from the nearest-in-time track fix of the same uid; adds
    track_dt_h. Rows farther than tol_h from any fix keep NA."""
    out = []
    tr = tracks[["uid", "timestamp", "latitude", "longitude"]].dropna().sort_values("timestamp")
    for uid, g in dives.sort_values("dive_start").groupby("uid", sort=False):
        t = tr[tr["uid"] == uid]
        if t.empty:
            g = g.assign(track_dt_h=np.nan)
            out.append(g)
            continue
        m = pd.merge_asof(g, t.rename(columns={"timestamp": "_t", "latitude": "_lat", "longitude": "_lon"})
                          .drop(columns="uid"), left_on="dive_start", right_on="_t", direction="nearest",
                          tolerance=pd.Timedelta(hours=tol_h))
        m["track_dt_h"] = (m["dive_start"] - m["_t"]).abs().dt.total_seconds() / 3600.0
        for a, b in (("latitude", "_lat"), ("longitude", "_lon")):
            m[a] = pd.to_numeric(m[a], errors="coerce").fillna(m[b])
        out.append(m.drop(columns=["_t", "_lat", "_lon"]))
    return pd.concat(out, ignore_index=True) if out else dives


def daily_drift(dives, column="drift_rate", window_days=5):
    d = dives.dropna(subset=[column]).copy()
    if d.empty:
        return pd.DataFrame()
    d["date"] = d["dive_start"].dt.floor("D")
    g = d.groupby(["uid", "date"])[column].agg(dr_median="median", n_drift="size").reset_index()
    parts = []
    for uid, x in g.groupby("uid", sort=False):
        x = x.set_index("date").asfreq("D")
        x["uid"] = uid
        x[f"dr_{window_days}d"] = x["dr_median"].rolling(window_days, min_periods=min(window_days, max(1, window_days // 2)),
                                                         center=True).median()
        x[f"ddr_{window_days}d"] = x[f"dr_{window_days}d"].diff()
        parts.append(x.reset_index())
    return pd.concat(parts, ignore_index=True)


READERS = {"nes_tdr": read_nes_tdr, "movebank_dives": read_movebank_dives, "smru_dives": read_smru_dives}


def run(cfg, force=False):
    did, out_dir = cfg["dataset_id"], cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    man_path = os.path.join(out_dir, f"{did}_dives_manifest.json")
    src = cfg["source"]
    paths, missing = resolve_paths(src.get("paths") or src.get("path"))
    if not paths:
        print(f"WARNING: {did}: no dive files available; nothing written")
        return None
    files = [file_record(p) for p in paths]
    sha = hashlib.sha256(json.dumps({k: cfg.get(k) for k in ("source", "drift", "keep_columns", "tracks_manifest",
                                                             "join_tolerance_h", "uid_pattern")}, sort_keys=True,
                                    default=str).encode()).hexdigest()[:16]
    if os.path.exists(man_path) and not force:
        old = read_manifest(man_path)
        if old.get("settings_sha") == sha and sorted(r["sha256"] for r in old["source_files"]) == \
                sorted(r["sha256"] for r in files) and os.path.exists(old.get("dives", "")):
            print(f"{did}: up to date ({man_path})")
            return old
    keep = tuple(cfg.get("keep_columns") or ())
    fmt = src.get("format", "nes_tdr")
    frames = []
    for p in paths:
        try:
            if fmt == "nes_tdr":
                frames.append(read_nes_tdr(p, src.get("group", "TDR1"), keep))
            elif fmt == "smru_dives":
                frames.append(read_smru_dives(p, keep, src.get("columns")))
            else:
                frames.append(READERS[fmt](p, keep))
        except Exception as e:  # noqa: BLE001 - warn and continue
            print(f"WARNING: could not read {p}: {e}")
    if not frames:
        print(f"WARNING: {did}: every dive file failed to read")
        return None
    dives = canonical(pd.concat(frames, ignore_index=True), keep)
    if cfg.get("uid_pattern"):
        dives = dives[dives["uid"].str.contains(cfg["uid_pattern"], regex=True)].reset_index(drop=True)
    if cfg.get("tracks_manifest"):
        tm = read_manifest_or_warn(cfg["tracks_manifest"], "dives join")
        if tm is not None:
            dives = join_nearest_track(dives, read_tracks(tm["tracks"]), float(cfg.get("join_tolerance_h", 3)))
    dives_path = os.path.join(out_dir, f"{did}_dives.parquet")
    dives.to_parquet(dives_path, index=False)
    daily_path = None
    if cfg.get("drift"):
        dc = cfg["drift"]
        daily = daily_drift(dives, dc.get("column", "drift_rate"), int(dc.get("window_days", 5)))
        if daily.empty:
            print(f"WARNING: {did}: no drift-rate values in column {dc.get('column', 'drift_rate')}; no daily table")
        else:
            daily_path = os.path.join(out_dir, f"{did}_daily.parquet")
            daily.to_parquet(daily_path, index=False)
    man = dict(dataset_id=did, dives=os.path.abspath(dives_path), daily=daily_path, source_files=files,
               missing_sources=missing, settings_sha=sha, n_dives=int(len(dives)),
               n_individuals=int(dives["uid"].nunique()), capabilities=dict(dive_records=True, timestamps=True),
               created=now_utc(), code_versions=code_versions())
    write_manifest(man_path, man)
    print(f"{did}: {man['n_dives']} dives, {man['n_individuals']} individuals -> {dives_path}")
    return man


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        run(yaml.safe_load(f), a.force)


if __name__ == "__main__":
    main()
