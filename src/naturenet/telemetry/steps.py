"""
Regular-interval step tables (step length, turning angle, time, covariates) for the step-HMM workflow.

Two sources share one table layout, so coordinate-free published tables and georeferenced tracks are fitted and
scored the same way (naturenet.models.hmm.step_hmm):

1. Coordinate-free tables, e.g. the Washington Predator-Prey Project HMM inputs (Bassing et al. 2024, Ecology,
   doi:10.5061/dryad.kh1893292, crwOut_ALL_wCovs_for_pub.RData: 14 data frames, one per species x season x area,
   4 h crawlWrap-regularised steps, no coordinates)::

       python -m naturenet.telemetry.steps rdata -y config/telemetry/wppp_steps.yaml

2. Georeferenced tracks (any ingest manifest + audit export at the same timestep)::

       python -m naturenet.telemetry.steps tracks -y config/telemetry/steps_washington_coyotes.yaml

Config (rdata)::

    source: {rdata: /data/.../crwOut_ALL_wCovs_for_pub.RData, object: crwOut_ALL}   # object: null = first list
    names: [md_smr, md_wtr, ...]       # list order when the R list is unnamed (Bassing script 4 order)
    species: {md: {dataset_id: wppp_mule_deer, species: Odocoileus hemionus}, ...}
    citation: {doi: 10.5061/dryad.kh1893292, ...}
    timestep_h: 4
    out_dir: /data/.../telemetry/wppp_steps

Config (tracks)::

    manifest: /data/.../washington_coyotes_manifest.json
    movement_csv: /data/.../washington_coyotes_movement_4h.csv     # audit export (regular timestep)
    timestep_h: 4
    tolerance: 0.2                     # |dt - timestep| <= tolerance * timestep keeps a step in its burst
    min_burst_steps: 3
    study_areas: {OK: {lon: [-121.2, -119.0]}, NE: {lon: [-119.0, -116.5]}}   # optional StudyArea column
    seasons: {Summer: [7, 8, 9], Winter: [12, 1, 2]}                          # Bassing seasons; others dropped
                                                                               # unless keep_other_months: true
    environment:                       # optional: covariates at the step end point (SceneStack, past_only)
      scene_index_csv: ..., env_meta_json: ..., mode: past_only, max_age_days: 16, channels: [...]
    dataset_id: washington_coyotes_steps
    out_dir: /data/.../telemetry/washington_coyotes

Each dataset gets ``<dataset_id>_steps.parquet`` (CSV fallback) and ``<dataset_id>_steps_manifest.json`` with
capabilities ``step_metrics``, ``ordered_trajectories``, ``timestamps`` (and ``georeferenced_locations`` only for
tracks). Canonical columns: dataset_id, species, uid (animal), track_id (burst), timestamp, step_m, angle,
season, study_area, hour, daytime, then covariates. Existing outputs are reused unless --force; a missing source
warns and exits 0 without outputs (the launcher marks the job incomplete and retries it later).
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import yaml

from .provenance import code_versions, file_record, now_utc
from .schema import read_manifest, read_manifest_or_warn, require, write_manifest

STEP_COLUMNS = ["dataset_id", "species", "uid", "track_id", "timestamp", "step_m", "angle", "season", "study_area",
                "hour", "daytime"]
# Bassing et al. 2024 script 4: order of crwOut_ALL (predators: study area then season)
BASSING_NAMES = ["md_smr", "md_wtr", "elk_smr", "elk_wtr", "wtd_smr", "wtd_wtr", "coug_smr_OK", "coug_wtr_OK",
                 "coug_smr_NE", "coug_wtr_NE", "wolf_smr_OK", "wolf_wtr_OK", "wolf_smr_NE", "wolf_wtr_NE"]
# Bassing column -> canonical
BASSING_COLUMNS = {"AnimalID": "uid", "ID": "track_id", "time": "timestamp", "step": "step_m", "angle": "angle",
                   "Season": "season", "StudyArea": "study_area", "hour": "hour", "daytime": "daytime"}
STEP_CAPS = dict(step_metrics=True, ordered_trajectories=True, timestamps=True)


# ------------------------------------------------------------------------------------------------ RData reading
def _frames_from_rdata_py(path, obj=None):
    import rdata  # pure-Python RData reader (pip install rdata); handles lists of data frames

    def data_frame(obj, attrs):             # scale() leaves n x 1 matrix columns, which pandas refuses
        obj = {k: np.asarray(v).reshape(-1) if getattr(v, "ndim", 1) == 2 and v.shape[1] == 1 else v
               for k, v in obj.items()}
        return rdata.conversion.dataframe_constructor(obj, attrs)

    conv = rdata.read_rda(path, constructor_dict={**rdata.conversion.DEFAULT_CLASS_MAP, "data.frame": data_frame})
    if obj is None:
        obj = next(iter(conv))
    val = conv[obj]
    if isinstance(val, pd.DataFrame):
        return {obj: val}
    if isinstance(val, dict):
        return {str(k): _as_frame(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_as_frame(v) for v in val]
    raise TypeError(f"{path}:{obj} is a {type(val).__name__}, not a data frame or list of data frames")


def _as_frame(v):
    if isinstance(v, pd.DataFrame):
        return v
    if isinstance(v, dict):             # crwData-like list: take its first data frame (crwPredict)
        for k in ("crwPredict", "data"):
            if isinstance(v.get(k), pd.DataFrame):
                return v[k]
        return pd.DataFrame({k: np.asarray(x) for k, x in v.items() if np.ndim(x) == 1})
    raise TypeError(f"cannot convert {type(v).__name__} to a data frame")


R_EXPORT = r'''
args <- commandArgs(trailingOnly = TRUE)
e <- new.env(); nm <- load(args[1], envir = e)
obj <- if (length(args) >= 3 && nzchar(args[3])) args[3] else nm[1]
x <- get(obj, envir = e)
if (is.data.frame(x)) x <- setNames(list(x), obj)
nms <- names(x); if (is.null(nms)) nms <- sprintf("item%02d", seq_along(x))
for (i in seq_along(x)) {
  d <- x[[i]]
  if (!is.data.frame(d) && !is.null(d$crwPredict)) d <- d$crwPredict
  d <- as.data.frame(lapply(as.data.frame(d), function(v) if (is.factor(v)) as.character(v) else as.vector(v)))
  if ("time" %in% names(d)) d$time <- format(as.POSIXct(d$time), "%Y-%m-%d %H:%M:%S", tz = "UTC")
  write.csv(d, file.path(args[2], sprintf("%02d__%s.csv", i, nms[i])), row.names = FALSE)
}
'''


def _frames_from_rdata_r(path, obj=None):
    rs = shutil.which("Rscript")
    if rs is None:
        raise RuntimeError("Rscript not found")
    with tempfile.TemporaryDirectory() as td:
        script = os.path.join(td, "export.R")
        with open(script, "w") as f:
            f.write(R_EXPORT)
        subprocess.run([rs, script, path, td, obj or ""], check=True)
        out = {}
        for fn in sorted(os.listdir(td)):
            m = re.match(r"\d+__(.+)\.csv$", fn)
            if m:
                out[m.group(1)] = pd.read_csv(os.path.join(td, fn), low_memory=False)
    names = list(out)
    return out if not all(re.match(r"item\d+$", n) for n in names) else [out[n] for n in names]


def read_rdata_frames(path, obj=None, names=None):
    """{name: DataFrame} from an RData data frame / list of data frames (python ``rdata`` first, then Rscript)."""
    errs = []
    for reader in (_frames_from_rdata_py, _frames_from_rdata_r):
        try:
            got = reader(path, obj)
            break
        except Exception as e:  # noqa: BLE001 - try the next reader
            errs.append(f"{reader.__name__}: {e}")
    else:
        raise RuntimeError(f"could not read {path} ({'; '.join(errs)}). Needs the python 'rdata' package "
                           f"({sys.executable} -m pip install rdata) or R.")
    if isinstance(got, list):
        names = list(names or BASSING_NAMES)
        if len(names) != len(got):
            raise ValueError(f"{path}: {len(got)} unnamed data frames but {len(names)} names configured")
        got = dict(zip(names, got))
    return got


# ------------------------------------------------------------------------------------------------ canonical table
def table_code(name, codes):
    """Species code in an R table name: 'md_smr', 'mdData_smr' and 'crwOut_MD_smr' -> 'md'; None if there is none."""
    for part in re.split(r"[_.\s]+", str(name)):
        c = re.sub(r"data$", "", part.lower())
        if c in codes:
            return c
    return None


def _timestamps(s):
    """R POSIXct read by ``rdata`` arrives as seconds since 1970 (UTC); the R export and CSVs arrive as text."""
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_datetime(s, unit="s", errors="coerce")
    return pd.to_datetime(s, errors="coerce")


def _season_label(s):
    s = str(s)
    return "Summer" if s.lower().startswith(("summer", "smr")) else "Winter" if s.lower().startswith(("winter", "wtr")) \
        else s


def canonical_steps(df, dataset_id, species, extra_map=None):
    d = df.rename(columns={**BASSING_COLUMNS, **(extra_map or {})}).copy()
    for c in ("uid", "track_id", "timestamp", "step_m", "angle"):
        if c not in d.columns:
            raise ValueError(f"{dataset_id}: step table has no {c!r} column (have {list(d.columns)[:25]})")
    d["dataset_id"] = dataset_id
    d["species"] = species
    d["uid"] = d["uid"].astype(str)
    d["track_id"] = d["track_id"].astype(str)
    d["timestamp"] = _timestamps(d["timestamp"])
    d["step_m"] = pd.to_numeric(d["step_m"], errors="coerce")
    d["angle"] = pd.to_numeric(d["angle"], errors="coerce")
    if "season" in d:
        if "season_id" not in d:
            d["season_id"] = d["season"].astype(str)
        d["season"] = d["season"].map(_season_label)
    else:
        d["season"] = pd.NA
    if "study_area" not in d:
        d["study_area"] = pd.NA
    if "hour" not in d:
        d["hour"] = d["timestamp"].dt.hour
    if "daytime" not in d:
        d["daytime"] = pd.NA
    for c in ("daytime", "SnowCover"):
        if c in d and not pd.api.types.is_numeric_dtype(d[c]):
            d[c] = pd.to_numeric(d[c], errors="coerce")
    rest = [c for c in d.columns if c not in STEP_COLUMNS]
    d = d[STEP_COLUMNS + rest].sort_values(["uid", "track_id", "timestamp"]).reset_index(drop=True)
    return d


def _write(df, stub):
    try:
        df.to_parquet(stub + ".parquet", index=False)
        return stub + ".parquet"
    except Exception as e:  # noqa: BLE001 - pyarrow missing
        print(f"WARNING: parquet unavailable ({e}); writing CSV")
        df.to_csv(stub + ".csv", index=False)
        return stub + ".csv"


def read_steps(path):
    df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path, low_memory=False)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["uid"] = df["uid"].astype(str)
    df["track_id"] = df["track_id"].astype(str)
    return df


def _summary(df):
    return dict(n_steps=int(df["step_m"].notna().sum()), n_rows=int(len(df)), n_individuals=int(df["uid"].nunique()), n_tracks=int(df["track_id"].nunique()),
                n_step_zero=int((df["step_m"] == 0).sum()), n_step_missing=int(df["step_m"].isna().sum()),
                seasons=sorted(map(str, df["season"].dropna().unique())),
                study_areas=sorted(map(str, df["study_area"].dropna().unique())),
                time_range=[str(df["timestamp"].min()), str(df["timestamp"].max())])


def _manifest(out_dir, did, species, df, caps, citation, sources, extra=None):
    path = _write(df, os.path.join(out_dir, f"{did}_steps"))
    man = dict(dataset_id=did, species=species, citation=citation or {}, steps=os.path.abspath(path),
               source_files=sources, capabilities=dict(caps), summary=_summary(df),
               covariates=[c for c in df.columns if c not in STEP_COLUMNS and c != "season_id"],
               created=now_utc(), code_versions=code_versions(), **(extra or {}))
    write_manifest(os.path.join(out_dir, f"{did}_steps_manifest.json"), man)
    print(f"{did}: {man['summary']['n_steps']} steps, {man['summary']['n_individuals']} individuals -> {path}")
    return man


# ------------------------------------------------------------------------------------------------ source 1: RData
def run_rdata(cfg, force=False):
    src = cfg["source"]
    path = src["rdata"]
    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    sp = cfg["species"]
    mans = {code: os.path.join(out_dir, f"{v['dataset_id']}_steps_manifest.json") for code, v in sp.items()}
    if not os.path.exists(path):
        print(f"WARNING: step-table source not found, nothing written: {path}")
        return None
    rec = file_record(path)
    if not force and all(os.path.exists(m) and read_manifest(m).get("source_files", [{}])[0].get("sha256")
                         == rec["sha256"] for m in mans.values()):
        print(f"up to date: {sorted(mans.values())}")
        return {c: read_manifest(m) for c, m in mans.items()}
    frames = read_rdata_frames(path, src.get("object"), cfg.get("names"))
    by_code = {}
    for name, df in frames.items():
        code = table_code(name, sp)
        if code is None:
            print(f"WARNING: {name}: no species code from config.species {sorted(sp)} in the table name; skipped")
            continue
        df = df.copy()
        if "Season" not in df and re.search(r"_(smr|wtr)", name, re.I):
            df["Season"] = "Summer" if "_smr" in name.lower() else "Winter"
        if "StudyArea" not in df:
            m = re.search(r"_(NE|OK)$", name)
            df["StudyArea"] = m.group(1) if m else pd.NA
        df["source_table"] = name
        by_code.setdefault(code, []).append(df)
    if not by_code:
        raise ValueError(f"{path}: no table matches config.species {sorted(sp)}; tables are {list(frames)}")
    out = {}
    for code, parts in by_code.items():
        v = sp[code]
        df = canonical_steps(pd.concat(parts, ignore_index=True), v["dataset_id"], v.get("species"))
        out[code] = _manifest(out_dir, v["dataset_id"], v.get("species"), df, STEP_CAPS, cfg.get("citation"), [rec],
                              dict(timestep_h=cfg.get("timestep_h"), source_tables=sorted(set(df["source_table"]))))
    for code in set(sp) - set(by_code):
        print(f"WARNING: no table for species code {code!r} in {path}")
    return out


# ------------------------------------------------------------------------------------------------ source 2: tracks
def _haversine_bearing(lat, lon):
    from naturenet.models.ssf.candidates import bearings_and_steps
    d_km, b = bearings_and_steps(lat, lon)
    return d_km * 1000.0, b


def steps_from_tracks(tr, timestep_h, tolerance=0.2, min_burst_steps=3):
    """Regular-interval bursts -> one row per fix with the step that ENDS at it and the turn at its start fix."""
    dt_ok = float(tolerance) * float(timestep_h)
    rows = []
    for uid, g in tr.sort_values(["uid", "timestamp"]).groupby("uid", sort=False):
        t = pd.to_datetime(g["timestamp"]).to_numpy()
        lat, lon = g["latitude"].to_numpy(float), g["longitude"].to_numpy(float)
        if len(g) < 2:
            continue
        dth = np.diff(t).astype("timedelta64[s]").astype(float) / 3600.0
        brk = np.abs(dth - timestep_h) > dt_ok                 # new burst after a bad interval
        burst = np.concatenate([[0], np.cumsum(brk)])
        d_m, bear = _haversine_bearing(lat, lon)
        step = np.concatenate([[np.nan], d_m])
        step[1:][brk] = np.nan
        turn = np.full(len(g), np.nan)
        dd = (bear[1:] - bear[:-1] + np.pi) % (2 * np.pi) - np.pi
        ok = ~brk[1:] & ~brk[:-1]
        turn[2:][ok] = dd[ok]
        turn[2:][ok & (d_m[1:] == 0)] = np.nan                # undefined after/before a zero step
        turn[2:][ok & (d_m[:-1] == 0)] = np.nan
        df = pd.DataFrame(dict(uid=str(uid), timestamp=t, latitude=lat, longitude=lon, step_m=step, angle=turn,
                               burst=burst))
        # the first fix of each burst carries no step; keep it as the start (momentuHMM convention: NA step)
        first = np.r_[True, brk]
        df.loc[first, ["step_m", "angle"]] = np.nan
        n_steps = df.groupby("burst")["step_m"].transform(lambda s: s.notna().sum())
        df = df[n_steps >= min_burst_steps]
        df["track_id"] = df["uid"] + "_" + df["burst"].astype(str)
        rows.append(df.drop(columns="burst"))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["uid", "timestamp", "latitude", "longitude", "step_m", "angle", "track_id"])


def _assign(df, cfg):
    sa = cfg.get("study_areas") or {}
    df["study_area"] = pd.NA
    for name, box in sa.items():
        m = pd.Series(True, index=df.index)
        if "lon" in box:
            m &= df["longitude"].between(*box["lon"])
        if "lat" in box:
            m &= df["latitude"].between(*box["lat"])
        df.loc[m & df["study_area"].isna(), "study_area"] = name
    ref = cfg.get("study_area_from")       # per-animal site from deployment data overrides the boxes
    if ref:
        import glob
        hits = sorted(glob.glob(os.path.expanduser(str(ref.get("csv", "")))))   # globs allowed
        if hits:
            r = pd.read_csv(hits[0])
            site = r.set_index(ref.get("id_col", "animal-id"))[ref.get("col", "study-site")].astype(str)
            site = site[~site.index.duplicated()].map(lambda v: (ref.get("map") or {}).get(v, v))
            hit = df["uid"].astype(str).map(site)
            df.loc[hit.notna(), "study_area"] = hit[hit.notna()]
            if hit.isna().any():
                print(f"WARNING: {df.loc[hit.isna(), 'uid'].nunique()} animals not in {ref['csv']}; "
                      "their study area comes from the lon / lat boxes")
        else:
            print(f"WARNING: study_area_from csv not found ({ref.get('csv')}); using the lon / lat boxes")
    seasons = cfg.get("seasons")
    if seasons:
        mon = pd.to_datetime(df["timestamp"]).dt.month
        df["season"] = pd.NA
        for name, months in seasons.items():
            df.loc[mon.isin(months), "season"] = name
        if not cfg.get("keep_other_months", False):
            df = df[df["season"].notna()]
        # Bassing season id (Summer18, Winter1819 ...): winter Dec belongs to the next year's pair
        yr = pd.to_datetime(df["timestamp"]).dt.year
        y0 = np.where(pd.to_datetime(df["timestamp"]).dt.month == 12, yr, yr - 1)
        df["season_id"] = np.where(df["season"] == "Summer", "Summer" + (yr % 100).astype(str).str.zfill(2),
                                   "Winter" + pd.Series(y0 % 100, index=df.index).astype(str).str.zfill(2)
                                   + pd.Series((y0 + 1) % 100, index=df.index).astype(str).str.zfill(2))
    return df


def daytime_flag(ts, lat, lon):
    """1 = daylight (solar elevation > 0, NOAA approximation). The Dryad tables code the reverse (1 = night), kept as
    published so refits can be compared with the paper: ``daytime`` coefficients have opposite signs in wa_* and wppp_*."""
    t = pd.to_datetime(ts)
    doy = t.dt.day_of_year.to_numpy()
    hr = (t.dt.hour + t.dt.minute / 60.0).to_numpy()           # UTC
    g = 2 * np.pi / 365.0 * (doy - 1 + (hr - 12) / 24.0)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))
    tst = hr * 60 + eqt + 4 * np.asarray(lon, float)
    ha = np.deg2rad(tst / 4 - 180)
    la = np.deg2rad(np.asarray(lat, float))
    cosz = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    return (cosz > 0).astype(float)


def run_tracks(cfg, force=False):
    did = cfg["dataset_id"]
    out_dir = cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    mp = os.path.join(out_dir, f"{did}_steps_manifest.json")
    if os.path.exists(mp) and not force:
        print(f"exists: {mp}")
        return read_manifest(mp)
    tm = read_manifest_or_warn(cfg.get("manifest"), "step table")
    if tm is None:
        return None
    require(tm, needs=("ordered_trajectories", "timestamps", "georeferenced_locations"))
    mv = cfg.get("movement_csv")
    if not mv or not os.path.exists(mv):
        print(f"WARNING: step table: movement_csv not found, skipping: {mv} (run the audit export first)")
        return None
    tr = pd.read_csv(mv, parse_dates=["timestamp"])
    tr["uid"] = tr["uid"].astype(str)
    st = steps_from_tracks(tr, float(cfg["timestep_h"]), float(cfg.get("tolerance", 0.2)),
                           int(cfg.get("min_burst_steps", 3)))
    st = _assign(st, cfg)
    tz = cfg.get("local_timezone", "America/Los_Angeles")
    st["hour"] = pd.to_datetime(st["timestamp"]).dt.tz_localize("UTC").dt.tz_convert(tz).dt.hour
    st["daytime"] = daytime_flag(st["timestamp"], st["latitude"], st["longitude"])
    env = cfg.get("environment")
    future = None
    if env:
        if os.path.exists(env["scene_index_csv"]) and os.path.exists(env["env_meta_json"]):
            from naturenet.environment.scene_stack import SceneStack
            from naturenet.models.ssf.candidates import annotate
            stack = SceneStack(env["scene_index_csv"], env["env_meta_json"], mode=env.get("mode", "past_only"),
                               max_age_days=env.get("max_age_days"),
                               composite_window_days=env.get("composite_window_days"))
            st = annotate(st, stack, env.get("channels"), time_col="timestamp")
            if "_future_info" in st:
                future = float(st["_future_info"].mean())
        else:
            print("WARNING: environment scenes missing; writing a step table without environmental covariates")
    df = canonical_steps(st, did, tm.get("species"))
    caps = dict(STEP_CAPS, georeferenced_locations=True)
    return _manifest(out_dir, did, tm.get("species"), df, caps, tm.get("citation"), [file_record(mv)],
                     dict(timestep_h=cfg["timestep_h"], source_manifest=cfg["manifest"], future_info_frac=future))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", choices=["rdata", "tracks"])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    (run_rdata if a.source == "rdata" else run_tracks)(cfg, force=a.force)


if __name__ == "__main__":
    main()
