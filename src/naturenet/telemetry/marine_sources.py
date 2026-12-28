"""
Readers for marine telemetry formats that are not Movebank CSVs. Each returns a frame with the canonical columns
(uid, timestamp, latitude, longitude, sensor_type) plus the raw location-error inputs used by
naturenet.telemetry.location_error (lc_raw, semi_major_src, semi_minor_src, err_orient_src, x_se_km, y_se_km).

  nes_netcdf   Costa et al. northern elephant seal archive (Dryad 10.7291/D10D61 Level 1-2, 10.7291/D18D7W Level 3):
               one <TOPPID>_TrackTDR_{RawCurated,Processed}.nc per deployment, netCDF-4 groups written from MATLAB.
               group: CURATED_LOCATIONS (Level 2; merged Argos + GPS, trimmed to time at sea; LOC_CLASS,
               SEMI_MAJ_AXIS, SEMI_MIN_AXIS, ELLIPSE_ORIENTATION), RAW_ARGOS, RAW_GPS, or TRACK (Level 3 state-space
               track; X_SE / Y_SE in World Mercator km).
  smru_diag    SMRU / MEOP Argos diag table (Green et al. 2025 SES loc_all_raw_pre-qc.txt): ref, d_date, lq (3..-9),
               semi_major_axis, semi_minor_axis, ellipse_orientation.
  ssm_csv      aniMotum fitted / predicted locations (id, date, lon, lat, x.se, y.se in Mercator km).

Inspect an unfamiliar file before writing a config::

    python -m naturenet.telemetry.marine_sources inspect /data/.../2004001_TrackTDR_RawCurated.nc
"""
from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

MATLAB_EPOCH_OFFSET = 719529.0          # datenum of 1970-01-01
NES_GROUP_COLUMNS = {
    "CURATED_LOCATIONS": dict(DATE="timestamp", LAT="latitude", LON="longitude", LOC_CLASS="lc_raw",
                              SEMI_MAJ_AXIS="semi_major_src", SEMI_MIN_AXIS="semi_minor_src",
                              ELLIPSE_ORIENTATION="err_orient_src"),
    "RAW_ARGOS": dict(DATE="timestamp", LAT="latitude", LON="longitude", LAT1="latitude", LON1="longitude",
                      CLASS="lc_raw", SEMIMAJOR="semi_major_src",
                      SEMIMINOR="semi_minor_src", EOR="err_orient_src", PTT="ptt"),
    "RAW_GPS": dict(DATE="timestamp", TIME="_time", LAT="latitude", LON="longitude", NUM_SATELLITES="n_satellites"),
    "TRACK": dict(DATE="timestamp", LAT="latitude", LON="longitude", X_SE="x_se_km", Y_SE="y_se_km", U="u", V="v",
                  S="s"),
}
TOPPID_RE = re.compile(r"(\d{7})")


def _open_nc(path):
    try:
        import netCDF4
        return netCDF4.Dataset(path, "r")
    except ImportError:
        import h5netcdf.legacyapi as h5
        return h5.Dataset(path, "r")


def _values(var):
    """netCDF variable -> 1-D numpy array (char arrays joined to strings, fill values -> NaN)."""
    a = var[:]
    if np.ma.isMaskedArray(a):
        a = a.filled(np.nan) if a.dtype.kind == "f" else a.filled(a.fill_value if a.dtype.kind != "S" else b"")
    a = np.asarray(a)
    if a.dtype.kind in "SU" and a.ndim == 2:       # MATLAB char matrix (n, strlen)
        a = np.array([b"".join(r).decode(errors="ignore").strip() if a.dtype.kind == "S" else "".join(r).strip()
                      for r in a])
    elif a.dtype.kind == "S":
        a = np.char.decode(a, errors="ignore")
    if a.ndim == 2 and 1 in a.shape:
        a = a.ravel()
    return a


def decode_time(values, units=None):
    """CF 'units since', MATLAB datenum, Unix seconds or date strings -> pandas datetime (UTC, naive)."""
    v = np.asarray(values)
    if v.dtype.kind in "OUS":
        return pd.to_datetime(pd.Series(v).astype(str), errors="coerce", utc=True).dt.tz_localize(None)
    v = v.astype(float)
    if units and "since" in str(units):
        m = re.match(r"\s*(\w+)\s+since\s+(.+)", str(units))
        unit = {"days": "D", "day": "D", "hours": "h", "hour": "h", "minutes": "min", "seconds": "s",
                "second": "s"}.get(m.group(1).lower(), "D")
        base = pd.Timestamp(m.group(2).strip().replace("T", " ").rstrip("Z").split("+")[0])
        return pd.Series(base + pd.to_timedelta(v, unit=unit))
    finite = v[np.isfinite(v)]
    med = float(np.median(finite)) if finite.size else 0.0
    if 6.0e5 < med < 8.0e5:                       # MATLAB datenum (days since year 0)
        return pd.Series(pd.to_datetime((v - MATLAB_EPOCH_OFFSET) * 86400.0, unit="s", errors="coerce"))
    if med > 1e8:                                 # Unix seconds
        return pd.Series(pd.to_datetime(v, unit="s", errors="coerce"))
    raise ValueError(f"cannot decode times (median {med}); set source.time_units")


def time_of_day(values):
    """'HH:MM:SS', date-time strings or day fractions -> timedelta since midnight."""
    v = np.asarray(values)
    if v.dtype.kind in "OUS":
        t = pd.Series(v).astype(str).str.extract(r"(\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?").astype(float).fillna({2: 0.0})
        return pd.to_timedelta(t[0] * 3600 + t[1] * 60 + t[2], unit="s")
    return pd.Series(pd.to_timedelta(np.mod(v.astype(float), 1.0) * 86400.0, unit="s"))


def toppid_from_path(path):
    m = TOPPID_RE.search(os.path.basename(path))
    return m.group(1) if m else os.path.splitext(os.path.basename(path))[0]


def read_nes_netcdf(path, group="CURATED_LOCATIONS", columns=None, time_units=None, gps_classes=("G", "GPS")):
    """One NES deployment file -> canonical frame (uid = TOPPID)."""
    cmap = dict(NES_GROUP_COLUMNS.get(group, {}))
    cmap.update(columns or {})
    with _open_nc(path) as ds:
        if group not in ds.groups:
            raise KeyError(f"{path}: no group {group!r}; groups {list(ds.groups)}")
        g = ds.groups[group]
        cols, units = {}, None
        for src, dst in cmap.items():
            if src in g.variables:
                cols[dst] = _values(g.variables[src])
                if dst == "timestamp":
                    units = getattr(g.variables[src], "units", None)
        attrs = {k: ds.getncattr(k) for k in ds.ncattrs()}
    n = max((len(v) for v in cols.values()), default=0)
    if group == "RAW_GPS" and "latitude" in cols:      # DATE has the length of RAW_ARGOS there, the rest its own
        n = len(cols["latitude"])
    if "timestamp" not in cols or n == 0 or len(cols["timestamp"]) == 0:
        raise ValueError(f"{path}:{group}: no DATE variable / empty group")
    df = pd.DataFrame({k: pd.Series(v[:n]) for k, v in cols.items()})
    df["timestamp"] = decode_time(df["timestamp"].to_numpy(), time_units or units).to_numpy()
    if "_time" in df:                                   # RAW_GPS: DATE is the day, TIME the time of day
        if (df["timestamp"].dropna() == df["timestamp"].dropna().dt.normalize()).all():
            df["timestamp"] += time_of_day(df["_time"].to_numpy())
        df = df.drop(columns="_time")
    df["uid"] = str(attrs.get("TOPPID", toppid_from_path(path)))
    if group == "RAW_GPS":
        df["sensor_type"] = "gps"
        df["lc_raw"] = "G"
    elif group == "TRACK":
        df["sensor_type"] = "ssm"
    else:
        lc = df.get("lc_raw", pd.Series([""] * len(df))).astype(str).str.strip().str.upper()
        df["sensor_type"] = np.where(lc.isin({c.upper() for c in gps_classes}), "gps", "argos-doppler-shift")
    for c in ("semi_major_src", "semi_minor_src", "err_orient_src"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["deployment_id"] = df["uid"]
    return df


def read_smru_diag(path, columns=None):
    df = pd.read_csv(path, low_memory=False)
    ren = dict(ref="uid", d_date="timestamp", lq="lc_raw", lat="latitude", lon="longitude",
               semi_major_axis="semi_major_src", semi_minor_axis="semi_minor_src",
               ellipse_orientation="err_orient_src", ptt="deployment_id")
    ren.update(columns or {})
    df = df.rename(columns={k: v for k, v in ren.items() if k in df.columns})
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True).dt.tz_localize(None)
    df["sensor_type"] = "argos-doppler-shift"
    return df


def read_ssm_csv(path, columns=None):
    df = pd.read_csv(path, low_memory=False)
    ren = {"id": "uid", "date": "timestamp", "lon": "longitude", "lat": "latitude", "x.se": "x_se_km",
           "y.se": "y_se_km"}
    ren.update(columns or {})
    df = df.rename(columns={k: v for k, v in ren.items() if k in df.columns})
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True).dt.tz_localize(None)
    df["sensor_type"] = "ssm"
    return df


READERS = {"nes_netcdf": read_nes_netcdf, "smru_diag": read_smru_diag, "ssm_csv": read_ssm_csv}


def read_marine(path, fmt, src_cfg):
    """Dispatch used by naturenet.telemetry.ingest.read_source."""
    if fmt == "nes_netcdf":
        return read_nes_netcdf(path, src_cfg.get("group", "CURATED_LOCATIONS"), src_cfg.get("columns"),
                               src_cfg.get("time_units"))
    return READERS[fmt](path, src_cfg.get("columns"))


def inspect(path, max_vars=60):
    """Print groups, variables (shape, dtype, units) and global attributes of a netCDF file."""
    with _open_nc(path) as ds:
        print(f"{path}\n  global attrs: { {k: str(ds.getncattr(k))[:60] for k in ds.ncattrs()} }")

        def _walk(g, pre=""):
            for name, v in list(g.variables.items())[:max_vars]:
                print(f"  {pre}{name:28s} {str(v.shape):14s} {str(v.dtype):8s} {getattr(v, 'units', '')}")
            for gn, sub in g.groups.items():
                print(f"  [{pre}{gn}]")
                _walk(sub, pre + gn + "/")
        _walk(ds)


def _norm_attr(k):
    return "".join(ch for ch in str(k).lower() if ch.isalnum())


def _attr_text(v):
    if v is None:
        return ""
    a = np.atleast_1d(v)
    t = " ".join(str(int(x)) if isinstance(x, (float, np.floating)) and float(x).is_integer() else str(x) for x in a)
    return "" if t.strip().lower() in ("", "nan", "na", "n/a", "none") else t.strip()


def animal_table(paths):
    """Deployment -> animal map from the NES global attributes: uid (TOPPID), group_id (animal), trip (PB / PM), ...

    One seal can carry several deployments, so folds must be grouped by animal, not by TOPPID. Deployments are joined
    by Animal_ID and by Animal_OtherDeployments (either is enough); a file with neither keeps its TOPPID (warned).
    """
    want = dict(animal_id="animalid", other="animalotherdeployments", trip="deploymenttrip", sex="animalsex",
                age_class="animalageclass", year="deploymentyear", manipulated="deploymentmanipulation")
    rows = []
    for p in paths:
        try:
            with _open_nc(p) as ds:
                at = {_norm_attr(k): ds.getncattr(k) for k in ds.ncattrs()}
        except Exception as e:  # noqa: BLE001 - warn and continue with other files
            print(f"WARNING: could not read {p}: {e}")
            continue
        r = {k: _attr_text(at.get(v)) for k, v in want.items()}
        rows.append(dict(uid=str(at.get("toppid", toppid_from_path(p))), **r))
    d = pd.DataFrame(rows, columns=["uid"] + list(want)).drop_duplicates("uid").sort_values("uid")
    d = d.reset_index(drop=True)
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, a, o in zip(d["uid"], d["animal_id"], d["other"]):
        for x in ([f"animal:{a}"] if a else []) + TOPPID_RE.findall(o):
            parent[find(x)] = find(u)
    root = [find(u) for u in d["uid"]]
    first = {}
    for u, r in zip(d["uid"], root):
        first.setdefault(r, u)
    d.insert(1, "group_id", ["nes" + first[r] for r in root])          # animal = its first deployment
    lone = d[(d["animal_id"] == "") & (d["other"] == "")]
    if len(lone):
        print(f"WARNING: {len(lone)}/{len(d)} files have no animal identifier; treated as separate animals: "
              f"{lone['uid'].tolist()[:5]}")
    d["trip"] = d["trip"].str.upper()
    d["manipulated"] = d["manipulated"].str.upper().str[:1]
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description="Inspect marine telemetry files")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inspect")
    p.add_argument("paths", nargs="+")
    p = sub.add_parser("animals", help="NES deployment -> animal map (CSV) for grouped folds")
    p.add_argument("paths", nargs="+", help="files or quoted glob patterns")
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "animals":
        files = sorted({f for q in a.paths for f in glob.glob(q)})
        if not files:
            print(f"WARNING: no files match {a.paths}")
            raise SystemExit(3)
        d = animal_table(files)
        if d.empty:
            print("WARNING: no file could be read")
            raise SystemExit(3)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        d.to_csv(a.out, index=False)
        n = d.groupby("group_id").size()
        print(f"{len(d)} deployments of {len(n)} animals ({int((n > 1).sum())} tagged more than once); "
              f"trips {d['trip'].value_counts().to_dict()}; manipulated {d['manipulated'].value_counts().to_dict()} "
              f"-> {a.out}")
        return
    for path in a.paths:
        if not os.path.exists(path):
            print(f"WARNING: {path} not found")
            continue
        if path.endswith((".nc", ".nc4", ".h5")):
            inspect(path)
        else:
            d = pd.read_csv(path, nrows=5, low_memory=False)
            print(f"{path}: columns {list(d.columns)}\n{d.head(3).to_string()}")


if __name__ == "__main__":
    main()
