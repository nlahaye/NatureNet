"""
Per-fix location error for mixed Argos / GPS telemetry, in the error-ellipse convention of the existing jitter code
(naturenet.environment.jitter_from_argos): ``semi_major`` / ``semi_minor`` in metres with principal variances a^2/2
and b^2/2, ``err_orient`` in degrees clockwise from north.

Every fix gets one error source (column ``err_source``), in this order of preference:

  ellipse   Argos Kalman-filter ellipse supplied with the fix (CLS, 2011 onwards; Movebank argos:semi-major, SMRU
            semi_major_axis, NES SEMI_MAJ_AXIS). Used as is.
  gps       Fastloc / GPS fixes (lc ``G``): circular, ``gps_error_m`` (default 50 m, NES data paper; Costa et al. 2010
            stationary test: mean 36 m, 95% within 86 m).
  ssm_se    state-space-model output with per-axis standard errors (aniMotum x.se / y.se in Mercator km, NES TRACK
            X_SE / Y_SE): converted to ground metres with cos(latitude), since Mercator km stretch by 1/cos(lat).
  lc_table  Argos least-squares fixes with a location class only (pre-2011, e.g. the 1993-2008 blue whale tags):
            circular-normal sigma from a per-class radial error quantile (default: Costa et al. 2010 68th-percentile
            errors from pinnipeds carrying Fastloc GPS, LC3 0.49, LC2 1.01, LC1 1.20, LC0 4.18, LCA 6.19, LCB 10.28 km),
            optionally split into east / north axes with the aniMotum `emf()` x/y ratios (Argos errors are larger
            east-west because of the polar orbits). Replace the table with a dataset-specific calibration from
            ``calibrate_lc_table`` whenever the same tags carry Argos and GPS (NES 2004-2020).
  none      no usable error (LC Z by default, unknown classes): dropped or kept un-jittered (``unknown: drop|keep``).

Config block (telemetry ingest ``location_error:``)::

    location_error:
      lc_scheme: argos          # argos (3,2,1,0,A,B,Z,G) | smru (3,2,1,0,-1=A,-2=B,-9=Z)
      gps_sensor_values: [gps, fastloc, fastloc-gps]   # sensor_type values marking GPS rows
      gps_error_m: 50
      table: costa2010          # costa2010 | {3: 490, 2: 1010, ...} radial error quantile in m | path to CSV/YAML
      table_quantile: 0.68
      anisotropy: emf           # emf (aniMotum x/y ratios, major axis east-west) | none (circular)
      prefer_ellipse: true      # use a supplied ellipse over the class table
      ssm_se: {x: x_se_km, y: y_se_km, units: mercator_km}   # optional, SSM tracks
      unknown: drop             # drop | keep (keep = zero error, never jittered)
      drop_lc: [Z]

Notes: Argos errors are right-skewed with heavy tails (Costa et al. 2010); a Gaussian with the 68th-percentile scale
matches the core but under-represents the tail. ``calibrate_lc_table`` reports the 95th percentile as well, so the
augmentation can be rerun with ``table_quantile: 0.95`` as a sensitivity bound.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd

LC_ORDER = ("G", "3", "2", "1", "0", "A", "B", "Z")
SMRU_LQ = {3: "3", 2: "2", 1: "1", 0: "0", -1: "A", -2: "B", -9: "Z"}
# Costa DP et al. (2010) PLoS ONE 5(1): e8677, 68th-percentile great-circle errors (km), five pinniped species.
COSTA2010_R68_KM = {"3": 0.49, "2": 1.01, "1": 1.20, "0": 4.18, "A": 6.19, "B": 10.28}
# aniMotum::emf() default error multiplication factors (x = east, y = north), relative to LC 3.
ANIMOTUM_EMF = {"G": (0.1, 0.1), "3": (1.0, 1.0), "2": (1.54, 1.29), "1": (3.72, 2.55), "0": (13.51, 14.99),
                "A": (23.9, 22.0), "B": (44.22, 32.53), "Z": (44.22, 32.53)}
GPS_ERROR_M = 50.0
ERROR_COLUMNS = ("lc", "semi_major", "semi_minor", "err_orient", "err_source", "sd_east_m", "sd_north_m")
R_EARTH_KM = 6371.0088


def radial_quantile_to_sigma(r, q=0.68):
    """Circular bivariate normal: P(R <= r) = 1 - exp(-r^2 / 2 sigma^2)  ->  sigma = r / sqrt(-2 ln(1 - q))."""
    return np.asarray(r, float) / math.sqrt(-2.0 * math.log(1.0 - float(q)))


def sd_to_ellipse(sd_east, sd_north):
    """Per-axis standard deviations (m) -> (semi_major, semi_minor, orientation deg CW from north) in the jitter
    convention (variance = axis^2 / 2)."""
    sx, sy = np.asarray(sd_east, float), np.asarray(sd_north, float)
    major_east = sx >= sy
    a = np.sqrt(2.0) * np.maximum(sx, sy)
    b = np.sqrt(2.0) * np.minimum(sx, sy)
    orient = np.where(major_east, 90.0, 0.0)
    return a, b, orient


def ellipse_to_sd(semi_major, semi_minor, orient_deg):
    """Inverse of sd_to_ellipse for reporting: east / north marginal SDs of an Argos ellipse (m)."""
    a, b = np.asarray(semi_major, float) / np.sqrt(2.0), np.asarray(semi_minor, float) / np.sqrt(2.0)
    phi = np.deg2rad(90.0 - np.asarray(orient_deg, float))
    var_e = (np.cos(phi) * a) ** 2 + (np.sin(phi) * b) ** 2
    var_n = (np.sin(phi) * a) ** 2 + (np.cos(phi) * b) ** 2
    return np.sqrt(var_e), np.sqrt(var_n)


def normalize_lc(values, scheme="argos", sensor_type=None, gps_sensor_values=("gps", "fastloc", "fastloc-gps")):
    """Location class labels -> one of LC_ORDER (or NA). GPS rows (by sensor_type) become 'G'."""
    s = pd.Series(values).copy() if not isinstance(values, pd.Series) else values.copy()
    if scheme == "smru":
        num = pd.to_numeric(s, errors="coerce")
        out = num.map(lambda v: SMRU_LQ.get(int(v)) if pd.notna(v) else None)
    elif scheme == "argos":
        t = s.astype(str).str.strip().str.upper()
        t = t.str.replace(r"\.0$", "", regex=True)      # 3.0 -> 3 (numeric columns read from CSV)
        t = t.replace({"GPS": "G", "-1": "A", "-2": "B", "-9": "Z"})
        out = t.where(t.isin(LC_ORDER))
    else:
        raise ValueError(f"unknown lc_scheme {scheme!r} (argos | smru)")
    out = pd.Series(out, index=s.index, dtype=object)
    if sensor_type is not None:
        st = pd.Series(sensor_type, index=s.index).astype(str).str.lower()
        out = out.where(~st.isin({v.lower() for v in gps_sensor_values}), "G")
    return out


def load_table(spec=None, quantile=0.68):
    """{lc: radial error (m) at `quantile`} from 'costa2010', a dict, or a calibration CSV / YAML."""
    if spec in (None, "costa2010"):
        return {k: v * 1000.0 for k, v in COSTA2010_R68_KM.items()}, 0.68
    if isinstance(spec, dict):
        return {str(k).upper(): float(v) for k, v in spec.items()}, quantile
    path = os.path.expanduser(str(spec))
    if not os.path.exists(path):
        print(f"WARNING: location-error table {path} not found; using Costa et al. 2010")
        return load_table("costa2010")
    if path.endswith((".yaml", ".yml")):
        import yaml
        with open(path) as f:
            d = yaml.safe_load(f)
        q = float(d.get("quantile", quantile))
        return {str(k).upper(): float(v) for k, v in d["radial_error_m"].items()}, q
    t = pd.read_csv(path, dtype={"lc": str})
    col = {0.5: "r50_m", 0.68: "r68_m", 0.95: "r95_m"}.get(round(float(quantile), 2), "r68_m")
    return {str(r.lc).upper(): float(getattr(r, col)) for r in t.itertuples() if np.isfinite(getattr(r, col))}, \
        float(quantile)


def lc_axis_sd(lc, table, quantile, anisotropy="emf"):
    """(sd_east_m, sd_north_m) per fix from its class; NaN for classes outside the table."""
    lc = pd.Series(lc).astype(object)
    sig = lc.map(lambda c: radial_quantile_to_sigma(table[c], quantile) if c in table else np.nan).astype(float)
    if anisotropy == "emf":
        # keep the class's circular sigma as the geometric mean of the two axes, split by the aniMotum x/y ratio
        ratio = lc.map(lambda c: ANIMOTUM_EMF[c][0] / ANIMOTUM_EMF[c][1] if c in ANIMOTUM_EMF else 1.0).astype(float)
        return (sig * np.sqrt(ratio)).to_numpy(), (sig / np.sqrt(ratio)).to_numpy()
    if anisotropy not in (None, "none"):
        raise ValueError(f"unknown anisotropy {anisotropy!r} (emf | none)")
    return sig.to_numpy(), sig.to_numpy()


def assign_location_error(df, cfg=None, lc_col="lc_raw", sensor_col="sensor_type", ellipse_cols=None):
    """Add ERROR_COLUMNS to a canonical track table (copy). Returns (df, summary dict)."""
    c = dict(cfg or {})
    out = df.copy()
    n = len(out)
    raw_lc = out[lc_col] if lc_col in out else pd.Series([None] * n, index=out.index)
    lc = normalize_lc(raw_lc, c.get("lc_scheme", "argos"), out[sensor_col] if sensor_col in out else None,
                      tuple(c.get("gps_sensor_values", ("gps", "fastloc", "fastloc-gps"))))
    out["lc"] = lc
    smaj = np.full(n, np.nan)
    smin = np.full(n, np.nan)
    ori = np.full(n, np.nan)
    src = np.array(["none"] * n, dtype=object)

    # 1. supplied Argos ellipse
    ec = ellipse_cols or dict(semi_major="semi_major_src", semi_minor="semi_minor_src", orientation="err_orient_src")
    if c.get("prefer_ellipse", True) and all(v in out for v in ec.values()):
        a = pd.to_numeric(out[ec["semi_major"]], errors="coerce").to_numpy(float)
        b = pd.to_numeric(out[ec["semi_minor"]], errors="coerce").to_numpy(float)
        o = pd.to_numeric(out[ec["orientation"]], errors="coerce").to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(o) & (a > 0) & (lc.to_numpy() != "G")
        smaj[ok], smin[ok], ori[ok], src[ok] = a[ok], b[ok], o[ok], "ellipse"

    # 2. GPS
    gps = (lc.to_numpy() == "G") & (src == "none")
    g = float(c.get("gps_error_m", GPS_ERROR_M))
    smaj[gps], smin[gps], ori[gps], src[gps] = g, g, 0.0, "gps"

    # 3. state-space-model standard errors
    se = c.get("ssm_se")
    if se and se.get("x") in out and se.get("y") in out:
        sx = pd.to_numeric(out[se["x"]], errors="coerce").to_numpy(float)
        sy = pd.to_numeric(out[se["y"]], errors="coerce").to_numpy(float)
        scale = 1000.0
        if se.get("units", "mercator_km") == "mercator_km":
            scale = 1000.0 * np.cos(np.deg2rad(pd.to_numeric(out["latitude"], errors="coerce").to_numpy(float)))
        elif se.get("units") == "m":
            scale = 1.0
        sx, sy = sx * scale, sy * scale
        ok = np.isfinite(sx) & np.isfinite(sy) & (src == "none")
        a, b, o = sd_to_ellipse(sx[ok], sy[ok])
        smaj[ok], smin[ok], ori[ok], src[ok] = a, b, o, "ssm_se"

    # 4. location-class table
    table, q = load_table(c.get("table", "costa2010"), float(c.get("table_quantile", 0.68)))
    need = (src == "none") & lc.notna().to_numpy() & ~np.isin(lc.to_numpy(), list(c.get("drop_lc", ["Z"])))
    if need.any():
        sx, sy = lc_axis_sd(lc[need], table, q, c.get("anisotropy", "emf"))
        ok = np.isfinite(sx) & np.isfinite(sy)
        idx = np.where(need)[0][ok]
        a, b, o = sd_to_ellipse(sx[ok], sy[ok])
        smaj[idx], smin[idx], ori[idx], src[idx] = a, b, o, "lc_table"

    out["semi_major"], out["semi_minor"], out["err_orient"], out["err_source"] = smaj, smin, ori, src
    sde, sdn = ellipse_to_sd(np.nan_to_num(smaj), np.nan_to_num(smin), np.nan_to_num(ori))
    out["sd_east_m"], out["sd_north_m"] = np.where(src == "none", np.nan, sde), np.where(src == "none", np.nan, sdn)
    summary = dict(by_source={k: int(v) for k, v in pd.Series(src).value_counts().items()},
                   by_lc={str(k): int(v) for k, v in lc.value_counts(dropna=False).items()},
                   table_quantile=q, table_m={k: round(v, 1) for k, v in table.items()},
                   anisotropy=c.get("anisotropy", "emf"))
    if c.get("unknown", "drop") == "drop":
        keep = src != "none"
        summary["dropped_no_error"] = int((~keep).sum())
        out = out[keep]
    return out, summary


# --------------------------------------------------------------------------- calibration (Argos vs GPS, same tag)
def _enu_offsets_m(lat0, lon0, lat1, lon1):
    """East / north offsets (m) of (lat1, lon1) relative to (lat0, lon0), local tangent plane."""
    dlon = (np.asarray(lon1, float) - np.asarray(lon0, float) + 180.0) % 360.0 - 180.0
    e = np.deg2rad(dlon) * R_EARTH_KM * 1000.0 * np.cos(np.deg2rad(lat0))
    nn = np.deg2rad(np.asarray(lat1, float) - np.asarray(lat0, float)) * R_EARTH_KM * 1000.0
    return e, nn


def calibrate_lc_table(df, max_dt_min=5.0, min_n=20):
    """Costa et al. (2010) procedure: each Argos fix within `max_dt_min` of a GPS fix of the same individual is
    compared with the GPS track linearly interpolated to the Argos time. Returns (pairs, per-class table).

    The table has n, r50_m, r68_m, r95_m (radial quantiles), robust sd_east_m / sd_north_m (1.4826 MAD), and
    mean offsets (bias). Classes with fewer than `min_n` pairs are reported but flagged ``low_n``."""
    pairs = []
    for uid, g in df.sort_values("timestamp").groupby("uid", sort=False):
        gps = g[g["lc"] == "G"]
        arg = g[g["lc"].isin([c for c in LC_ORDER if c != "G"])]
        if len(gps) < 2 or arg.empty:
            continue
        tg = gps["timestamp"].astype("int64").to_numpy() / 1e9
        ta = arg["timestamp"].astype("int64").to_numpy() / 1e9
        k = np.searchsorted(tg, ta)
        lo, hi = np.clip(k - 1, 0, len(tg) - 1), np.clip(k, 0, len(tg) - 1)
        near = np.minimum(np.abs(ta - tg[lo]), np.abs(tg[hi] - ta)) <= max_dt_min * 60.0
        inside = (k > 0) & (k < len(tg))
        use = near & inside
        if not use.any():
            continue
        w = (ta[use] - tg[lo[use]]) / np.maximum(tg[hi[use]] - tg[lo[use]], 1e-9)
        glat = gps["latitude"].to_numpy()
        glon = gps["longitude"].to_numpy()
        lat_t = glat[lo[use]] + w * (glat[hi[use]] - glat[lo[use]])
        dl = (glon[hi[use]] - glon[lo[use]] + 180.0) % 360.0 - 180.0
        lon_t = glon[lo[use]] + w * dl
        a = arg[use]
        e, nn = _enu_offsets_m(lat_t, lon_t, a["latitude"].to_numpy(), a["longitude"].to_numpy())
        pairs.append(pd.DataFrame(dict(uid=uid, timestamp=a["timestamp"].to_numpy(), lc=a["lc"].to_numpy(),
                                       err_east_m=e, err_north_m=nn, err_m=np.hypot(e, nn))))
    if not pairs:
        return pd.DataFrame(), pd.DataFrame()
    p = pd.concat(pairs, ignore_index=True)
    rows = []
    for lc, g in p.groupby("lc"):
        mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))  # noqa: E731
        rows.append(dict(lc=lc, n=len(g), n_individuals=g["uid"].nunique(),
                         r50_m=float(np.quantile(g["err_m"], 0.5)), r68_m=float(np.quantile(g["err_m"], 0.68)),
                         r95_m=float(np.quantile(g["err_m"], 0.95)), sd_east_m=float(mad(g["err_east_m"])),
                         sd_north_m=float(mad(g["err_north_m"])), bias_east_m=float(g["err_east_m"].median()),
                         bias_north_m=float(g["err_north_m"].median()), low_n=len(g) < min_n))
    t = pd.DataFrame(rows)
    t["lc"] = pd.Categorical(t["lc"], [c for c in LC_ORDER if c != "G"], ordered=True)
    return p, t.sort_values("lc").reset_index(drop=True)
