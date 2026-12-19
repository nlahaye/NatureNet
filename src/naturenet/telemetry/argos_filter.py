"""
Argos location filter + track diagnostic, applied identically to any telemetry table (any NatureNet use case).

A Python version of argosfilter::sdafilter (Freitas et al. 2008, https://doi.org/10.1111/j.1748-7692.2007.00180.x)
plus the duplicate / repeated-position checks the grid pipeline needs. It FLAGS fixes; it never edits coordinates.

    python -m naturenet.telemetry.argos_filter run  -y <config>.yaml [--force]
    python -m naturenet.telemetry.argos_filter grid -y <config>.yaml [--force]    # grid-level diagnostic (optional)

Config (one table per file; every key except input_csv / out_dir / dataset_id has a default)::

    argos_filter:
      dataset_id: whales_v2                       # output file prefix
      input_csv: /data/.../Bmu_2015_2017CA.augmented.land_jittered.csv
      out_dir: /data/.../argos_filter/whales_v2
      columns: {uid: uid, timestamp: timestamp, latitude: latitude, longitude: longitude}
      lc_columns: [lc, loc_class, argos_lc, Quality, quality]   # first one present is used; none -> LC rules skipped
      original_only: {column: is_augmented, value: 0}           # filter the observed fixes only (null = all rows)
      replica: {uid_suffix_regex: "__aug\\d+$"}                  # replica uid -> source uid (filtered CSV only)
      drop_lc: [Z]                                # Argos classes removed outright
      vmax_ms: 2.1                                # McConnell running-RMS speed threshold (m/s)
      speed_window: 2                             # neighbours each side in the running RMS (argosfilter: 2)
      speed_dist_guard_m: 5000                    # speed rule applies only if the fix is > this far from its predecessor
      ang_deg: [15, 25]                           # spike angles ...
      distlim_m: [5000, 8000]                     # ... flagged when BOTH adjacent steps exceed the matching distance
      max_iter: 100                               # speed-filter iterations (one fix removed per pass)
      dup_time: keep_best_lc                      # duplicate (uid, timestamp): keep the best LC, flag the others
      repeat_position: {flag: true, decimals: 5}  # consecutive identical coordinates after the first: flagged
      drop_flags: [lc, speed, angle, dup_time]    # flags that set drop = 1 (repeat_position is reported only)
      folds: {json: /data/.../folds/folds_5_seed0.json, group: uid}   # optional: per-fold report (group per fix)
      group_prefix_from_year: false               # true when fold groups are "<year>_<uid>" but uid is not
      write_filtered_csv: true                    # also write <dataset_id>.filtered.csv (all replicas of a dropped
                                                  # fix removed too); mask_segments does not need it
      grid: {yaml: <run yaml>, label: sitfuse}    # optional, for the "grid" part (stays / reversals per fold)

Outputs (<out_dir>/<dataset_id>_...):
  fix_flags.csv        one row per filtered fix: uid, timestamp (UTC, naive), latitude, longitude, lc, flag_* (0/1),
                       rms_speed_ms, drop. step_filter's fix_table rule reads this file.
  by_track.csv         per uid: fixes, flagged per rule, dropped share, step / speed / turn summaries before vs after,
                       zero-length step share, reversal share (|turn| > 170 deg)
  by_year.csv / by_fold.csv   the same counts aggregated
  summary.json         totals, settings, code versions; the step is skipped when it exists with the same settings
  grid_<label>.csv     (grid part) per fold: steps, stay share, reversal share (a_t opposite a_{t-1}), share of steps
                       that touch a dropped fix, and the same shares on the kept steps
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd
import yaml

R_EARTH_KM = 6371.0088
LC_RANK = {"G": 0, "3": 1, "2": 2, "1": 3, "0": 4, "A": 5, "B": 6, "Z": 7}
DEFAULTS = dict(columns=dict(uid="uid", timestamp="timestamp", latitude="latitude", longitude="longitude"),
                lc_columns=["lc", "loc_class", "argos_lc", "Quality", "quality", "lc_raw"],
                original_only=dict(column="is_augmented", value=0), replica=dict(uid_suffix_regex=r"__aug\d+$"),
                drop_lc=["Z"], vmax_ms=2.1, speed_window=2, speed_dist_guard_m=5000.0, ang_deg=[15.0, 25.0],
                distlim_m=[5000.0, 8000.0], max_iter=100, dup_time="keep_best_lc",
                repeat_position=dict(flag=True, decimals=5), drop_flags=["lc", "speed", "angle", "dup_time"],
                folds=None, group_prefix_from_year=False, write_filtered_csv=True, grid=None)
FLAGS = ("lc", "speed", "angle", "dup_time", "repeat_position")


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlmb = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def bearing_rad(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    return np.arctan2(np.sin(dl) * np.cos(p2), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl))


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def normalize_lc(values):
    """Argos LC labels -> G/3/2/1/0/A/B/Z (numeric -1/-2/-9 codes and 'GPS' accepted); unknown -> NaN."""
    try:
        from naturenet.telemetry.location_error import normalize_lc as _nl   # marine-cases helper when present
        return _nl(pd.Series(values), scheme="argos")
    except Exception:                                                           # noqa: BLE001
        t = pd.Series(values).astype(str).str.strip().str.upper().str.replace(r"\.0$", "", regex=True)
        t = t.replace({"GPS": "G", "-1": "A", "-2": "B", "-9": "Z"})
        return t.where(t.isin(list(LC_RANK)))


# ---------------------------------------------------------------------------
# sdafilter for one track
# ---------------------------------------------------------------------------

def rms_speed(lat, lon, t_s, window=2):
    """McConnell et al. (1992) running RMS of the speeds (m/s) to the `window` fixes before and after each fix."""
    n = len(lat)
    v2 = np.zeros(n)
    cnt = np.zeros(n)
    for k in range(1, window + 1):
        if n <= k:
            break
        d = haversine_km(lat[:-k], lon[:-k], lat[k:], lon[k:]) * 1000.0
        dt = np.abs(t_s[k:] - t_s[:-k])
        sp = np.where(dt > 0, d / np.maximum(dt, 1e-9), np.where(d > 0, np.inf, 0.0))
        v2[:-k] += sp ** 2
        cnt[:-k] += 1
        v2[k:] += sp ** 2
        cnt[k:] += 1
    return np.sqrt(np.where(cnt > 0, v2 / np.maximum(cnt, 1), 0.0))


def speed_filter(lat, lon, t_s, vmax, window=2, dist_guard_m=5000.0, max_iter=100):
    """Iterative running-RMS speed filter: remove the fastest offending fix, recompute, repeat (argosfilter vmask).
    Fixes within dist_guard_m of their kept predecessor are never removed (argosfilter's 5 km guard).
    Returns (flag (n,) bool, rms (n,) final RMS speed of kept fixes / speed at removal)."""
    n = len(lat)
    keep = np.ones(n, bool)
    rms_out = np.full(n, np.nan)
    for _ in range(int(max_iter) if n > 2 else 0):
        idx = np.flatnonzero(keep)
        if len(idx) < 3:
            break
        r = rms_speed(lat[idx], lon[idx], t_s[idx], window)
        prev_d = np.r_[np.inf, haversine_km(lat[idx][:-1], lon[idx][:-1], lat[idx][1:], lon[idx][1:]) * 1000.0]
        bad = (r > vmax) & (prev_d > dist_guard_m)
        bad[0] = False                                   # the first fix anchors the track (as argosfilter)
        rms_out[idx] = r
        if not bad.any():
            break
        j = idx[np.argmax(np.where(bad, r, -np.inf))]
        keep[j] = False
    return ~keep, rms_out


def angle_filter(lat, lon, keep, ang_deg=(15, 25), distlim_m=(5000, 8000)):
    """Spikes among the kept fixes: interior angle < ang[i] with both adjacent steps > distlim[i]."""
    flag = np.zeros(len(lat), bool)
    idx = np.flatnonzero(keep)
    if len(idx) < 3:
        return flag
    la, lo = lat[idx], lon[idx]
    d_in = haversine_km(la[:-2], lo[:-2], la[1:-1], lo[1:-1]) * 1000.0
    d_out = haversine_km(la[1:-1], lo[1:-1], la[2:], lo[2:]) * 1000.0
    b_in = bearing_rad(la[:-2], lo[:-2], la[1:-1], lo[1:-1])
    b_out = bearing_rad(la[1:-1], lo[1:-1], la[2:], lo[2:])
    interior = np.degrees(np.pi - np.abs(wrap(b_out - b_in)))          # 180 = straight on, 0 = full reversal
    hit = np.zeros(len(d_in), bool)
    for a, dl in zip(ang_deg, distlim_m):
        hit |= (interior < float(a)) & (d_in > float(dl)) & (d_out > float(dl))
    flag[idx[1:-1]] = hit
    return flag


def filter_track(df, cfg):
    """Flags for one uid (df sorted by time, columns latitude / longitude / timestamp / lc)."""
    n = len(df)
    out = pd.DataFrame(index=df.index)
    for f in FLAGS:
        out["flag_" + f] = 0
    lc = df["lc"] if "lc" in df else pd.Series(np.nan, index=df.index)
    if lc.notna().any() and cfg["drop_lc"]:
        out["flag_lc"] = lc.isin([str(x).upper() for x in cfg["drop_lc"]]).astype(int).to_numpy()
    # duplicate timestamps: keep the best LC (then the first row)
    ts = df["timestamp"]
    if cfg["dup_time"]:
        rank = lc.map(LC_RANK).fillna(9).to_numpy()
        order = pd.DataFrame({"t": ts.to_numpy(), "r": rank, "i": np.arange(n)}).sort_values(["t", "r", "i"])
        dup = order.duplicated("t", keep="first")
        fl = np.zeros(n, int)
        fl[order.loc[dup, "i"].to_numpy()] = 1
        out["flag_dup_time"] = fl
    rp = cfg.get("repeat_position") or {}
    if rp.get("flag", True):
        dec = int(rp.get("decimals", 5))
        la, lo = df["latitude"].round(dec).to_numpy(), df["longitude"].round(dec).to_numpy()
        out["flag_repeat_position"] = np.r_[0, ((la[1:] == la[:-1]) & (lo[1:] == lo[:-1])).astype(int)]
    pre = (out["flag_lc"] == 1) | (out["flag_dup_time"] == 1)
    keep = ~pre.to_numpy()
    lat, lon = df["latitude"].to_numpy(float), df["longitude"].to_numpy(float)
    t_s = (ts - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy(float)
    sp = np.zeros(n, bool)
    rms = np.full(n, np.nan)
    if keep.sum() >= 3:
        idx = np.flatnonzero(keep)
        f, r = speed_filter(lat[idx], lon[idx], t_s[idx], float(cfg["vmax_ms"]), int(cfg["speed_window"]),
                            float(cfg["speed_dist_guard_m"]), int(cfg["max_iter"]))
        sp[idx] = f
        rms[idx] = r
        keep &= ~sp
    out["flag_speed"] = sp.astype(int)
    out["flag_angle"] = angle_filter(lat, lon, keep, cfg["ang_deg"], cfg["distlim_m"]).astype(int)
    out["rms_speed_ms"] = rms
    drop = np.zeros(n, bool)
    for f in cfg["drop_flags"]:
        drop |= out["flag_" + f].to_numpy() == 1
    out["drop"] = drop.astype(int)
    return out


# ---------------------------------------------------------------------------
# step diagnostics
# ---------------------------------------------------------------------------

def step_stats(df):
    """Per-track step summaries for the fixes in df (sorted): n_steps, median step km, median / p95 speed m/s,
    zero-length share, reversal share (|turn| > 170 deg), median |turn| deg."""
    if len(df) < 2:
        return dict(n_steps=0, step_km_median=np.nan, speed_ms_median=np.nan, speed_ms_p95=np.nan,
                    zero_step_share=np.nan, reversal_share=np.nan, abs_turn_deg_median=np.nan)
    la, lo = df["latitude"].to_numpy(float), df["longitude"].to_numpy(float)
    t = (df["timestamp"] - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy(float)
    d = haversine_km(la[:-1], lo[:-1], la[1:], lo[1:])
    dt = np.diff(t)
    sp = np.where(dt > 0, d * 1000.0 / np.maximum(dt, 1e-9), np.nan)
    b = bearing_rad(la[:-1], lo[:-1], la[1:], lo[1:])
    moving = d > 1e-6
    turn = np.abs(wrap(b[1:] - b[:-1]))
    tv = moving[1:] & moving[:-1]
    turn = np.degrees(turn[tv])
    return dict(n_steps=len(d), step_km_median=float(np.median(d)), speed_ms_median=float(np.nanmedian(sp)),
                speed_ms_p95=float(np.nanpercentile(sp, 95)) if np.isfinite(sp).any() else np.nan,
                zero_step_share=float((~moving).mean()),
                reversal_share=float((turn > 170).mean()) if len(turn) else np.nan,
                abs_turn_deg_median=float(np.median(turn)) if len(turn) else np.nan)


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

def load_conf(path):
    with open(path) as f:
        d = yaml.safe_load(f) or {}
    c = dict(DEFAULTS)
    c.update(d.get("argos_filter", d))
    c["columns"] = {**DEFAULTS["columns"], **(c.get("columns") or {})}
    for k in ("dataset_id", "input_csv", "out_dir"):
        if not c.get(k):
            raise ValueError(f"argos_filter: '{k}' is required")
    return c


def _settings_sha(cfg, src):
    keys = ("columns", "lc_columns", "original_only", "drop_lc", "vmax_ms", "speed_window", "speed_dist_guard_m",
            "ang_deg", "distlim_m", "max_iter", "dup_time", "repeat_position", "drop_flags")
    st = os.stat(src)
    blob = json.dumps({k: cfg.get(k) for k in keys}, sort_keys=True, default=str) + f"{st.st_size}:{int(st.st_mtime)}"
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def read_table(cfg):
    src = cfg["input_csv"]
    df = pd.read_csv(src, low_memory=False)
    cols = cfg["columns"]
    miss = [v for v in cols.values() if v not in df.columns]
    if miss:
        raise KeyError(f"{src}: missing columns {miss} (have {list(df.columns)[:20]})")
    df = df.rename(columns={v: k for k, v in cols.items()})
    lc_col = next((c for c in cfg["lc_columns"] if c in df.columns), None)
    if lc_col is None:
        print(f"WARNING: no Argos LC column among {cfg['lc_columns']}; LC rule skipped, duplicates keep the first row")
        df["lc"] = np.nan
    else:
        df["lc"] = normalize_lc(df[lc_col]).to_numpy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce").dt.tz_localize(None)
    df["uid"] = df["uid"].astype(str)
    oo = cfg.get("original_only")
    is_orig = np.ones(len(df), bool)
    if oo and oo.get("column") in df.columns:
        is_orig = (df[oo["column"]] == oo.get("value", 0)).to_numpy()
    elif oo:
        print(f"WARNING: original_only column {oo.get('column')!r} not in the table; all rows treated as observed")
    bad = df["timestamp"].isna() | df["latitude"].isna() | df["longitude"].isna()
    if bad.any():
        print(f"WARNING: {int(bad.sum())} rows without time / coordinates ignored")
    return df, is_orig & ~bad.to_numpy()


def _group_index(groups):
    """{name: fold} for fold groups, plus every unambiguous '_'-suffix of each group name, so bare track ids
    ('10839'), year-prefixed ids ('2015_10839') and full run-prefixed group names all resolve to the same fold."""
    idx, amb = {}, set()
    for k, fg in enumerate(groups):
        for g in fg:
            parts = str(g).split("_")
            for i in range(len(parts)):
                key = "_".join(parts[i:])
                if key in idx and idx[key] != k:
                    amb.add(key)
                idx.setdefault(key, k)
    for key in amb:
        idx.pop(key, None)
    for k, fg in enumerate(groups):        # full names always win
        for g in fg:
            idx[str(g)] = k
    return idx


def _fold_of(cfg, flags):
    fo = cfg.get("folds") or {}
    if not fo.get("json"):
        return None
    if not os.path.exists(fo["json"]):
        print(f"WARNING: folds file {fo['json']} not found; by_fold.csv skipped")
        return None
    with open(fo["json"]) as f:
        groups = json.load(f)
    g2f = _group_index(groups)
    g = flags["uid"].astype(str)
    fold = g.map(g2f)
    if cfg.get("group_prefix_from_year") or fold.isna().any():
        gy = flags["timestamp"].dt.year.astype(str) + "_" + g
        fold = gy.map(g2f).fillna(fold) if cfg.get("group_prefix_from_year") else fold.fillna(gy.map(g2f))
    if fold.isna().any() and not fold.isna().all():
        print(f"NOTE: {int(fold.isna().sum())} fixes in {g[fold.isna()].nunique()} tracks map to no fold group")
    if fold.isna().all():
        print("WARNING: no fix maps to a fold group (check folds.group / group_prefix_from_year); by_fold skipped")
        return None
    return fold


def run(cfg, force=False):
    out = cfg["out_dir"]
    did = cfg["dataset_id"]
    os.makedirs(out, exist_ok=True)
    src = cfg["input_csv"]
    if not os.path.exists(src):
        print(f"WARNING: {src} not found; argos_filter {did} skipped")
        return 3
    sha = _settings_sha(cfg, src)
    summ_path = os.path.join(out, f"{did}_summary.json")
    if os.path.exists(summ_path) and not force:
        with open(summ_path) as f:
            fj = (cfg.get("folds") or {}).get("json")
            need_fold = bool(fj) and os.path.exists(fj) and not os.path.exists(os.path.join(out, f"{did}_by_fold.csv"))
            if json.load(f).get("settings_sha") == sha and not need_fold:
                print(f"argos_filter {did}: up to date ({summ_path}); --force to redo")
                return 0
    df, use = read_table(cfg)
    obs = df[use].sort_values(["uid", "timestamp"], kind="stable")
    parts, rows = [], []
    for uid, g in obs.groupby("uid", sort=True):
        fl = filter_track(g, cfg)
        parts.append(pd.concat([g[["uid", "timestamp", "latitude", "longitude", "lc"]], fl], axis=1))
        kept = g[fl["drop"].to_numpy() == 0]
        b, a = step_stats(g), step_stats(kept)
        r = dict(uid=uid, year=int(g["timestamp"].dt.year.mode().iloc[0]), fixes=len(g), dropped=int(fl["drop"].sum()))
        for f in FLAGS:
            r["n_" + f] = int(fl["flag_" + f].sum())
        r.update({k + "_before": v for k, v in b.items()})
        r.update({k + "_after": v for k, v in a.items()})
        rows.append(r)
    if not parts:
        print(f"WARNING: no observed fixes in {src}")
        return 3
    flags = pd.concat(parts, ignore_index=True)
    flags.to_csv(os.path.join(out, f"{did}_fix_flags.csv"), index=False)
    bt = pd.DataFrame(rows)
    bt["dropped_share"] = bt["dropped"] / bt["fixes"]
    bt.to_csv(os.path.join(out, f"{did}_by_track.csv"), index=False)
    cnt = ["fixes", "dropped"] + ["n_" + f for f in FLAGS]
    by_year = bt.groupby("year")[cnt].sum().reset_index()
    by_year["dropped_share"] = by_year["dropped"] / by_year["fixes"]
    by_year.to_csv(os.path.join(out, f"{did}_by_year.csv"), index=False)
    fold = _fold_of(cfg, flags)
    if fold is not None:
        ff = flags.assign(fold=fold)
        bf = ff.groupby("fold").agg(fixes=("drop", "size"), dropped=("drop", "sum"),
                                    **{"n_" + f: ("flag_" + f, "sum") for f in FLAGS}).reset_index()
        bf["dropped_share"] = bf["dropped"] / bf["fixes"]
        bf.to_csv(os.path.join(out, f"{did}_by_fold.csv"), index=False)
    if cfg.get("write_filtered_csv"):
        write_filtered(df, flags, cfg, os.path.join(out, f"{did}.filtered.csv"))
    tot = {f: int(flags["flag_" + f].sum()) for f in FLAGS}
    summary = dict(dataset_id=did, input_csv=src, settings_sha=sha, fixes=len(flags), dropped=int(flags["drop"].sum()),
                   dropped_share=float(flags["drop"].mean()), flags=tot, tracks=int(flags["uid"].nunique()),
                   tracks_all_dropped=int((bt["dropped"] == bt["fixes"]).sum()),
                   lc_counts=flags["lc"].value_counts(dropna=False).astype(int).to_dict(),
                   settings={k: cfg.get(k) for k in DEFAULTS if k not in ("grid",)})
    try:
        from naturenet.telemetry.provenance import code_versions
        summary["code_versions"] = code_versions()
    except Exception:                                                           # noqa: BLE001
        pass
    with open(summ_path, "w") as f:
        json.dump(summary, f, indent=1, default=str)
    print(f"argos_filter {did}: {summary['dropped']}/{summary['fixes']} fixes dropped "
          f"({100 * summary['dropped_share']:.1f}%); flags {tot}")
    return 0


def write_filtered(df, flags, cfg, path):
    """All rows (observed + replicas) minus every row whose (source uid, timestamp) was dropped."""
    rx = re.compile((cfg.get("replica") or {}).get("uid_suffix_regex") or r"$^")
    src_uid = df["uid"].map(lambda u: rx.sub("", u))
    d = flags[flags["drop"] == 1]
    key = set(zip(d["uid"].astype(str), d["timestamp"].astype("int64")))
    k = list(zip(src_uid, df["timestamp"].astype("int64")))
    m = np.array([x in key for x in k])
    raw = pd.read_csv(cfg["input_csv"], low_memory=False)
    raw[~m].to_csv(path, index=False)
    print(f"filtered CSV: {path} ({int(m.sum())} of {len(raw)} rows removed, replicas included)")


# ---------------------------------------------------------------------------
# grid-level diagnostic (stays / reversals on the discrete actions, per fold)
# ---------------------------------------------------------------------------

OPPOSITE = {1: 5, 2: 6, 3: 7, 4: 8, 5: 1, 6: 2, 7: 3, 8: 4}


def grid_diagnostic(cfg, force=False):
    g = cfg.get("grid") or {}
    if not g.get("yaml"):
        print("argos_filter grid: no grid.yaml configured; skipped")
        return 0
    label = g.get("label", "grid")
    out = os.path.join(cfg["out_dir"], f"{cfg['dataset_id']}_grid_{label}.csv")
    flags_path = os.path.join(cfg["out_dir"], f"{cfg['dataset_id']}_fix_flags.csv")
    if os.path.exists(out) and not force:
        print(f"argos_filter grid: {out} exists")
        return 0
    if not os.path.exists(flags_path) or not os.path.exists(g["yaml"]):
        print(f"WARNING: need {flags_path} and {g['yaml']}; grid diagnostic skipped")
        return 3
    from naturenet.config_io import read_yaml
    from naturenet.models.irl.swirl_data import _key_from_filename, _load_pickle, input_files
    yml = read_yaml(g["yaml"])
    fl = pd.read_csv(flags_path, parse_dates=["timestamp"])
    dropped = set(zip(fl.loc[fl["drop"] == 1, "uid"].astype(str), fl.loc[fl["drop"] == 1, "timestamp"].astype("int64")))
    with open(os.path.join(yml["df_dir"], str(yml["df_run_uid"]) + "_dfs.pkl"), "rb") as f:
        mdf = pd.read_pickle(f)
    folds = None
    fp = os.path.join(yml.get("folds_dir", yml["out_dir"]), f"folds_{int(yml.get('n_folds', 5))}_seed{int(yml.get('fold_seed', 0))}.json")
    if os.path.exists(fp):
        with open(fp) as f:
            folds = _group_index(json.load(f))
    pre = str(yml["df_run_uid"]) + "_"
    rows = []
    act_files, _ = input_files(yml)
    for af in act_files:
        key = _key_from_filename(af)
        dkey = key[len(pre):] if key.startswith(pre) else key
        if "__aug" in dkey or dkey not in mdf:
            continue                                    # observed tracks only
        acts = _load_pickle(af)
        for j, a in enumerate(acts):
            a = np.asarray(a).astype(int).ravel()
            seg = mdf[dkey][j]
            ts = pd.to_datetime(seg["timestamp"], utc=True).dt.tz_localize(None).astype("int64").to_numpy()
            n = min(len(a), len(ts) - 1)
            if n <= 1:
                continue
            bad_fix = np.array([(dkey, t) in dropped for t in ts])
            touch = bad_fix[:n] | bad_fix[1:n + 1]
            stay = a[:n] == 0
            rev = np.r_[False, np.array([OPPOSITE.get(int(p), -9) == int(c) for p, c in zip(a[:n - 1], a[1:n])])]
            grp = folds.get(dkey, np.nan) if folds else np.nan
            rows.append(dict(uid=dkey, fold=grp, steps=n, stay=int(stay.sum()), reversal=int(rev.sum()),
                             touch=int(touch.sum()), steps_kept=int((~touch).sum()),
                             stay_kept=int((stay & ~touch).sum()), reversal_kept=int((rev & ~touch).sum())))
    if not rows:
        print("WARNING: grid diagnostic found no observed action files")
        return 3
    d = pd.DataFrame(rows)
    agg = d.groupby("fold", dropna=False)[["steps", "stay", "reversal", "touch", "steps_kept", "stay_kept",
                                            "reversal_kept"]].sum().reset_index()
    tot = agg.drop(columns="fold").sum().to_dict()
    tot["fold"] = "all"
    agg = pd.concat([agg.astype({"fold": object}), pd.DataFrame([tot])], ignore_index=True)
    for c in ("stay", "reversal", "touch"):
        agg[c + "_share"] = agg[c] / agg["steps"]
    for c in ("stay", "reversal"):
        agg[c + "_share_kept"] = agg[c + "_kept"] / agg["steps_kept"].where(agg["steps_kept"] > 0)
    if dropped and int(d["touch"].sum()) == 0:
        print(f"WARNING: {len(dropped)} dropped fixes but none matched the grid segments: the flag-table uids / "
              f"timestamps do not match the <df_run_uid>_dfs.pkl keys (the fix_table mask would also match nothing)")
    agg.to_csv(out, index=False)
    print(agg.to_string(index=False))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["run", "grid"])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_conf(a.yaml)
    rc = run(cfg, a.force) if a.part == "run" else grid_diagnostic(cfg, a.force)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
