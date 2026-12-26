"""
Telemetry audit: QC, sampling regularity, timestep feasibility, grid-step diagnostics, coverage and export.

    python -m naturenet.telemetry.audit -y naturenet-terrestrial-studies/config/telemetry/audit_canada_wolves.yaml

Config::

    manifest: /data/.../canada_wolves/canada_wolves_manifest.json
    out_dir: /data/.../audit/canada_wolves
    qc: {max_speed_kmh: 60, min_fixes_per_individual: 20}
    timesteps_h: [1, 2, 4, 6, 12, 24]          # candidate regular intervals to test
    timestep_tolerance: 0.2                    # |dt - target| <= tol * target counts as on-schedule
    min_burst_len: 6                           # usable burst = consecutive on-schedule steps
    grid_res_deg: [0.0025, 0.005, 0.01, 0.02]  # NatureNet grid sizes to diagnose (9-action lattice)
    export:                                    # NatureNet movement_csv (input of movement_preprocess_pipeline)
      timestep_h: 2                            # regularise to this interval (null = keep cleaned fixes)
      method: chain                            # slots (default): fixed clock slots | chain: each fix timestep_h (+- tol) after the last
      path: /data/.../canada_wolves_movement_2h.csv
    plots: true
    groups:                                    # optional animal / pack ids added here (manifest stays untouched)
      map_csv: /data/.../nes_animals.csv       # uid, group_id (+ any columns used by exclude)
      exclude: {manipulated: [Y]}              # drop uids whose map column has one of these values

Outputs in out_dir (each skipped when present unless --force):
  individuals.csv        per-individual counts, span, median / IQR interval, fraction of speed outliers
  timestep_feasibility.csv  per (timestep): on-schedule fraction, usable bursts / steps, individuals retained
  grid_steps.csv         per (timestep, grid_res): stay / one-cell / multi-cell step fractions
                         (multi-cell steps are compressed to one sign-based action by compute_actions)
  monthly_coverage.csv   individual x YYYY-MM fix counts
  footprints.csv         per-individual MCP area (km2) and bbox
  audit_summary.json     dataset-level summary + recommended timestep / grid
  <name>.png             coverage heatmap and fix map (plots: true)
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from .ingest import attach_groups, read_tracks
from .provenance import code_versions, now_utc
from .schema import read_manifest, read_manifest_or_warn, require

R_EARTH_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dphi, dl = p2 - p1, np.deg2rad(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def step_table(df):
    """Per-step dt (h), distance (km), speed (km/h) within individuals (first fix of each uid has NaN)."""
    df = df.sort_values(["uid", "timestamp"]).reset_index(drop=True)
    g = df.groupby("uid", sort=False)
    dt_h = g["timestamp"].diff().dt.total_seconds() / 3600.0
    lat0, lon0 = g["latitude"].shift(), g["longitude"].shift()
    d = haversine_km(lat0, lon0, df["latitude"], df["longitude"])
    out = df.assign(dt_h=dt_h, dist_km=d)
    out["speed_kmh"] = out["dist_km"] / out["dt_h"].where(out["dt_h"] > 0)
    return out


def flag_speed_outliers(st, max_speed_kmh):
    """Flag a fix when both the incoming and outgoing speeds exceed the limit (classic spike filter)."""
    if not max_speed_kmh:
        return np.zeros(len(st), bool)
    fast_in = st["speed_kmh"] > max_speed_kmh
    fast_out = st.groupby("uid", sort=False)["speed_kmh"].shift(-1) > max_speed_kmh
    return (fast_in & fast_out).to_numpy()


def individual_table(st, outlier):
    rows = []
    for uid, g in st.groupby("uid", sort=False):
        dt = g["dt_h"].dropna()
        rows.append(dict(uid=uid, group_id=g["group_id"].iloc[0] if "group_id" in g else None,
                         n_fixes=len(g), start=g["timestamp"].min(), end=g["timestamp"].max(),
                         span_days=(g["timestamp"].max() - g["timestamp"].min()).total_seconds() / 86400,
                         dt_median_h=float(dt.median()) if len(dt) else np.nan,
                         dt_q25_h=float(dt.quantile(.25)) if len(dt) else np.nan,
                         dt_q75_h=float(dt.quantile(.75)) if len(dt) else np.nan,
                         speed_outlier_frac=float(outlier[g.index].mean())))
    return pd.DataFrame(rows)


def bursts(dt_h, target_h, tol):
    """Lengths (in steps) of maximal runs of on-schedule steps."""
    on = np.abs(np.asarray(dt_h) - target_h) <= tol * target_h
    lens, n = [], 0
    for v in on:
        if v:
            n += 1
        elif n:
            lens.append(n)
            n = 0
    if n:
        lens.append(n)
    return lens


def _chains(t_h, target_h, tol, min_fixes=2):
    """Index arrays of runs in which every fix is target_h (+- tol) after the one before it (t_h: sorted hours)."""
    lo_h, hi_h = target_h * (1 - tol) - 1e-6, target_h * (1 + tol) + 1e-6
    out, i, n = [], 0, len(t_h)
    while i < n:
        run = [i]
        while True:
            k = run[-1]
            a = np.searchsorted(t_h, t_h[k] + lo_h, side="left")
            b = np.searchsorted(t_h, t_h[k] + hi_h, side="right")
            if b <= a:
                break
            run.append(a + int(np.argmin(np.abs(t_h[a:b] - t_h[k] - target_h))))
        if len(run) < min_fixes:
            i += 1
            continue
        out.append(np.asarray(run))
        # Skip fixes closer than one step to the end of this run, or the segmenter would join the two runs
        i = int(np.searchsorted(t_h, t_h[run[-1]] + hi_h, side="right"))
    return out


def chain_schedule(df, target_h, tol):
    """Fixes that follow each other at target_h +- tol*target_h, with their real times.

    Slots (``regularize``) alias with collars on another schedule: 7 h or 9 h collars hit an 8 h slot two or three times
    and then miss for 40 h. Runs are separated by more than (1 + tol) * target_h, so segment with
    max_gap_days just above (1 + tol) * target_h / 24.
    """
    out = []
    for _, g in df.sort_values("timestamp").groupby("uid", sort=False):
        g = g.drop_duplicates("timestamp")
        t_h = ((g["timestamp"] - g["timestamp"].iloc[0]) / pd.Timedelta(hours=1)).to_numpy()
        runs = _chains(t_h, target_h, tol)
        if runs:
            out.append(g.iloc[np.concatenate(runs)])
    return pd.concat(out, ignore_index=True) if out else df.iloc[:0]


def regularize(df, target_h, tol):
    """Resample each individual to a regular target_h schedule: the fix nearest each slot within tol*target_h.

    Slots without a fix are dropped (NatureNet segments at gaps > max_gap_days, so short holes split bursts).
    """
    out = []
    step = pd.Timedelta(hours=target_h)
    tol_td = pd.Timedelta(hours=tol * target_h)
    for uid, g in df.sort_values("timestamp").groupby("uid", sort=False):
        t0 = g["timestamp"].iloc[0].floor(f"{max(int(round(target_h * 60)), 1)}min")
        slots = pd.date_range(t0, g["timestamp"].iloc[-1] + step, freq=step)
        s = pd.DataFrame({"slot": slots})
        m = pd.merge_asof(s, g.rename(columns={"timestamp": "t_fix"}).assign(slot_key=g["timestamp"].values),
                          left_on="slot", right_on="slot_key", direction="nearest", tolerance=tol_td)
        m = m.dropna(subset=["t_fix"]).drop_duplicates(subset=["t_fix"])
        m["timestamp"] = m["slot"]
        out.append(m.drop(columns=["slot", "slot_key"]))
    return pd.concat(out, ignore_index=True) if out else df.iloc[:0]


def timestep_feasibility(st, timesteps_h, tol, min_burst_len):
    rows = []
    for h in timesteps_h:
        n_on, n_steps, n_bursts, burst_steps, ind_ok = 0, 0, 0, 0, 0
        for _, g in st.groupby("uid", sort=False):
            dt = g["dt_h"].dropna().to_numpy()
            # sub-sampling a finer schedule is also feasible: count steps with dt <= target as candidates
            lens = bursts(dt, h, tol)
            good = [l for l in lens if l >= min_burst_len]
            n_on += int(np.sum(np.abs(dt - h) <= tol * h))
            n_steps += len(dt)
            n_bursts += len(good)
            burst_steps += int(np.sum(good))
            ind_ok += bool(good)
        rows.append(dict(timestep_h=h, on_schedule_frac=n_on / max(n_steps, 1), usable_bursts=n_bursts,
                         usable_steps=burst_steps, individuals_with_bursts=ind_ok))
    return pd.DataFrame(rows)


def grid_step_diagnostics(df, timesteps_h, tol, grid_res_deg):
    """Per (timestep, res): fraction of regularised steps that stay / move one cell / jump > one cell."""
    rows = []
    lat_c = float(df["latitude"].median())
    for h in timesteps_h:
        reg = regularize(df, h, tol)
        if len(reg) < 2:
            continue
        reg = reg.sort_values(["uid", "timestamp"])
        same_uid = reg["uid"].eq(reg["uid"].shift()).to_numpy()
        on = (reg["timestamp"].diff().dt.total_seconds() / 3600).sub(h).abs().le(tol * h).to_numpy() & same_uid
        for r in grid_res_deg:
            row = np.floor((90 - reg["latitude"].to_numpy()) / r)
            col = np.floor((reg["longitude"].to_numpy() + 180) / r)
            dr, dc = np.abs(np.diff(row)), np.abs(np.diff(col))
            m = on[1:]
            if not m.any():
                continue
            cheb = np.maximum(dr, dc)[m]
            rows.append(dict(timestep_h=h, grid_res_deg=r,
                             cell_km_ns=r * 111.195, cell_km_ew=r * 111.195 * np.cos(np.deg2rad(lat_c)),
                             n_steps=int(m.sum()), stay_frac=float(np.mean(cheb == 0)),
                             one_cell_frac=float(np.mean(cheb == 1)), multi_cell_frac=float(np.mean(cheb > 1)),
                             median_cells=float(np.median(cheb)), p90_cells=float(np.quantile(cheb, .9))))
    return pd.DataFrame(rows)


def monthly_coverage(df):
    m = df.assign(month=df["timestamp"].dt.to_period("M").astype(str))
    return m.pivot_table(index="uid", columns="month", values="latitude", aggfunc="size", fill_value=0)


def mcp_area_km2(lat, lon):
    """Minimum convex polygon area on a local equirectangular projection (fine for home-range scale)."""
    from scipy.spatial import ConvexHull
    lat, lon = np.asarray(lat), np.asarray(lon)
    if len(lat) < 3:
        return 0.0
    lat0 = np.deg2rad(np.median(lat))
    xy = np.c_[np.deg2rad(lon) * np.cos(lat0) * R_EARTH_KM, np.deg2rad(lat) * R_EARTH_KM]
    try:
        return float(ConvexHull(xy).volume)
    except Exception:  # noqa: BLE001 - collinear points
        return 0.0


def footprints(df):
    rows = []
    for uid, g in df.groupby("uid", sort=False):
        rows.append(dict(uid=uid, mcp_km2=mcp_area_km2(g["latitude"], g["longitude"]),
                         lon_min=g["longitude"].min(), lon_max=g["longitude"].max(),
                         lat_min=g["latitude"].min(), lat_max=g["latitude"].max()))
    return pd.DataFrame(rows)


def recommend(feas, gsteps, min_individuals=3, max_multi_cell=0.1):
    """Largest-sample timestep that keeps enough individuals, then the finest grid with few multi-cell jumps."""
    rec = {}
    ok = feas[feas["individuals_with_bursts"] >= min_individuals]
    if len(ok):
        rec["timestep_h"] = float(ok.sort_values(["usable_steps", "timestep_h"], ascending=[False, True])
                                  .iloc[0]["timestep_h"])
        g = gsteps[(gsteps["timestep_h"] == rec["timestep_h"]) & (gsteps["multi_cell_frac"] <= max_multi_cell)]
        if len(g):
            g = g.sort_values("grid_res_deg")
            rec["grid_res_deg"] = float(g.iloc[0]["grid_res_deg"])
            rec["stay_frac_at_rec"] = float(g.iloc[0]["stay_frac"])
        else:
            rec["note"] = f"every tested grid has > {max_multi_cell:.0%} multi-cell steps at this timestep"
    return rec


def _plots(df, cov, out_dir, did):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: plots skipped ({e})")
        return
    fig, ax = plt.subplots(figsize=(max(6, cov.shape[1] * 0.12), max(3, cov.shape[0] * 0.12)))
    ax.imshow(np.log1p(cov.to_numpy()), aspect="auto", cmap="viridis")
    ax.set_xlabel("month")
    ax.set_ylabel("individual")
    step = max(1, cov.shape[1] // 12)
    ax.set_xticks(range(0, cov.shape[1], step))
    ax.set_xticklabels(cov.columns[::step], rotation=90, fontsize=7)
    ax.set_title(f"{did}: log(1 + fixes) per individual-month")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{did}_coverage.png"), dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 6))
    for _, g in df.groupby("uid", sort=False):
        ax.plot(g["longitude"], g["latitude"], lw=0.3, alpha=0.6)
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title(f"{did}: cleaned fixes")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{did}_map.png"), dpi=150)
    plt.close(fig)


def export_movement_csv(df, path, timestep_h=None, tol=0.2, method="slots"):
    """NatureNet movement_csv: uid, timestamp, latitude, longitude (+ group_id, species, dataset_id)."""
    if timestep_h:
        if method not in ("slots", "chain"):
            raise ValueError(f"export.method {method!r}: use slots or chain")
        df = (chain_schedule if method == "chain" else regularize)(df, timestep_h, tol)
    cols = [c for c in ("uid", "timestamp", "latitude", "longitude", "group_id", "species", "dataset_id")
            if c in df.columns]
    out = df[cols].sort_values(["uid", "timestamp"])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out.to_csv(path, index=False)
    return out


def apply_group_map(df, groups):
    """Attach group_id from ``groups.map_csv`` and drop the uids listed by ``groups.exclude``."""
    if not groups:
        return df
    if groups.get("map_csv") and os.path.exists(groups["map_csv"]):
        if "group_id" in df and df["group_id"].isna().all():
            df = df.drop(columns="group_id")
        elif "group_id" in df:
            df = df.drop(columns="group_id")
            print("NOTE: group_id replaced by the group map")
    df = attach_groups(df, groups)
    n_miss = df.loc[df["group_id"].isna(), "uid"].nunique()
    if n_miss:
        print(f"WARNING: {n_miss} uids have no group; each is treated as its own group")
        df["group_id"] = df["group_id"].where(df["group_id"].notna(), df["uid"])
    if groups.get("exclude") and groups.get("map_csv") and os.path.exists(groups["map_csv"]):
        m = pd.read_csv(groups["map_csv"], dtype=str)
        for col, vals in groups["exclude"].items():
            if col not in m:
                print(f"WARNING: groups.exclude: {col} not in {groups['map_csv']}")
                continue
            bad = set(m.loc[m[col].isin([str(v) for v in vals]), "uid"])
            hit = bad & set(df["uid"])
            print(f"excluded {len(hit)} uids with {col} in {vals}")
            df = df[~df["uid"].isin(bad)]
    return df


def run(cfg, force=False):
    man = read_manifest_or_warn(cfg.get("manifest"), "telemetry audit")
    if man is None:
        return None
    require(man, "telemetry_audit")
    did = man["dataset_id"]
    od = cfg["out_dir"]
    os.makedirs(od, exist_ok=True)
    summ_path = os.path.join(od, "audit_summary.json")
    exp = cfg.get("export") or {}
    if os.path.exists(summ_path) and not force and (not exp.get("path") or os.path.exists(exp["path"])):
        print(f"{did}: audit exists ({summ_path})")
        return json.load(open(summ_path))
    qc = cfg.get("qc", {})
    tol = float(cfg.get("timestep_tolerance", 0.2))
    df = apply_group_map(read_tracks(man["tracks"]), cfg.get("groups"))
    st = step_table(df)
    out = flag_speed_outliers(st, qc.get("max_speed_kmh"))
    ind = individual_table(st, out)
    ind.to_csv(os.path.join(od, "individuals.csv"), index=False)
    clean = df.loc[~out].copy()
    keep = ind.loc[ind["n_fixes"] >= int(qc.get("min_fixes_per_individual", 2)), "uid"]
    dropped_ind = sorted(set(ind["uid"]) - set(keep))
    clean = clean[clean["uid"].isin(keep)]
    st_c = step_table(clean)
    ts = cfg.get("timesteps_h", [1, 2, 4, 6, 12, 24])
    feas = timestep_feasibility(st_c, ts, tol, int(cfg.get("min_burst_len", 6)))
    feas.to_csv(os.path.join(od, "timestep_feasibility.csv"), index=False)
    gsteps = grid_step_diagnostics(clean, ts, tol, cfg.get("grid_res_deg", [0.005, 0.01, 0.02]))
    gsteps.to_csv(os.path.join(od, "grid_steps.csv"), index=False)
    cov = monthly_coverage(clean)
    cov.to_csv(os.path.join(od, "monthly_coverage.csv"))
    fp = footprints(clean)
    fp.to_csv(os.path.join(od, "footprints.csv"), index=False)
    if cfg.get("plots", True):
        _plots(clean, cov, od, did)
    rec = recommend(feas, gsteps, int(cfg.get("min_individuals", 3)), float(cfg.get("max_multi_cell", 0.1)))
    exported = None
    if exp.get("path"):
        ts_exp = exp.get("timestep_h", rec.get("timestep_h"))
        exported = export_movement_csv(clean, exp["path"], ts_exp, tol, exp.get("method", "slots"))
        print(f"{did}: movement_csv {exp['path']} ({len(exported)} fixes, timestep {ts_exp} h)")
    summary = dict(dataset_id=did, n_fixes_clean=int(len(clean)), n_speed_outliers=int(out.sum()),
                   individuals_dropped_min_fixes=dropped_ind, n_individuals=int(clean["uid"].nunique()),
                   time_range=[str(clean["timestamp"].min()), str(clean["timestamp"].max())],
                   months_with_data=int((cov.sum(axis=0) > 0).sum()), median_mcp_km2=float(fp["mcp_km2"].median()),
                   recommendation=rec, export=dict(exp, n_fixes=None if exported is None else int(len(exported))),
                   created=now_utc(), code_versions=code_versions())
    with open(summ_path, "w") as f:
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
