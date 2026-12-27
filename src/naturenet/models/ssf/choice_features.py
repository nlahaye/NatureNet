"""
Derived reward features for an existing iSSF choice table.

    python -m naturenet.models.ssf.choice_features -y naturenet-terrestrial-studies/config/choice/reward_features.yaml

Reads the table ``build_issf`` wrote (same strata, alternatives and states), adds more scene channels and the features
below, and writes parquet. Nothing is refitted or redrawn, so scores stay comparable with earlier benchmarks.

==================== =================================================================================================
``<ch>_sq``          squared distance from the table median, for optima at intermediate values (``square: [elevation]``)
``climb_abs``        |elevation change from the step start| (km); the signed change equals elevation within a choice set
``tpi``              elevation minus the mean within ``tpi_km`` (ridge > 0, valley < 0)
``<ch>_log``         log1p for distances (``log: [road_dist_km_all]``)
``<v>_t<m>``         elevation, slope, north, tpi (1 km) and climb averaged over squares of <m> metres read straight from the
                     30 m elevation tiles, whatever the scene grid (``fine_terrain``; ``_t30`` = the pixel itself)
``sub_<v>``          30 m terrain summarised inside the scene cell of the end point (``fine_terrain.summary``): ``slope``
                     (mean, degrees), ``steep`` and ``north`` (shares of the cell), ``relief`` (height range, m)
``dark``             share of the step with the sun below the horizon (0-1; constant within a choice set)
``season_sin/_cos``  day of year on a circle (constant within a choice set)
``fam_log_n``        log1p of this animal's own earlier fixes within ``radius_km`` of the end point
``fam_log_dist``     log distance (km) to the nearest of them
``t, row, col``      scene and grid cell of the end point (join key for sit_fuse.inference.export_point_features)
==================== =================================================================================================

Familiarity uses only fixes older than ``lag_days`` at the step start and is 0 for the whole choice set until the animal
has ``min_history_days`` of them. It describes attraction to known range, whatever the cause: it can absorb habitat the
other variables miss, so report models with and without it.

Config::

    manifest: .../canada_wolves_state_issf/canada_wolves_issf_manifest.json
    environment: {scene_index_csv: ..., env_meta_json: ..., mode: past_only, max_age_days: 32}
    channels: [aspect_cos, lc_wetland, road_dist_km_all]   # or `all`; added when absent, unknown ones are dropped with a warning
    square: [elevation, slope, ndvi]
    log: [road_dist_km_all]
    tpi_km: 5
    fine_terrain: {dem: {paths: [".../NASADEM_HGT_*.tif"]}, cells_m: [0, 100, 250],
                   summary: {steep_deg: 20, flat_deg: 5}}
    familiarity: {movement_csv: ..., radius_km: 1.0, lag_days: 7, min_history_days: 30}
    out_dir: ...
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from naturenet.telemetry.provenance import code_versions, now_utc
from naturenet.telemetry.schema import read_manifest, read_manifest_or_warn, write_manifest

KM_PER_DEG = 111.195


def sun_elevation(lat, lon, times):
    """Solar elevation (degrees) at UTC ``times``; low-precision formula (about 0.5 degrees), enough for day / night."""
    t = pd.DatetimeIndex(pd.to_datetime(times))
    g = 2 * np.pi / 365.25 * (t.day_of_year.to_numpy() - 1 + (t.hour.to_numpy() - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
           + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    minutes = t.hour.to_numpy() * 60 + t.minute.to_numpy() + t.second.to_numpy() / 60
    ha = np.deg2rad((minutes + eqt + 4 * np.asarray(lon, float)) / 4 - 180)
    la = np.deg2rad(np.asarray(lat, float))
    return np.rad2deg(np.arcsin(np.clip(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha), -1, 1)))


def dark_fraction(lat, lon, t0, t1, n=9):
    """Share of ``n`` evenly spaced times between t0 and t1 with the sun below the horizon."""
    t0, t1 = pd.DatetimeIndex(pd.to_datetime(t0)), pd.DatetimeIndex(pd.to_datetime(t1))
    return np.mean([sun_elevation(lat, lon, t0 + (t1 - t0) * f) < 0 for f in np.linspace(0, 1, n)], axis=0)


def familiarity(tab, tracks, radius_km=1.0, lag_days=7.0, min_history_days=30.0):
    """(fam_log_n, fam_log_dist) per row of ``tab`` from each animal's own fixes older than ``lag_days``."""
    n_out, d_out = np.zeros(len(tab), np.float32), np.zeros(len(tab), np.float32)
    lag, hist = np.timedelta64(int(lag_days * 86400), "s"), np.timedelta64(int(min_history_days * 86400), "s")
    t_all = _naive(tab["time_start"])
    lat, lon = tab["latitude"].to_numpy(float), tab["longitude"].to_numpy(float)
    sid = tab["stratum_id"].to_numpy()
    by = {str(u): g for u, g in tracks.assign(uid=tracks["uid"].astype(str)).groupby("uid")}
    for uid, pos in tab.groupby(tab["uid"].astype(str), sort=False).indices.items():
        g = by.get(uid)
        if g is None:
            continue
        g = g.sort_values("timestamp")
        ft = _naive(g["timestamp"])
        k = np.cos(np.deg2rad(g["latitude"].mean()))
        fx, fy = g["longitude"].to_numpy(float) * k * KM_PER_DEG, g["latitude"].to_numpy(float) * KM_PER_DEG
        pos = pos[np.argsort(sid[pos], kind="stable")]
        for q in np.split(pos, np.flatnonzero(np.diff(sid[pos])) + 1):
            cut = t_all[q[0]] - lag
            m = int(np.searchsorted(ft, cut, side="right"))
            if m == 0 or cut - ft[0] < hist:
                continue
            d2 = (lon[q][:, None] * k * KM_PER_DEG - fx[None, :m]) ** 2 + (lat[q][:, None] * KM_PER_DEG - fy[None, :m]) ** 2
            n_out[q] = np.log1p((d2 <= radius_km ** 2).sum(1))
            d_out[q] = np.log(np.sqrt(d2.min(1)) + 0.1)
    return n_out, d_out


def _naive(x):
    return pd.DatetimeIndex(pd.to_datetime(x, utc=True)).tz_convert(None).to_numpy("datetime64[ns]")


def terrain_position(elev, res_deg, lat_mid, km):
    """Elevation minus its mean over a (2 km + 1 cell) box around each cell; missing cells are ignored."""
    from scipy.ndimage import uniform_filter
    ny = 2 * max(1, int(round(km / (res_deg * KM_PER_DEG)))) + 1
    nx = 2 * max(1, int(round(km / (res_deg * KM_PER_DEG * np.cos(np.deg2rad(lat_mid)))))) + 1
    ok = np.isfinite(elev)
    s = uniform_filter(np.where(ok, elev, 0).astype(np.float64), (ny, nx), mode="nearest")
    w = uniform_filter(ok.astype(np.float64), (ny, nx), mode="nearest")
    return np.where(ok & (w > 0), elev - s / np.maximum(w, 1e-9), np.nan).astype(np.float32)


def fine_terrain(tab, cfg):
    """Terrain at the exact start and end points for each averaging size (``cells_m``; 0 = the pixel itself)."""
    import glob
    from naturenet.telemetry.cell_size import TERRAIN, terrain_at
    cells = [int(c) for c in cfg.get("cells_m", [0])]
    if cfg["dem"].get("paths") and not any(glob.glob(p) for p in cfg["dem"]["paths"]):
        print(f"WARNING: no elevation tiles match {cfg['dem']['paths']}; no fine terrain features")
        return tab, dict(cells_m=[])
    end = terrain_at(tab["latitude"].to_numpy(float), tab["longitude"].to_numpy(float), cells, cfg["dem"])
    first = tab.drop_duplicates("stratum_id")
    start = terrain_at(first["lat_start"].to_numpy(float), first["lon_start"].to_numpy(float), cells, cfg["dem"])
    pos = pd.Series(np.arange(len(first)), first["stratum_id"]).loc[tab["stratum_id"]].to_numpy()
    new = {}
    for c in cells:
        s = f"_t{c or 30}"
        for k, v in enumerate(TERRAIN):
            new[{"elev": "elevation"}.get(v, v) + s] = end[c][:, k]
        new["climb" + s] = np.abs(end[c][:, 0] - start[c][pos, 0]) / 1000
    d = pd.DataFrame(new, index=tab.index).astype(np.float32)
    return pd.concat([tab, d], axis=1), dict(cells_m=[c or 30 for c in cells], missing_share=float(d.isna().any(axis=1).mean()))


def cell_terrain(tab, st, cfg):
    """30 m terrain summarised over the scene cell that holds each end point (the same for every point in a cell)."""
    from naturenet.telemetry.cell_size import SUMMARY, terrain_in_cells
    opt = cfg["summary"] if isinstance(cfg["summary"], dict) else {}
    r, c, inside = st.rowcol(tab["latitude"].to_numpy(), tab["longitude"].to_numpy())
    cell, back = np.unique(r[inside] * st.nx + c[inside], return_inverse=True)
    v = terrain_in_cells(cell // st.nx, cell % st.nx, dict(lon_min=st.lon_min, lat_max=st.lat_max, res=st.res), cfg["dem"], **opt)
    out = np.full((len(tab), len(SUMMARY)), np.nan, np.float32)
    out[inside] = v[back]
    d = pd.DataFrame(out, columns=[f"sub_{k}" for k in SUMMARY], index=tab.index)
    return pd.concat([tab, d], axis=1), dict(opt, cells=len(cell), missing_share=float(d.isna().any(axis=1).mean()))


def add_features(tab, st, cfg):
    """Return (table with the derived columns, info dict). ``st``: SceneStack or None (movement / time features only)."""
    tab, info = tab.reset_index(drop=True).copy(), {}
    if st is not None:
        want = cfg.get("channels") or []
        want = list(st.channels) if want == "all" else list(want)
        info["unknown_channels"] = [c for c in want if c not in st.channels]
        if info["unknown_channels"]:
            print(f"WARNING: channels not in the scenes, dropped: {info['unknown_channels']}")
        add = [c for c in want if c in st.channels and c not in tab]
        lat, lon = tab["latitude"].to_numpy(), tab["longitude"].to_numpy()
        if add:
            v = st.sample(lat, lon, tab["time"].to_numpy(), add)
            tab = pd.concat([tab, pd.DataFrame({c: v[c] for c in add}, index=tab.index)], axis=1)
        r, c, inside = st.rowcol(lat, lon)
        pick, _ = st.scene_for(tab["time"].to_numpy())
        ok = inside & (pick >= 0)
        tab["t"] = np.where(ok, st.index["t"].to_numpy()[np.clip(pick, 0, None)], -1).astype(np.int32)
        tab["row"], tab["col"] = np.where(ok, r, -1).astype(np.int32), np.where(ok, c, -1).astype(np.int32)
        if "elevation" in st.channels:
            e = st.scene(0)[st.channels.index("elevation")].astype(np.float32).copy()
            fv = st.meta.get("fill_value")
            if fv is not None:
                e[e == fv] = np.nan
            r0, c0, in0 = st.rowcol(tab["lat_start"].to_numpy(), tab["lon_start"].to_numpy())
            end, start = np.full(len(tab), np.nan), np.full(len(tab), np.nan)
            end[inside], start[in0] = e[r[inside], c[inside]], e[r0[in0], c0[in0]]
            tab["climb_abs"] = (np.abs(end - start) / 1000).astype(np.float32)
            if cfg.get("tpi_km"):
                tp = terrain_position(e, st.res, (st.lat_min + st.lat_max) / 2, float(cfg["tpi_km"]))
                tab["tpi"] = np.where(inside, tp[np.clip(r, 0, st.ny - 1), np.clip(c, 0, st.nx - 1)], np.nan)
    ft = cfg.get("fine_terrain")
    if ft:
        tab, info["fine_terrain"] = fine_terrain(tab, ft)
        if ft.get("summary") and info["fine_terrain"]["cells_m"]:
            if st is None:
                print("WARNING: no scenes, so no terrain summaries per scene cell")
            else:
                tab, info["terrain_summary"] = cell_terrain(tab, st, ft)
    info["square_centre"] = {}
    for c in cfg.get("square") or []:
        if c in tab:
            m, s = float(tab[c].median()), float(tab[c].std()) or 1.0
            tab[f"{c}_sq"], info["square_centre"][c] = ((tab[c] - m) / s) ** 2, m
    for c in cfg.get("log") or []:
        if c in tab:
            tab[f"{c}_log"] = np.log1p(tab[c].clip(lower=0))
    first = tab.drop_duplicates("stratum_id").set_index("stratum_id")
    d = pd.Series(dark_fraction(first["lat_start"], first["lon_start"], first["time_start"], first["time"]), first.index)
    tab["dark"] = tab["stratum_id"].map(d).to_numpy(float)
    ang = 2 * np.pi * pd.to_datetime(tab["time"]).dt.day_of_year.to_numpy() / 365.25
    tab["season_sin"], tab["season_cos"] = np.sin(ang), np.cos(ang)
    f = cfg.get("familiarity")
    if f:
        if os.path.exists(f["movement_csv"]):
            tr = pd.read_csv(f["movement_csv"], usecols=["uid", "timestamp", "latitude", "longitude"])
            tab["fam_log_n"], tab["fam_log_dist"] = familiarity(
                tab, tr, float(f.get("radius_km", 1)), float(f.get("lag_days", 7)), float(f.get("min_history_days", 30)))
            info["familiarity"] = dict(f, share_with_history=float(np.mean(tab["fam_log_dist"] != 0)))
        else:
            print(f"WARNING: {f['movement_csv']} not found; no familiarity features")
    return tab, info


def run(cfg, force=False):
    man = read_manifest_or_warn(cfg.get("manifest"), "reward features")
    if man is None:
        return None
    did, od = man["dataset_id"], cfg["out_dir"]
    out, mp = os.path.join(od, f"{did}_choices.parquet"), os.path.join(od, f"{did}_manifest.json")
    if os.path.exists(out) and os.path.exists(mp) and not force:
        print(f"exists: {out}")
        return read_manifest(mp)
    os.makedirs(od, exist_ok=True)
    tab = pd.read_csv(man["choices"], dtype={"uid": str, "group_id": str}, parse_dates=["time", "time_start"])
    env, st = cfg.get("environment"), None
    if env and os.path.exists(env["scene_index_csv"]) and os.path.exists(env["env_meta_json"]):
        from naturenet.environment.scene_stack import SceneStack
        st = SceneStack(env["scene_index_csv"], env["env_meta_json"], mode=env.get("mode", "past_only"),
                        max_age_days=env.get("max_age_days"), cache_size=2)
    elif env:
        print("WARNING: environment scenes missing; only movement, time and familiarity features are added")
    tab, info = add_features(tab, st, cfg)
    f8 = [c for c in tab.columns if tab[c].dtype == np.float64 and c not in ("latitude", "longitude", "lat_start", "lon_start")]
    tab[f8] = tab[f8].astype(np.float32)
    tab.to_parquet(out + ".tmp", index=False, compression="zstd")
    os.replace(out + ".tmp", out)
    miss = {c: float(v) for c, v in tab.isna().mean().items() if v > 0 and c != "group_id"}
    print(f"{did}: {tab['stratum_id'].nunique()} strata, {len(tab.columns)} columns; missing: {json.dumps(miss)}")
    skip = ("stratum_id", "alt_id", "chosen", "uid", "group_id", "time", "time_start", "t", "row", "col")
    m = {k: v for k, v in man.items() if k not in ("choices", "features", "created", "code_versions")}
    write_manifest(mp, dict(m, choices=out, features=[c for c in tab.columns if c not in skip],
                            source_manifest=cfg["manifest"], reward_features=info, missing_share=miss, created=now_utc(),
                            code_versions=code_versions()))
    return read_manifest(mp)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        if run(yaml.safe_load(f), force=a.force) is None:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
