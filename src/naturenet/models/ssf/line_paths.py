"""
Seismic lines along the path of each step (plan 20): do wolves travel on lines, and do caribou cross or avoid them?

    python -m naturenet.models.ssf.layer_features -y <layers config> --group paths     # layers_paths.parquet beside each table
    python -m naturenet.models.ssf.line_paths -y <speed config> --speed               # speed on and off lines, per mode and season

The path of a step (and of each drawn alternative) is the straight line from the fix where the step starts (lat_start,
lon_start) to the centre of the cell, read every ``step_km``. Columns (one row per stratum_id, alt_id):

lp_on      share of the path within ``buffer_km`` of a line
lp_along   share of the path within the buffer and heading along the line (angle under ``along_deg``)
lp_cross   times the path enters the buffer, per km of path (crossing lines)
lp_logkm   log(km of path + 0.05), to let the effect of lines change with the length of the step
lpd_*      the same with only lines whose date in ``date_field`` is before the year of the step (31 % of lines have none and
           are left out: a stricter, smaller view without future lines)
lpx_*      the same with the lines moved ``placebo_km`` north: as dense and as straight as the real lines, but not where
           the animal went. They should add nothing.

Two-hourly (wolves) and eight-hourly (caribou) steps are not straight: these columns describe the straight path only, and
lines are a snapshot (plan 17). Cells whose line tiles were asked for but did not arrive get missing values.

Config (layers config of plan 17 plus)::

    paths: {buffer_km: 0.05, step_km: 0.025, along_deg: 30, placebo_km: 11, k: 4, chunk: 20000}

Speed config::

    out_dir: .../plan20/speed
    species:
      canada_wolves: {manifest: .../canada_wolves_issf_manifest.json, fits: .../modes/fits, model: forest_paths_shared, k: 2}
    bins: [0, 0.001, 0.25, 0.5, 1.01]               # lp_on of the used step
    n_boot: 1000
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import yaml

from naturenet.models.ssf import layer_features as lf

R_KM = 6371.0
SEASONS = np.array(["winter", "spring", "summer", "autumn"])        # DJF, MAM, JJA, SON


def _unit_xyz(lat, lon):
    a, b = np.deg2rad(lat), np.deg2rad(lon)
    return np.c_[np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)]


def path_km(lat0, lon0, lat1, lon1):
    """Length in km of short straight paths (flat Earth around the start)."""
    return np.hypot((lat1 - lat0) * lf.KM, (lon1 - lon0) * lf.KM * np.cos(np.deg2rad(lat0)))


def path_features(lat0, lon0, lat1, lon1, year, lines, opt, shift_km=0.0):
    """(m, 4) lp_on, lp_along, lp_cross, lp_logkm of straight paths; ``lines`` = (tree, east, north, year of each piece) or None.
    ``year``: year of each path; pieces dated on or after it (or undated) are left out when ``opt['dated']``."""
    m = len(lat0)
    L = path_km(lat0, lon0, lat1, lon1)
    out = np.zeros((m, 4))
    out[:, 3] = np.log(L + 0.05)
    if lines is None or not m:
        return out
    tree, ex, ny, yr = lines
    step, buf = float(opt.get("step_km", 0.025)), float(opt.get("buffer_km", 0.05))
    cos_al, k = np.cos(np.deg2rad(float(opt.get("along_deg", 30)))), int(opt.get("k", 4))
    n = np.maximum(2, np.ceil(L / step).astype(int) + 1)
    j = np.repeat(np.arange(m), n)
    w = (np.arange(len(j)) - np.repeat(np.cumsum(n) - n, n)) / (n[j] - 1)
    la = lat0[j] + (lat1 - lat0)[j] * w - shift_km / lf.KM            # moving the path south = moving the lines north
    lo = lon0[j] + (lon1 - lon0)[j] * w
    d, i = tree.query(_unit_xyz(la, lo), k=k, distance_upper_bound=buf / R_KM)
    d, i = d.reshape(len(j), k), i.reshape(len(j), k)
    near = np.isfinite(d)
    if opt.get("dated"):
        ii = np.clip(i, 0, len(yr) - 1)
        near &= (yr[ii] > 0) & (yr[ii] < year[j][:, None])
    on = near.any(1)
    first = np.argmax(near, 1)                                          # nearest kept piece
    pi = np.clip(i[np.arange(len(j)), first], 0, len(ex) - 1)
    pe = np.c_[(lon1 - lon0) * lf.KM * np.cos(np.deg2rad(lat0)), (lat1 - lat0) * lf.KM] / np.maximum(L, 1e-9)[:, None]
    al = on & (np.abs(pe[j, 0] * ex[pi] + pe[j, 1] * ny[pi]) > cos_al) & (L[j] > 1e-6)
    enter = np.r_[on[0], on[1:] & ~on[:-1]]
    enter[np.cumsum(n) - n] = on[np.cumsum(n) - n]                     # a path that starts on a line enters it once
    out[:, 0] = np.bincount(j, on, m) / n
    out[:, 1] = np.bincount(j, al, m) / n
    out[:, 2] = np.bincount(j, enter, m) / np.maximum(L, 0.25)
    return out


def line_index(cfg):
    """(tree, east, north, year) of the line pieces and the download record, or (None, tiles, info) without lines."""
    from scipy.spatial import cKDTree
    x, tiles, dates, info = lf.read_lines(cfg, detail=True)
    if not tiles:
        raise SystemExit(f"no line tiles in {cfg['seismic']['dir']}; run the download first")
    if not len(x):
        return None, tiles, info
    return (cKDTree(_unit_xyz(x[:, 1], x[:, 0])), x[:, 3], x[:, 4], x[:, 5].astype(int)), tiles, dict(info, n_pieces=len(x))


def path_group(cfg):
    g, o, po = lf.grid_of(cfg), cfg["seismic"], dict(cfg.get("paths") or {})
    lines, tiles, info = line_index(cfg)
    with open(os.path.join(cfg["out_dir"], "area.json")) as f:
        ar = json.load(f)
    shift, chunk = float(po.get("placebo_km", 11)), int(po.get("chunk", 20000))
    names = ["on", "along", "cross", "logkm"]
    for folder, t in lf.tables(cfg):
        out = os.path.join(folder, "layers_paths.parquet")
        if os.path.exists(out) and not cfg.get("force"):
            print(f"{os.path.basename(folder)}: paths done; kept")
            continue
        la1, lo1 = lf.centres(t["cell"].to_numpy(), g)
        key = pd.DataFrame(dict(a=t["lat_start"].round(6), b=t["lon_start"].round(6), c=t["cell"], y=t["time_start"].dt.year))
        u, back = np.unique(key.to_numpy(float), axis=0, return_inverse=True)   # one path per start and cell
        back = back.ravel()
        ul1, uo1 = lf.centres(u[:, 2].astype(np.int64), g)
        ok = u[:, 2] >= 0
        for sid, box in o["sources"].items():                           # every tile that was asked for must have arrived
            asked = (uo1 >= box[0]) & (uo1 < box[2]) & (ul1 >= box[1]) & (ul1 < box[3])
            ok &= ~asked | lf.inside_boxes(uo1, ul1, tiles.get(sid, []), ar["tile_deg"])
        cols = {}
        for pre, extra, sh in (("lp", {}, 0.0), ("lpd", dict(dated=True), 0.0), ("lpx", {}, shift)):
            v = np.full((len(u), 4), np.nan)
            for a in range(0, len(u), chunk):
                s = slice(a, a + chunk)
                v[s] = path_features(u[s, 0], u[s, 1], ul1[s], uo1[s], u[s, 3], lines, dict(po, **extra), sh)
            v[~ok, :3] = np.nan
            cols.update({f"{pre}_{n}": v[back, i] for i, n in enumerate(names) if not (pre != "lp" and n == "logkm")})
        first = (t["alt_id"] == 0).to_numpy()
        lf.write_group(folder, t, cols, "paths", dict(info, buffer_km=po.get("buffer_km", 0.05), step_km=po.get("step_km", 0.025),
                                                      placebo_km=shift, n_paths=len(u),
                                                      used_share_on_line=float(np.nanmean(cols["lp_on"][first] > 0)),
                                                      used_mean_on=float(np.nanmean(cols["lp_on"][first])),
                                                      drawn_mean_on=float(np.nanmean(cols["lp_on"][~first])),
                                                      straight_path="2 h / 8 h steps are drawn as straight lines",
                                                      future_information="lp_ and lpx_: snapshot; lpd_: only lines dated before the step"))


# --- speed on and off lines --------------------------------------------------------------------------------------------

def modes_of(fits, model, k):
    """stratum_id -> mode (largest probability, from the past and the step) on held-out steps of every fold, or None."""
    ps = sorted(glob.glob(os.path.join(fits, f"{model}_k{k}_f*.npz")))
    if not ps:
        return None
    out = []
    for p in ps:
        with np.load(p, allow_pickle=False) as z:
            te = z["test"].astype(bool)
            out.append(pd.Series(np.argmax(z["modes"][te], 1), index=z["stratum_id"][te]))
    return pd.concat(out)


def speeds(cfg):
    rows, rng = [], np.random.default_rng(int(cfg.get("seed", 0)))
    bins, nb = np.asarray(cfg.get("bins", [0, 0.001, 0.25, 0.5, 1.01]), float), int(cfg.get("n_boot", 1000))
    labels = [f"{bins[i]:g}-{bins[i + 1]:g}" for i in range(len(bins) - 1)]
    for sp, o in cfg["species"].items():
        if not os.path.exists(o["manifest"]):
            print(f"WARNING: {sp}: no table {o['manifest']}; skipped")
            continue
        with open(o["manifest"]) as f:
            tp = json.load(f)["choices"]
        lp = os.path.join(os.path.dirname(o["manifest"]), "layers_paths.parquet")
        if not os.path.exists(lp):
            print(f"WARNING: {sp}: no {lp}; run --group paths first")
            continue
        t = pd.read_parquet(tp, columns=["stratum_id", "alt_id", "role", "uid", "time", "time_start", "lat_start", "lon_start",
                                         "latitude", "longitude"])
        t = t[t["role"] == 0].merge(pd.read_parquet(lp, columns=["stratum_id", "alt_id", "lp_on"]), on=["stratum_id", "alt_id"])
        h = (pd.to_datetime(t["time"], utc=True) - pd.to_datetime(t["time_start"], utc=True)).dt.total_seconds().to_numpy() / 3600
        t["kmh"] = path_km(t["lat_start"].to_numpy(), t["lon_start"].to_numpy(), t["latitude"].to_numpy(), t["longitude"].to_numpy()) / h
        t["season"] = SEASONS[(pd.to_datetime(t["time_start"]).dt.month.to_numpy() % 12) // 3]
        t["bin"] = pd.cut(t["lp_on"], bins, right=False, labels=labels)
        m = modes_of(o["fits"], o["model"], int(o.get("k", 2))) if o.get("fits") else None
        if m is None:
            print(f"WARNING: {sp}: no fits of {o.get('model')}; speeds without modes")
        t["mode"] = t["stratum_id"].map(m).fillna(-1).astype(int) if m is not None else -1
        t = t[np.isfinite(t["kmh"]) & t["bin"].notna()]
        for (md, se), g in list(t.groupby(["mode", "season"])) + [((md, "all"), g) for md, g in t.groupby("mode")]:
            an = g["uid"].unique()
            byu = {u: x for u, x in g.groupby("uid")}
            boot = []
            for _ in range(nb):                                         # animals drawn with replacement
                s = pd.concat([byu[u] for u in rng.choice(an, len(an))])
                boot.append(s.groupby("bin", observed=False)["kmh"].median().reindex(labels).to_numpy())
            boot = np.array(boot)
            med = g.groupby("bin", observed=False)["kmh"].median().reindex(labels)
            cnt = g.groupby("bin", observed=False).agg(n=("kmh", "size"), animals=("uid", "nunique")).reindex(labels)
            for i, b in enumerate(labels):
                r = boot[:, i] / boot[:, 0]
                rows.append(dict(species=sp, mode=int(md), season=se, on_line=b, n_steps=int(cnt["n"].iloc[i]),
                                 n_animals=int(cnt["animals"].iloc[i]), median_kmh=float(med.iloc[i]),
                                 low=float(np.nanquantile(boot[:, i], 0.025)), high=float(np.nanquantile(boot[:, i], 0.975)),
                                 ratio_to_off=float(med.iloc[i] / med.iloc[0]), ratio_low=float(np.nanquantile(r, 0.025)),
                                 ratio_high=float(np.nanquantile(r, 0.975))))
    os.makedirs(cfg["out_dir"], exist_ok=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(cfg["out_dir"], "line_speeds.csv"), index=False, float_format="%.4f")
    print(f"line_speeds.csv: {len(d)} rows")
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--paths", action="store_true", help="the same as layer_features --group paths")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    if a.paths:
        path_group(cfg)
    if a.speed:
        speeds(cfg)


if __name__ == "__main__":
    main()
