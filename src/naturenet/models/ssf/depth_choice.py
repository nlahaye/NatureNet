"""
Dive depth in step-selection tables.

    python -m naturenet.models.ssf.depth_choice matched -y <config>     # ocean at the depths a seal has been using
    python -m naturenet.models.ssf.depth_choice layers  -y <config>     # depth layer as part of the choice

matched  For every end point of a point table: temperature and oxygen at the typical day and night dive depths of that
         animal. The depths come from its dives in the ``recent_days`` before the step starts (never from the step
         itself) and are the same for all end points of a step. ``fixed`` holds the same variables at the median day and
         night depth of all dives, so both sets have the same size. Animals without enough recent dives get the fixed
         depths (share reported).
layers   Per step one day dive and one night dive near its end. Options = end point x depth layer down to the seafloor,
         chosen = the observed end point and the layer of the deepest point of that dive. Each option carries
         temperature, oxygen and micronekton density at that layer, the layer as indicator columns, and the share of the
         animal's own recent dives in that layer (before the step). ``cells: 0`` keeps the observed end point only: where
         in the water column, given the place.

Every condition is also read from the wrong-year scene of the same cell (``__nullyr``). Micronekton groups sit in three
pelagic layers bounded by 1.5, 4.5 and 10.5 euphotic depths (at most 1000 m) and change layer between day and night
(Copernicus product GLOBAL_MULTIYEAR_BGC_001_033); beyond the last boundary their density is 0.

Config::

    points: <points.parquet>            # stratum_id, alt_id, chosen, uid, time, time_start, t, row, col ...
    wrong_year_points: <points.parquet> # stratum_id, alt_id, t (scene of the wrong year), row, col
    dives: <dives.parquet>              # naturenet.telemetry.dives
    scene_index_csv: ...
    env_meta_json: ...
    variables: {temp: thetao, o2: o2}   # channels <name>_<depth>m
    recent_days: 5
    min_dives: 10
    layers: [0, 200, 400, 600, 800, 1000]     # edges, m; the last layer is open
    cells: 10                           # other end points kept per step (drawn at random)
    dive_window_h: 12
    keep_columns: [group_id, ...]       # copied from the point table
    out: <parquet>
"""
from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

from .choice_features import sun_elevation

NULL = "__nullyr"
KEY = ["t", "row", "col"]
# group -> (layer by day, layer by night); 0 = epipelagic, 1 = upper, 2 = lower mesopelagic
MICRONEKTON = {"mnkc_epi": (0, 0), "mnkc_umeso": (1, 1), "mnkc_mumeso": (1, 0), "mnkc_lmeso": (2, 2),
               "mnkc_mlmeso": (2, 1), "mnkc_hmlmeso": (2, 0)}
DEFAULT_ZEU = 80.0


def levels(channels, var):
    """[(depth, channel)] of ``var`` in depth order."""
    out = [(float(m.group(1)), c) for c in channels if (m := re.fullmatch(re.escape(var) + r"_(\d+)m", c))]
    if len(out) < 2:
        raise SystemExit(f"STOP: fewer than two depth levels of {var!r} in the scenes ({[c for _, c in out]})")
    return sorted(out)


def profile_at(z, V, depth):
    """Linear interpolation of profiles V (n, levels) at ``depth`` (n,); below the deepest value the deepest value."""
    V, d, z = np.asarray(V, float), np.asarray(depth, float), np.asarray(z, float)
    ok = np.isfinite(V)
    last = np.where(ok.any(1), V.shape[1] - 1 - ok[:, ::-1].argmax(1), 0)
    d = np.clip(d, z[0], z[last])
    hi = np.clip(np.searchsorted(z, d, side="left"), 1, len(z) - 1)
    hi = np.minimum(hi, np.maximum(last, 1))
    i = np.arange(len(V))
    a, b = V[i, hi - 1], V[i, hi]
    w = (d - z[hi - 1]) / (z[hi] - z[hi - 1])
    return np.where(w <= 0, a, np.where(w >= 1, b, a + w * (b - a)))


def prey_density(biomass, zeu, depth, night):
    """Micronekton density (g m-3) at ``depth``; biomass: group -> g m-2 (n,)."""
    zeu = np.where(np.isfinite(zeu) & (zeu > 0), zeu, DEFAULT_ZEU)
    b1, b2 = np.minimum(1.5 * zeu, 1000.0), np.minimum(4.5 * zeu, 1000.0)
    b3 = np.maximum(np.minimum(10.5 * zeu, 1000.0), b2 + 1.0)
    lay = np.where(depth < b1, 0, np.where(depth < b2, 1, np.where(depth < b3, 2, 3)))
    thick = np.choose(np.minimum(lay, 2), [b1, np.maximum(b2 - b1, 1.0), b3 - b2])
    tot, seen = np.zeros(len(depth)), np.zeros(len(depth), bool)
    for g, v in biomass.items():
        here = np.where(night, MICRONEKTON[g][1], MICRONEKTON[g][0]) == lay
        seen |= np.isfinite(v)
        tot += np.where(here, np.maximum(np.nan_to_num(v), 0.0), 0.0)
    return np.where(seen, tot / thick, np.nan)


def scene_values(cells, index, meta, channels, workers=8):
    """Values of ``channels`` at the rows (t, row, col) of ``cells``; NaN without a scene."""
    import zarr
    ci, fill = [meta["channels"].index(c) for c in channels], meta.get("fill_value")
    u = cells[(cells["t"] >= 0) & (cells["row"] >= 0)][KEY].astype(np.int64).drop_duplicates().sort_values(KEY)
    u = u.reset_index(drop=True)
    path = index.set_index("t")["path"].to_dict()
    X = np.full((len(u), len(ci)), np.nan, np.float32)
    row, col = u["row"].to_numpy(), u["col"].to_numpy()

    def one(item):
        t, q = item
        if t not in path or not os.path.exists(path[t]):
            return 1
        v = np.asarray(zarr.open_array(path[t], mode="r")[...], np.float32)[:, row[q], col[q]][ci].T
        X[q] = v if fill is None else np.where(v == fill, np.nan, v)
        return 0

    with ThreadPoolExecutor(workers) as ex:
        lost = sum(ex.map(one, u.groupby("t").indices.items()))
    if lost:
        print(f"WARNING: {lost}/{u['t'].nunique()} scenes missing")
    if not np.isfinite(X).any():
        raise SystemExit("STOP: no scene value found at any end point")
    return cells[KEY].astype(np.int64).merge(pd.concat([u, pd.DataFrame(X, columns=channels)], axis=1), on=KEY,
                                             how="left")[channels].to_numpy(np.float32)


def read_dives(path, uids):
    d = pd.read_parquet(path, columns=["uid", "dive_start", "max_depth_m", "latitude", "longitude"])
    d["uid"] = d["uid"].astype(str)
    for c in ("max_depth_m", "latitude", "longitude"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[d["uid"].isin(set(uids))].dropna()
    d = d[d["max_depth_m"].between(15, 2500)].sort_values(["uid", "dive_start"]).reset_index(drop=True)
    if d.empty:
        raise SystemExit("STOP: no dive of the tracked animals in the dive table (check the uid columns)")
    d["night"] = sun_elevation(d["latitude"], d["longitude"], d["dive_start"]) < 0
    return d


def recent(dives, steps, days, fun):
    """fun(dives of the ``days`` before time_start) per row of ``steps`` (uid, time_start)."""
    out, span = [None] * len(steps), np.timedelta64(int(days * 86400), "s")
    by = dict(list(dives.groupby("uid")))
    steps = steps.reset_index(drop=True)
    for u, s in steps.groupby("uid"):
        g = by.get(u)
        if g is None:
            continue
        x = g["dive_start"].to_numpy("datetime64[ns]")
        dep, ngt = g["max_depth_m"].to_numpy(), g["night"].to_numpy()
        for i, t in zip(s.index, s["time_start"].to_numpy("datetime64[ns]")):
            lo, hi = np.searchsorted(x, [t - span, t])                       # dives that began before the step
            out[i] = fun(dep[lo:hi], ngt[lo:hi])
    return out


def load(cfg):
    p = pd.read_parquet(cfg["points"])
    p["uid"] = p["uid"].astype(str)
    for c in ("time", "time_start"):
        p[c] = pd.to_datetime(p[c])
    w = pd.read_parquet(cfg["wrong_year_points"], columns=["stratum_id", "alt_id", "t"]).rename(columns={"t": "t_wy"})
    p = p.merge(w, on=["stratum_id", "alt_id"], how="left", validate="one_to_one")
    p["t_wy"] = p["t_wy"].fillna(-1)
    with open(cfg["env_meta_json"]) as f:
        meta = json.load(f)
    return p, read_dives(cfg["dives"], p["uid"].unique()), pd.read_csv(cfg["scene_index_csv"]), meta


def year_cells(p, wrong):
    c = p[["row", "col"]].copy()
    c["t"] = p["t_wy"] if wrong else p["t"]
    return c


def matched(cfg):
    p, dives, index, meta = load(cfg)
    n_min = int(cfg.get("min_dives", 10))
    typical = [float(dives.loc[dives["night"] == n, "max_depth_m"].median()) for n in (False, True)]
    steps = p.drop_duplicates("stratum_id")[["stratum_id", "uid", "time_start"]].reset_index(drop=True)

    def fun(d, n):
        return [float(np.median(d[n == k])) if (n == k).sum() >= n_min else np.nan for k in (False, True)]

    z = np.array([r or [np.nan, np.nan] for r in recent(dives, steps, float(cfg.get("recent_days", 5)), fun)], float)
    own = np.isfinite(z)
    steps[["day", "night"]] = np.where(own, z, typical)
    m = p[["stratum_id"]].merge(steps, on="stratum_id", how="left")
    lev = {k: levels(meta["channels"], v) for k, v in cfg["variables"].items()}
    ch = [c for l in lev.values() for _, c in l] + ["depth_m"]
    out = p[["stratum_id", "alt_id"]].copy()
    stats = {}
    for suf, wrong in (("", False), (NULL, True)):
        X = scene_values(year_cells(p, wrong), index, meta, ch, int(cfg.get("workers", 8)))
        floor = np.where(np.isfinite(X[:, -1]), np.maximum(X[:, -1], 1.0), np.inf)
        k = 0
        for v, l in lev.items():
            V, k = X[:, k:k + len(l)], k + len(l)
            for name, dep in (("matched", {"day": m["day"], "night": m["night"]}),
                              ("fixed", {"day": typical[0], "night": typical[1]})):
                for per, d in dep.items():
                    y = profile_at([q for q, _ in l], V, np.minimum(np.broadcast_to(np.asarray(d, float), len(p)), floor))
                    c = f"{v}_{per}_{name}"
                    if not suf:
                        stats[c] = (np.nanmean(y), np.nanstd(y) or 1.0)
                    y = (y - stats[c][0]) / stats[c][1]
                    out[c + suf], out[c + "_sq" + suf] = y.astype(np.float32), (y ** 2).astype(np.float32)
    rep = dict(steps=len(steps), typical_day_m=typical[0], typical_night_m=typical[1],
               share_with_own_day_depth=float(own[:, 0].mean()), share_with_own_night_depth=float(own[:, 1].mean()),
               own_depth_day_p10_p90=[float(x) for x in np.nanquantile(z[:, 0], [.1, .9])] if own[:, 0].any() else None,
               own_depth_night_p10_p90=[float(x) for x in np.nanquantile(z[:, 1], [.1, .9])] if own[:, 1].any() else None)
    if own.mean() < 0.3:
        print(f"WARNING: only {own.mean():.0%} of the steps have enough recent dives; both depth sets are nearly the same")
    save(out, rep, cfg["out"])


def layers(cfg):
    p, dives, index, meta = load(cfg)
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    edges = np.asarray(cfg["layers"], float)
    mid, nl = (edges[:-1] + edges[1:]) / 2, len(edges) - 1
    names = [f"L{int(a)}" for a in edges[:-1]]
    ref = int(np.argmin(np.abs(mid - 500)))
    c0 = p[(p["chosen"] == 1) & (p["t"] >= 0) & (p["row"] >= 0)].drop_duplicates("stratum_id")
    n_steps = p["stratum_id"].nunique()

    # one day dive and one night dive near the end of the step
    dives["r"] = rng.random(len(dives))
    win = np.timedelta64(int(float(cfg.get("dive_window_h", 12)) * 3600), "s")
    by, pick = dict(list(dives.groupby("uid"))), []
    for r in c0[["stratum_id", "uid", "time"]].itertuples(index=False):
        g = by.get(r.uid)
        if g is None:
            continue
        x, t = g["dive_start"].to_numpy("datetime64[ns]"), np.datetime64(r.time, "ns")
        lo, hi = np.searchsorted(x, [t - win, t + win])
        q = g.iloc[lo:hi]
        for n in (False, True):
            s = q[q["night"] == n]
            if len(s):
                pick.append((r.stratum_id, n, float(s["max_depth_m"].iloc[int(s["r"].to_numpy().argmin())])))
    if not pick:
        raise SystemExit("STOP: no dive within the window around any step end")
    pick = pd.DataFrame(pick, columns=["step", "night", "dive_depth_m"])
    pick["layer"] = np.clip(np.searchsorted(edges, pick["dive_depth_m"], side="right") - 1, 0, nl - 1)

    # the animal's own habit: smoothed share of its recent dives of the same period in every layer
    steps = c0[["stratum_id", "uid", "time_start"]].reset_index(drop=True)
    def fun(d, n):
        k = np.clip(np.searchsorted(edges, d, side="right") - 1, 0, nl - 1)
        h = [np.bincount(k[n == q], minlength=nl) + 1.0 for q in (False, True)]
        return [x / x.sum() for x in h]
    habit = recent(dives, steps, float(cfg.get("recent_days", 5)), fun)
    H = np.array([h if h is not None else np.full((2, nl), 1.0 / nl) for h in habit])         # step, period, layer
    hrow = pd.Series(np.arange(len(steps)), index=steps["stratum_id"])

    k = int(cfg.get("cells", 10))
    p["_r"] = np.where(p["chosen"] == 1, -1.0, rng.random(len(p)))
    q = p[p["stratum_id"].isin(pick["step"])].sort_values(["stratum_id", "_r"])
    q = q[q.groupby("stratum_id").cumcount() <= k].reset_index(drop=True)
    keep = [c for c in cfg.get("keep_columns", []) if c in q]
    lost = [c for c in cfg.get("keep_columns", []) if c not in q]
    if lost:
        print(f"WARNING: columns not in the point table: {lost}")
    pick["stratum_new"] = np.arange(len(pick))
    lev = {a: levels(meta["channels"], b) for a, b in cfg["variables"].items()}
    prey = [g for g in MICRONEKTON if g in meta["channels"]]
    ch = [c for l in lev.values() for _, c in l] + prey + (["zeu"] if "zeu" in meta["channels"] else []) + ["depth_m"]
    if "zeu" not in ch:
        print(f"WARNING: no euphotic depth (zeu) in the scenes; {DEFAULT_ZEU:.0f} m used for the micronekton layers")
    X = {suf: scene_values(year_cells(q, w), index, meta, ch, int(cfg.get("workers", 8)))
         for suf, w in (("", False), (NULL, True))}
    q["_i"] = np.arange(len(q))
    r = pick.merge(q[["stratum_id", "alt_id", "chosen", "_i"]], left_on="step", right_on="stratum_id").drop(
        columns="stratum_id")
    n = len(r)
    r = r.loc[r.index.repeat(nl)].reset_index(drop=True)
    j = np.tile(np.arange(nl), n)
    i, night = r["_i"].to_numpy(), r["night"].to_numpy(bool)
    floor = X[""][i, -1]
    out = pd.DataFrame(dict(stratum_id=r["stratum_new"].to_numpy(), alt_id=r["alt_id"].to_numpy() * nl + j,
                            chosen=((r["chosen"] == 1) & (r["layer"] == j)).astype(np.int8), uid=q["uid"].to_numpy()[i],
                            night=night.astype(np.float32), layer=j.astype(np.int8),
                            dive_depth_m=r["dive_depth_m"].astype(np.float32)))
    for c in keep:
        v = q[c].to_numpy()[i]
        out[c] = v.astype(np.float32) if q[c].dtype.kind == "f" else v
    for a, nm in enumerate(names):
        if a != ref:
            out[nm] = (j == a).astype(np.float32)
    out["habit"] = np.log(H[hrow.loc[r["step"]].to_numpy(), night.astype(int), j]).astype(np.float32)
    stats = {}
    for suf in ("", NULL):
        Y, a = X[suf][i], 0
        d = np.minimum(mid[j], np.where(np.isfinite(Y[:, -1]), np.maximum(Y[:, -1], 1.0), np.inf))
        cols = {}
        for v, l in lev.items():
            cols[v] = profile_at([z for z, _ in l], Y[:, a:a + len(l)], d)
            a += len(l)
        if prey:
            b = {g: Y[:, a + m] for m, g in enumerate(prey)}
            zeu = Y[:, ch.index("zeu")] if "zeu" in ch else np.full(len(Y), np.nan)
            cols["prey"] = np.log10(prey_density(b, zeu, d, night) + 1e-5)
        for v, y in cols.items():
            if not suf:
                stats[v] = (np.nanmean(y), np.nanstd(y) or 1.0)
            y = (y - stats[v][0]) / stats[v][1]
            out[f"{v}_z{suf}"] = y.astype(np.float32)
            if v != "prey":
                out[f"{v}_z_sq{suf}"] = (y ** 2).astype(np.float32)
    open_water = edges[j] < floor * float(cfg.get("seafloor_slack", 1.25))      # a cell mean hides canyons
    lost = int(out.loc[~open_water, "chosen"].sum())
    out = out[open_water]
    ok = out.groupby("stratum_id")["chosen"].transform("sum") == 1
    out = out[ok & (out.groupby("stratum_id")["alt_id"].transform("size") >= 2)].reset_index(drop=True)
    seen = out.loc[out["chosen"] == 1].groupby("night")["layer"].value_counts(normalize=True).unstack(fill_value=0)
    rep = dict(steps=int(n_steps), steps_with_dives=int(pick["step"].nunique()), choices=int(out["stratum_id"].nunique()),
               rows=int(len(out)), chosen_below_seafloor=lost, layers=names, reference_layer=names[ref],
               share_with_recent_dives=float(np.mean([h is not None for h in habit])), micronekton_groups=len(prey),
               layer_share_day=seen.loc[0.0].round(3).to_dict() if 0.0 in seen.index else {},
               layer_share_night=seen.loc[1.0].round(3).to_dict() if 1.0 in seen.index else {})
    rep = json.loads(json.dumps(rep, default=str))
    save(out, rep, cfg["out"])


def save(out, rep, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(os.path.splitext(path)[0] + "_report.json", "w") as f:
        json.dump(rep, f, indent=1)
    out.to_parquet(path + ".tmp", index=False, compression="zstd")
    os.replace(path + ".tmp", path)
    print(json.dumps(rep, indent=1))
    print(f"{len(out)} rows -> {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["matched", "layers"])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    if os.path.exists(cfg["out"]) and not a.force:
        print(f"exists: {cfg['out']}")
        return
    {"matched": matched, "layers": layers}[a.what](cfg)


if __name__ == "__main__":
    main()
