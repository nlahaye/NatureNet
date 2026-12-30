"""
Continuous views of the environment and of the decision context for ring choice tables on map cells (plan 22): the same
scenes described in more ways than the value in the cell, each written as columns beside every table for map_swirl.

    python -m naturenet.models.ssf.step_views -y <config> [--only canada_wolves] [--force]

Writes ``layers_views.parquet`` (keys stratum_id, alt_id) and ``layers_views.json`` beside each table in ``manifests``;
map_swirl reads it with ``own_join``. The choice tables themselves are not changed. These are views next to the values
in the cell, not replacements; the marine models on map cells have the same ones (models.irl.cell_views).

Environment, per variable <c> of the scenes (environment.scene_stack: the scene of the step start, past_only)::

    pa_<c>     path      mean of <c> at ``path_points`` points on the straight line from the start to the cell (the last one
                         in the cell; the start itself is left out). Staying = the value in the cell.
    fr_<c>     front     size of the gradient of <c> in the cell, per km: edges and fronts, whatever the value
    up_<c>     uphill    gradient of <c> in the START cell along the direction to the cell, per km: does it move towards
                         more of <c>? 0 for staying. Steering by conditions rather than choosing them
    mf_<c>     memory    -(value in the cell - m)^2, m = mean of <c> at the starts of this and the earlier steps of the run,
                         each in its own scene, weights halving every ``half_life_h`` hours: does it seek what it just had?
    wy_<c>     wrong     value in the cell from the scene of the same date in another year (``years`` later, or earlier
    wypa_<c>   year      when that is past the last scene); only for channels that change between scenes. A view that holds
                         only for the right year is about the conditions, not about the place.

Decision context (the same for every cell of a step; for products with reward variables and for the switching)::

    sm_s<h>, sm_c<h>     smooth season: harmonics ``harmonics`` of the day of year (season_sin / cos are the first one)
    pk_<c>_d             season so far: <c> at the start now minus ``lag_days`` before (snow melting or building up,
                         green-up under way). Known before the step
    mg_spring, mg_autumn phase of the animal's own migration that year: tanh((day - middle of its spring / autumn move) /
                         scale_days), from migration_timing segments (plan 19); 0 for residents and unknown years.
    mg_migrant           1 migrant, 0 resident, NaN unknown. RETROSPECTIVE: the dates come from the whole year's track, as
                         time left to a haul-out does for seals. Read it as a description of timing, not as a forecast

Config::

    manifests: [.../canada_wolves_c250k400_rings_reward/canada_wolves_issf_manifest.json, ...]
    environment: {scene_index_csv: ..., env_meta_json: ..., max_age_days: 32}
    views:
      columns: [ndvi, snow, elevation, lc_forest, road_dist_km_all_log]   # pa_, fr_, up_
      path_points: 5
      memory: {columns: [ndvi, snow, elevation, lc_forest], half_life_h: 48}
      wrong_year: {columns: [ndvi, snow], years: 1}
      trend: {columns: [snow, ndvi], lag_days: 16}
      harmonics: [2, 3]
      migration: {segments: {canada_caribou: .../migration/canada_caribou/segments.parquet}, scale_days: 15}

A channel that is not in the scenes is left out with a warning; a step without a usable scene gets NaN (counted as average in
the fits, as everywhere in map_swirl). Only the window of the scenes around the table's cells is read.
"""
from __future__ import annotations

import argparse
import functools
import warnings
import json
import os

import numpy as np
import pandas as pd
import yaml

KM = 111.195
COLS = ["stratum_id", "alt_id", "row", "col", "time_start", "lat_start", "lon_start", "uid", "seq_id"]


# --- scenes ----------------------------------------------------------------------------------------------------------------

class Window:
    """The scenes of a SceneStack, read only inside the rows / columns of one table (plus a margin for gradients)."""

    def __init__(self, st, r0, r1, c0, c1, cache=24):
        self.st = st
        self.r0, self.r1 = max(int(r0) - 2, 0), min(int(r1) + 3, st.ny)
        self.c0, self.c1 = max(int(c0) - 2, 0), min(int(c1) + 3, st.nx)
        self.fill = st.meta.get("fill_value")
        self.read = functools.lru_cache(maxsize=cache)(self._read)

    def _read(self, j, ch):
        import zarr
        j = 0 if ch in self.st.static else int(j)
        a = zarr.open_array(self.st.index["path"].iat[j], mode="r")
        z = np.asarray(a[self.st.channels.index(ch), self.r0:self.r1, self.c0:self.c1], np.float32)
        if self.fill is not None:
            z[z == self.fill] = np.nan
        return z

    def at(self, z, r, c):
        """Values of a window array at grid rows / columns (NaN outside)."""
        r, c = np.asarray(r, np.int64) - self.r0, np.asarray(c, np.int64) - self.c0
        ok = (r >= 0) & (r < z.shape[0]) & (c >= 0) & (c < z.shape[1])
        out = np.full(r.shape, np.nan, np.float32)
        out[ok] = z[r[ok], c[ok]]
        return out

    def gradient(self, z, lat):
        """(north, east) gradient per km of a window array; ``lat`` = latitude of the window rows."""
        dy = self.st.res * KM
        gr, gc = np.gradient(z)
        dx = dy * np.cos(np.deg2rad(lat))[:, None]
        return -gr / dy, gc / dx


def rowcol(st, lat, lon):
    r, c, inside = st.rowcol(lat, lon)
    return np.where(inside, r, -10 ** 6), np.where(inside, c, -10 ** 6)


def by_scene(pick):
    return {int(j): k for j, k in pd.Series(np.arange(len(pick))).groupby(pick).indices.items() if j >= 0}


# --- environment views -----------------------------------------------------------------------------------------------------

def environment(t, st, W, cfg, out):
    v = cfg.get("views") or {}
    def want(cs, what):
        lost = sorted(set(cs) - set(st.channels))
        if lost:
            print(f"WARNING: {what}: not in the scenes, left out: {lost}")
        return [c for c in cs if c in st.channels]
    cols = want(v.get("columns") or [], "views")
    mem = dict(v.get("memory") or {})
    mcols = want(mem.get("columns") or [], "memory")
    wy = dict(v.get("wrong_year") or {})
    wcols = want(wy.get("columns") or [], "wrong_year")
    stat = [c for c in wcols if c in st.static]
    if stat:
        print(f"WARNING: wrong_year: {stat} do not change between scenes; left out")
    wcols = [c for c in wcols if c not in st.static]
    n_pts = int(v.get("path_points", 5))
    la0, lo0 = t["lat_start"].to_numpy(float), t["lon_start"].to_numpy(float)
    la1 = st.lat_max - (t["row"].to_numpy(float) + 0.5) * st.res
    lo1 = st.lon_min + (t["col"].to_numpy(float) + 0.5) * st.res
    r0, c0 = rowcol(st, la0, lo0)
    r1, c1 = t["row"].to_numpy(np.int64), t["col"].to_numpy(np.int64)
    pts = [rowcol(st, la0 + (la1 - la0) * k / n_pts, lo0 + (lo1 - lo0) * k / n_pts) for k in range(1, n_pts + 1)]
    e = (lo1 - lo0) * KM * np.cos(np.deg2rad(la0))
    nn = (la1 - la0) * KM
    L = np.hypot(e, nn)
    move = L > 1e-6
    ue, un = np.where(move, e / np.maximum(L, 1e-9), 0), np.where(move, nn / np.maximum(L, 1e-9), 0)
    time = t["time_start"].to_numpy("datetime64[ns]")
    pick, _ = st.scene_for(time)
    lat_rows = st.lat_max - (np.arange(W.r0, W.r1) + 0.5) * st.res
    for c in cols:
        out[f"pa_{c}"], out[f"fr_{c}"], out[f"up_{c}"] = (np.full(len(t), np.nan, np.float32) for _ in range(3))
    start = {c: np.full(len(t), np.nan, np.float32) for c in mcols}
    cell = {c: np.full(len(t), np.nan, np.float32) for c in mcols}
    for j, k in by_scene(pick).items():
        for c in dict.fromkeys(cols + mcols):
            z = W.read(j, c)
            if c in cols:
                p = np.nanmean(np.stack([W.at(z, pr[k], pc[k]) for pr, pc in pts]), 0) if n_pts else W.at(z, r1[k], c1[k])
                out[f"pa_{c}"][k] = np.where(move[k], p, W.at(z, r1[k], c1[k]))
                gn, ge = W.gradient(z, lat_rows)
                out[f"fr_{c}"][k] = np.hypot(W.at(gn, r1[k], c1[k]), W.at(ge, r1[k], c1[k]))
                out[f"up_{c}"][k] = np.where(move[k], np.nan_to_num(W.at(gn, r0[k], c0[k]) * un[k] + W.at(ge, r0[k], c0[k]) * ue[k]), 0)
            if c in mcols:
                start[c][k], cell[c][k] = W.at(z, r0[k], c0[k]), W.at(z, r1[k], c1[k])
    if mcols:
        m = memory_means(t, start, float(mem.get("half_life_h", 48)))
        for c in mcols:
            out[f"mf_{c}"] = -(cell[c] - m[c]) ** 2
    if wcols:
        yrs = int(wy.get("years", 1))
        tw = pd.DatetimeIndex(time) + pd.DateOffset(years=yrs)
        late = tw.to_numpy("datetime64[ns]") > st.dates[-1]
        tw = np.where(late, (pd.DatetimeIndex(time) - pd.DateOffset(years=yrs)).to_numpy("datetime64[ns]"), tw.to_numpy("datetime64[ns]"))
        pw, _ = st.scene_for(tw)
        for c in wcols:
            out[f"wy_{c}"], out[f"wypa_{c}"] = np.full(len(t), np.nan, np.float32), np.full(len(t), np.nan, np.float32)
        for j, k in by_scene(pw).items():
            for c in wcols:
                z = W.read(j, c)
                v1 = W.at(z, r1[k], c1[k])
                out[f"wy_{c}"][k] = v1
                p = np.nanmean(np.stack([W.at(z, pr[k], pc[k]) for pr, pc in pts]), 0) if n_pts else v1
                out[f"wypa_{c}"][k] = np.where(move[k], p, v1)
        return dict(wrong_year_years=yrs, wrong_year_earlier_share=float(late.mean()), wrong_year_without_scene=float((pw < 0).mean()))
    return {}


def memory_means(t, start, half_life_h):
    """Per row: mean of each variable at the starts of this and the earlier steps of its run, halving every half_life_h."""
    f = t.groupby("stratum_id", sort=False).head(1)
    f = f.assign(_t=(pd.to_datetime(f["time_start"]) - pd.Timestamp(0)) / pd.Timedelta(hours=1)).sort_values(["uid", "seq_id", "_t"], kind="stable")
    idx = f.index.to_numpy()
    seq = (f["uid"].astype(str) + "|" + f["seq_id"].astype(str)).to_numpy()
    new = np.r_[True, seq[1:] != seq[:-1]]
    dt = np.r_[0.0, np.diff(f["_t"].to_numpy())]
    a = np.where(new, 0.0, 0.5 ** (np.clip(dt, 0, None) / max(half_life_h, 1e-9)))
    pos = pd.Series(np.arange(len(idx)), index=f["stratum_id"].to_numpy())
    back = pos.loc[t["stratum_id"].to_numpy()].to_numpy()
    out = {}
    for c, v in start.items():
        x = v[idx].astype(float)
        num = den = 0.0
        m = np.full(len(idx), np.nan)
        for i in range(len(idx)):                                        # runs are short loops of plain floats
            ok = np.isfinite(x[i])
            num = (x[i] if ok else 0.0) + a[i] * num
            den = (1.0 if ok else 0.0) + a[i] * den
            m[i] = num / den if den > 0 else np.nan
        out[c] = m[back].astype(np.float32)
    return out


# --- decision context --------------------------------------------------------------------------------------------------------

def context(t, st, W, cfg, out, species):
    v = cfg.get("views") or {}
    time = pd.DatetimeIndex(t["time_start"])
    doy = (time.day_of_year.to_numpy() - 1 + time.hour.to_numpy() / 24) / 365.25
    for h in v.get("harmonics") or []:
        out[f"sm_s{h}"], out[f"sm_c{h}"] = np.sin(2 * np.pi * h * doy).astype(np.float32), np.cos(2 * np.pi * h * doy).astype(np.float32)
    info = {}
    tr = dict(v.get("trend") or {})
    tcols = [c for c in tr.get("columns") or [] if c in st.channels and c not in st.static]
    if set(tr.get("columns") or []) - set(tcols):
        print(f"WARNING: trend: left out (not in the scenes or static): {sorted(set(tr.get('columns') or []) - set(tcols))}")
    if tcols:
        r0, c0 = rowcol(st, t["lat_start"].to_numpy(float), t["lon_start"].to_numpy(float))
        now, _ = st.scene_for(time.to_numpy("datetime64[ns]"))
        before, _ = st.scene_for((time - pd.Timedelta(days=float(tr.get("lag_days", 16)))).to_numpy("datetime64[ns]"))
        val = {c: [np.full(len(t), np.nan, np.float32), np.full(len(t), np.nan, np.float32)] for c in tcols}
        for i, pk in enumerate((now, before)):
            for j, k in by_scene(pk).items():
                for c in tcols:
                    val[c][i][k] = W.at(W.read(j, c), r0[k], c0[k])
        same = (now == before) & (now >= 0)
        for c in tcols:
            out[f"pk_{c}_d"] = np.where(same, 0, val[c][0] - val[c][1]).astype(np.float32)
        info["trend_same_scene_share"] = float(same.mean())
    mg = dict(v.get("migration") or {})
    p = (mg.get("segments") or {}).get(species)
    for c in ("mg_spring", "mg_autumn", "mg_migrant"):
        out[c] = np.full(len(t), np.nan, np.float32)
    if mg and (not p or not os.path.exists(p)):
        print(f"WARNING: {species}: no migration segments ({p}); run plan 19 first. mg_ columns left empty")
    elif p:
        s = pd.read_parquet(p)
        s = s.assign(uid=s["uid"].astype(str), year=s["year"].astype(int)).drop_duplicates(["uid", "year"]).set_index(["uid", "year"])
        key = pd.MultiIndex.from_arrays([t["uid"].astype(str).to_numpy(), time.year.to_numpy()])
        s = s.reindex(key)
        found = s["status"].notna().to_numpy()
        mig = (s["status"] == "migrant").to_numpy()
        sc = float(mg.get("scale_days", 15))
        d = time.day_of_year.to_numpy(float)
        for c, a, b in (("mg_spring", "spring_departure", "spring_arrival"), ("mg_autumn", "autumn_departure", "autumn_arrival")):
            mid = (s[a].to_numpy(float) + s[b].to_numpy(float)) / 2 if a in s and b in s else np.full(len(t), np.nan)
            out[c] = np.where(mig & np.isfinite(mid), np.tanh((d - mid) / sc), np.where(found, 0, np.nan)).astype(np.float32)
        out["mg_migrant"] = np.where(found & np.isin(s["status"].to_numpy(), ["migrant", "resident"]), mig, np.nan).astype(np.float32)
        info.update(migration_found_share=float(found.mean()), migrant_step_share=float(mig.mean()),
                    migration_note="retrospective: dates found from the whole year's track")
    return info


# --- tables ---------------------------------------------------------------------------------------------------------------

def species_of(path, cfg):
    names = list(((cfg.get("views") or {}).get("migration") or {}).get("segments") or {})
    return next((n for n in names if n in os.path.basename(os.path.dirname(path))), os.path.basename(os.path.dirname(path)).split("_c")[0])


def run(cfg, only=(), force=False):
    from naturenet.environment.scene_stack import SceneStack
    from naturenet.models.ssf.layer_features import store
    env = cfg["environment"]
    for p in (env["scene_index_csv"], env["env_meta_json"]):
        if not os.path.exists(p):
            raise SystemExit(f"STOP: {p} missing; build the scenes first (plan 12)")
    st = SceneStack(env["scene_index_csv"], env["env_meta_json"], mode="past_only", max_age_days=env.get("max_age_days", 32))
    n = 0
    for mp in cfg["manifests"]:
        if only and not any(o in mp for o in only):
            continue
        if not os.path.exists(mp):
            print(f"WARNING: no choice table {mp}; skipped")
            continue
        folder = os.path.dirname(mp)
        out_p = os.path.join(folder, "layers_views.parquet")
        if os.path.exists(out_p) and not force:
            print(f"{os.path.basename(folder)}: views done; kept")
            n += 1
            continue
        with open(mp) as f:
            t = pd.read_parquet(json.load(f)["choices"], columns=COLS)
        t["time_start"] = pd.to_datetime(t["time_start"], utc=True).dt.tz_convert(None)
        ok = (t["row"] >= 0) & (t["col"] >= 0)
        r0, c0 = rowcol(st, t["lat_start"].to_numpy(float), t["lon_start"].to_numpy(float))
        rr = np.r_[t["row"][ok].to_numpy(), r0[r0 >= 0]]
        cc = np.r_[t["col"][ok].to_numpy(), c0[c0 >= 0]]
        W = Window(st, rr.min(), rr.max(), cc.min(), cc.max())
        print(f"{os.path.basename(folder)}: {len(t)} rows, {t['stratum_id'].nunique()} steps, window {W.r1 - W.r0} x {W.c1 - W.c0} cells", flush=True)
        new = {}
        info = environment(t, st, W, cfg, new)
        info.update(context(t, st, W, cfg, new, species_of(mp, cfg)))
        for c in new:
            new[c] = np.where(ok.to_numpy(), new[c], np.nan).astype(np.float32) if not c.startswith(("sm_", "pk_", "mg_")) else new[c]
        first = (t["alt_id"] == 0).to_numpy()
        d = pd.concat([t[["stratum_id", "alt_id"]].reset_index(drop=True), pd.DataFrame(new).astype(np.float32)], axis=1)
        miss = {c: round(float(d[c].isna().mean()), 4) for c in new}
        store(d, out_p, dict(info, n_steps=int(t["stratum_id"].nunique()), missing_share=miss,
                             used_minus_drawn={c: float(np.nanmean(d[c][first]) - np.nanmean(d[c][~first])) for c in new if not c.startswith(("sm_", "pk_", "mg_"))},
                             future_information="none, except mg_ (retrospective migration dates)", config=cfg.get("views")))
        print(f"{os.path.basename(folder)}: views, missing share {json.dumps(miss)}")
        bad = [c for c, s in miss.items() if s > 0.2 and not c.startswith("mg_")]
        if bad:
            print(f"WARNING: more than 20 % missing in {bad}; such cells count as average in the fits")
        n += 1
    if not n:
        raise SystemExit("STOP: no choice table found; run plans 14 and 16 first")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--only", action="append", default=[], help="only manifests whose path contains this")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                  # means of paths with no cell on the map
        run(cfg, a.only, a.force)


if __name__ == "__main__":
    main()
