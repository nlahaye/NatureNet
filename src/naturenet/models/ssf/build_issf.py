"""
Tracks -> annotated iSSF choice table (+ manifest) for run_choice_benchmark.

    python -m naturenet.models.ssf.build_issf -y naturenet-terrestrial-studies/config/choice/canada_wolves_issf.yaml

Config::

    manifest: /data/.../canada_wolves_manifest.json   # telemetry manifest (needs build_candidate_steps)
    movement_csv: /data/.../canada_wolves_movement_2h.csv   # regularised audit export
    n_alt: 10
    seed: 0
    max_dt_h: 3                     # drop steps whose interval exceeds this (irregular fixes)
    environment:                    # optional end-point annotation
      scene_index_csv: /data/.../canada_scene_index.csv
      env_meta_json: /data/.../canada_env_meta.json
      mode: past_only               # historical_replay | past_only | issuance
      max_age_days: 16
      channels: [ndvi, snow, elevation, slope, ruggedness, lc_forest]   # absent ones are dropped with a warning
      sample_time: end              # end | start of the step
      null_year: {suffix: __nullyr, max_age_days: 3, min_cover: 0.9, channels: null}   # optional control: the same
                                    # end points and days of year in another year (one shift per track), so a model
                                    # can be tested against "same place and season, wrong ocean"
      states: {template: "/data/.../cop_env_nes_t{t}.zarr.no_heir.clust.data_*clusters.no_geo.tif", scale: 1000}
                                    # optional: SIT-FUSE cluster id of every end point (column state; {t} = scene_index t)
    central_place: true             # d_home_km, trip_day, trip_year (candidates.add_central_place)
    replica: null                   # k: use the k-th location-error copy (uids <uid>__augk) of an augmented CSV
    regularize_h: null              # resample movement_csv first (needed for augmented CSVs at a finer step)
    context:                        # stratum-level indicator columns
      winter: {months: [11, 12, 1, 2, 3, 4]}
      pm: {uid_csv: /data/.../nes_animals.csv, column: trip, values: [PM]}     # 1 for the listed uids
      pm_day: {product: [pm, trip_day]}                                        # product of existing columns
      # lion_recent: {encounters_csv: /data/.../encounters_lions_zebras.csv, side: b, max_km: 1, window_h: 24}
      #   (telemetry.overlap output; 1 when this animal had a close approach within window_h before the step;
      #    sets capability observed_encounters for workflow encounter_conditioned_choice)
    out_dir: /data/.../choice/canada_wolves_issf

Writes ``<dataset_id>_issf_choices.csv``, ``tentative.json`` and ``<dataset_id>_issf_manifest.json`` (choice_sets
True + the source track capabilities). Reused when present unless --force.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from naturenet.telemetry.provenance import code_versions, now_utc
from naturenet.telemetry.schema import read_manifest, read_manifest_or_warn, require, write_manifest

from .candidates import add_central_place, annotate, build_candidates, fit_tentative


def run(cfg, force=False):
    tm = read_manifest_or_warn(cfg.get("manifest"), "iSSF candidates")
    if tm is None:
        return None
    require(tm, "build_candidate_steps")
    did = tm["dataset_id"]
    od = cfg["out_dir"]
    os.makedirs(od, exist_ok=True)
    out = os.path.join(od, f"{did}_issf_choices.csv")
    mp = os.path.join(od, f"{did}_issf_manifest.json")
    if os.path.exists(out) and os.path.exists(mp) and not force:
        print(f"exists: {out}")
        return read_manifest(mp)
    if not os.path.exists(cfg["movement_csv"]):
        print(f"WARNING: iSSF candidates: movement_csv not found, skipping: {cfg['movement_csv']} (run the audit first)")
        return None
    tr = pd.read_csv(cfg["movement_csv"], parse_dates=["timestamp"])
    tr["uid"] = tr["uid"].astype(str)
    tr = _select_tracks(tr, cfg)
    if tr is None:
        return None
    tent = fit_tentative(tr)
    with open(os.path.join(od, "tentative.json"), "w") as f:
        json.dump(tent, f, indent=1)
    tab = build_candidates(tr, tent, int(cfg.get("n_alt", 10)), int(cfg.get("seed", 0)),
                           max_dt_h=cfg.get("max_dt_h"))
    if tab.empty:
        print("WARNING: no usable steps (need three consecutive fixes within max_dt_h); nothing written")
        return None
    env = cfg.get("environment")
    feats = ["sl", "log_sl", "cos_ta"]
    future_frac, null_info, dropped = None, None, []
    if cfg.get("central_place"):
        tab = add_central_place(tab, tr)
        feats.append("d_home_km")
    if env:
        from naturenet.environment.scene_stack import SceneStack
        if os.path.exists(env["scene_index_csv"]) and os.path.exists(env["env_meta_json"]):
            st = SceneStack(env["scene_index_csv"], env["env_meta_json"], mode=env.get("mode", "past_only"),
                            max_age_days=env.get("max_age_days"),
                            composite_window_days=env.get("composite_window_days"))
            chans = list(env.get("channels") or st.channels)
            dropped = [c for c in chans if c not in st.channels]
            if dropped:
                print(f"WARNING: channels not in the scenes, dropped: {dropped}")
            chans = [c for c in chans if c in st.channels]
            tcol = {"start": "time_start", "end": "time"}[env.get("sample_time", "end")]
            tab = annotate(tab, st, chans, time_col=tcol)
            future_frac = float(tab["_future_info"].mean())
            feats += chans
            if env.get("states"):
                tab["state"] = sample_states(tab, st, tab[tcol], env["states"])
                feats.append("state")
            if env.get("null_year"):
                tab, names, null_info = annotate_null_year(tab, env, chans, st, tcol, int(cfg.get("seed", 0)))
                feats += names
        else:
            print("WARNING: environment scenes missing; writing movement-only choice table")
    enc_ctx = False
    for name, spec in (cfg.get("context") or {}).items():
        if "encounters_csv" in spec:
            tab[name] = encounter_indicator(tab, spec)
            enc_ctx = True
        elif "uid_csv" in spec:
            tab[name] = uid_indicator(tab, spec)
        elif "product" in spec:
            tab[name] = tab[list(spec["product"])].astype(float).prod(axis=1)
        else:
            m = pd.to_datetime(tab["time"]).dt.month
            tab[name] = m.isin(spec.get("months", [])).astype(float)
    tab.to_csv(out, index=False)
    caps = dict(tm["capabilities"], choice_sets=True)
    if enc_ctx:
        caps["observed_encounters"] = True
    return write_manifest(mp, dict(dataset_id=f"{did}_issf", choices=out, source_manifest=cfg["manifest"],
                                   features=feats, context=list((cfg.get("context") or {}).keys()),
                                   tentative=tent, n_strata=int(tab["stratum_id"].nunique()),
                                   env_mode=(env or {}).get("mode"), future_info_frac=future_frac,
                                   dropped_columns=dropped, null_year=null_info, replica=cfg.get("replica"),
                                   capabilities=caps, created=now_utc(), code_versions=code_versions())) and \
        read_manifest(mp)


def _select_tracks(tr, cfg):
    """Originals only (or location-error copy ``replica``, renamed to the original uid), optionally resampled."""
    rep = cfg.get("replica")
    is_aug = tr["uid"].str.contains(r"__aug\d+$")
    if rep is not None:
        tr = tr[tr["uid"].str.endswith(f"__aug{int(rep)}")].copy()
        tr["uid"] = tr["uid"].str.replace(r"__aug\d+$", "", regex=True)
    elif is_aug.any():
        print(f"NOTE: {int(is_aug.sum())} fixes of location-error copies left out (set replica: k to use a copy)")
        tr = tr[~is_aug].copy()
    keep = cfg.get("uids_csv")          # restrict to the uids (and take the groups) of another table
    if keep:
        if not os.path.exists(keep):
            print(f"WARNING: uids_csv not found, skipping: {keep}")
            return None
        k = pd.read_csv(keep, dtype={"uid": str}, usecols=lambda c: c in ("uid", "group_id")).drop_duplicates("uid")
        tr = tr[tr["uid"].isin(set(k["uid"]))]
        if "group_id" in k:
            tr = tr.drop(columns="group_id", errors="ignore").merge(k, on="uid", how="left")
    if tr.empty:
        print(f"WARNING: no fixes left (replica {rep}); nothing written")
        return None
    if cfg.get("regularize_h"):
        from naturenet.telemetry.audit import regularize
        tr = regularize(tr, float(cfg["regularize_h"]), float(cfg.get("timestep_tolerance", 0.2)))
    return tr


def annotate_null_year(tab, env, chans, st, tcol, seed):
    """Sample the dynamic channels at the same end points and day of year, but in another year.

    Every track gets one whole-year shift, drawn at random from the shifts whose scenes cover at least ``min_cover``
    of its steps (the best shift when none does). Returns (table, new column names, summary)."""
    from naturenet.environment.scene_stack import SceneStack
    sp = env["null_year"] if isinstance(env["null_year"], dict) else {}
    suf, cover = sp.get("suffix", "__nullyr"), float(sp.get("min_cover", 0.9))
    dyn = [c for c in (sp.get("channels") or chans) if c in chans and c not in st.static]
    if not dyn:
        return tab, [], dict(channels=[])
    ns = SceneStack(env["scene_index_csv"], env["env_meta_json"], mode="historical_replay",
                    max_age_days=sp.get("max_age_days", 3))
    t = pd.to_datetime(tab[tcol])
    years = np.unique(pd.DatetimeIndex(ns.dates).year)
    rng = np.random.default_rng(seed + 1)
    shifted = t.copy()
    used = {}
    for uid, pos in tab.groupby("uid", sort=True).indices.items():
        u = pd.DatetimeIndex(t.iloc[pos].unique())
        y0 = int(u[0].year)
        opts = []
        for y in years:
            if y == y0:
                continue
            j, _ = ns.scene_for(u + pd.DateOffset(years=int(y - y0)))
            opts.append((float(np.mean(j >= 0)), int(y - y0)))
        if not opts:
            continue
        good = [o for o in opts if o[0] >= cover] or [max(opts)]
        c, s = good[int(rng.integers(len(good)))]
        used[str(uid)] = [s, round(c, 3)]
        shifted.iloc[pos] = (t.iloc[pos] + pd.DateOffset(years=s)).to_numpy()
    done = tab["uid"].astype(str).isin(used).to_numpy()
    v = ns.sample(tab["latitude"].to_numpy(), tab["longitude"].to_numpy(), shifted.to_numpy(), dyn)
    names = []
    for c in dyn:
        tab[c + suf] = np.where(done, v[c], np.nan)
        names.append(c + suf)
    if env.get("states"):
        tab["state" + suf] = np.where(done, sample_states(tab, ns, shifted, env["states"]), np.nan)
        names.append("state" + suf)
    low = [u for u, (_, c) in used.items() if c < cover]
    if low or len(used) < tab["uid"].nunique():
        print(f"WARNING: null year: {len(low)} tracks below min_cover, {tab['uid'].nunique() - len(used)} without "
              "another year")
    return tab, names, dict(channels=dyn, suffix=suf, year_shift={u: s for u, (s, _) in used.items()})


def sample_states(tab, st, times, spec):
    """SIT-FUSE cluster id (raster value * scale) at every end point, from the raster of the scene ``st`` picks for its
    time. NaN without a raster, over land or outside the grid. Rasters are north-up like the scenes and may lack the
    last rows / columns when those hold no valid pixel."""
    import glob
    import warnings

    import rasterio
    r, c, inside = st.rowcol(tab["latitude"].to_numpy(), tab["longitude"].to_numpy())
    pick, _ = st.scene_for(times)
    out = np.full(len(tab), np.nan, np.float32)
    lost = 0
    js = np.unique(pick[(pick >= 0) & inside])
    for j in js:
        hits = glob.glob(spec["template"].replace("{t}", str(int(st.index["t"].iat[j]))))
        if not hits:
            lost += 1
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")          # no georeferencing in *.no_geo.tif
            with rasterio.open(max(hits, key=os.path.getmtime)) as src:
                a = src.read(1)
        m = np.flatnonzero((pick == j) & inside)
        m = m[(r[m] < a.shape[0]) & (c[m] < a.shape[1])]
        v = a[r[m], c[m]].astype(float)
        out[m] = np.where(np.isfinite(v) & (v >= 0), np.rint(v * float(spec.get("scale", 1000))), np.nan)
    if lost:
        print(f"WARNING: no state raster for {lost}/{len(js)} scenes")
    return out


def uid_indicator(tab, spec):
    """1 where the uid's row in ``uid_csv`` has ``column`` in ``values``; NaN (warned) for uids not in the file."""
    if not os.path.exists(spec["uid_csv"]):
        print(f"WARNING: {spec['uid_csv']} missing; context left empty")
        return np.full(len(tab), np.nan)
    m = pd.read_csv(spec["uid_csv"], dtype=str, keep_default_na=False).drop_duplicates("uid").set_index("uid")
    v = tab["uid"].astype(str).map(m[spec["column"]])
    out = v.isin([str(x) for x in spec["values"]]).astype(float).where(v.notna() & (v != ""))
    if out.isna().any():
        print(f"WARNING: {tab.loc[out.isna(), 'uid'].nunique()} uids have no {spec['column']} in {spec['uid_csv']}")
    return out.to_numpy()


def encounter_indicator(tab, spec):
    """1 when the stratum's animal had an observed close approach (overlap encounters CSV) within ``window_h``
    hours before the step start; constant within a stratum. spec: {encounters_csv, side: a|b, max_km, window_h}."""
    import numpy as np
    out = np.zeros(len(tab))
    if not os.path.exists(spec["encounters_csv"]):
        print(f"WARNING: {spec['encounters_csv']} missing; encounter context set to 0")
        return out
    e = pd.read_csv(spec["encounters_csv"])
    side = spec.get("side", "b")
    e = e[e["dist_km"] <= float(spec.get("max_km", 1e9))]
    e_t = pd.to_datetime(e[f"time_{side}"], utc=True)
    t = pd.to_datetime(tab["time"], utc=True).dt.tz_convert(None).to_numpy("datetime64[ns]")
    e_t = e_t.dt.tz_convert(None).to_numpy("datetime64[ns]")
    e_u = e[f"uid_{side}"].astype(str).to_numpy()
    w = np.timedelta64(int(pd.Timedelta(hours=float(spec.get("window_h", 24))).value), "ns")
    uids = tab["uid"].astype(str).to_numpy()
    for uid in np.unique(uids):
        et = np.sort(e_t[e_u == uid])
        if not len(et):
            continue
        pos = np.flatnonzero(uids == uid)
        j = np.searchsorted(et, t[pos], side="right") - 1
        ok = j >= 0
        out[pos[ok]] = ((t[pos][ok] - et[j[ok]]) <= w).astype(float)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        run(yaml.safe_load(f), force=a.force)


if __name__ == "__main__":
    main()
