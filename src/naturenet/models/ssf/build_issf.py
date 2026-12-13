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
      channels: [ndvi, snow, elevation, slope, ruggedness, lc_forest]
    context:                        # stratum-level indicator columns
      winter: {months: [11, 12, 1, 2, 3, 4]}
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

from .candidates import annotate, build_candidates, fit_tentative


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
    tent = fit_tentative(tr)
    with open(os.path.join(od, "tentative.json"), "w") as f:
        json.dump(tent, f, indent=1)
    tab = build_candidates(tr, tent, int(cfg.get("n_alt", 10)), int(cfg.get("seed", 0)),
                           max_dt_h=cfg.get("max_dt_h"))
    env = cfg.get("environment")
    feats = ["sl", "log_sl", "cos_ta"]
    future_frac = None
    if env:
        from naturenet.environment.scene_stack import SceneStack
        if os.path.exists(env["scene_index_csv"]) and os.path.exists(env["env_meta_json"]):
            st = SceneStack(env["scene_index_csv"], env["env_meta_json"], mode=env.get("mode", "past_only"),
                            max_age_days=env.get("max_age_days"),
                            composite_window_days=env.get("composite_window_days"))
            tab = annotate(tab, st, env.get("channels"))
            future_frac = float(tab["_future_info"].mean())
            feats += list(env.get("channels") or st.channels)
        else:
            print("WARNING: environment scenes missing; writing movement-only choice table")
    enc_ctx = False
    for name, spec in (cfg.get("context") or {}).items():
        if "encounters_csv" in spec:
            tab[name] = encounter_indicator(tab, spec)
            enc_ctx = True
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
                                   capabilities=caps, created=now_utc(), code_versions=code_versions())) and \
        read_manifest(mp)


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
