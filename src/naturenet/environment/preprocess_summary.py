"""
Summary and go / no-go checks of movement preprocessing outputs (read-only), one row per run.

    python -m naturenet.environment.preprocess_summary -y config/results/washington_preprocess_checks.yaml

Config::

    runs:                                   # <dir>/<df_run_uid>_dfs.pkl and <df_run_uid>_<key>_actions.pkl
      - {df_run_uid: wa_coyotes_4h, dir: /data/.../naturenet/wa_coyotes_4h, timestep_h: 4, min_seq_len: 6}
    checks:                                 # optional; [low, high], null = open
      n_animals_usable: [15, null]
      multi_cell_frac: [null, 0.3]
    out_csv: /data/.../results/preprocess_summary.csv

The 9-action lattice keeps only the direction of a move, so ``multi_cell_frac`` (steps longer than one cell) says how
much of the movement a grid throws away; ``on_schedule_frac`` is the share of within-segment intervals within
``tolerance`` (default 0.2) of the timestep. ``*_usable`` counts segments with at least min_seq_len fixes, which is
what SWIRL segment_policy: variable keeps when every fix has a valid state. Runs without outputs are listed as missing.
"""
from __future__ import annotations

import argparse
import os
import pickle

import numpy as np
import pandas as pd
import yaml

from naturenet.environment.grid_utils import df_to_cells


def _load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def summarize_run(run):
    uid, d = run["df_run_uid"], run["dir"]
    row = dict(run=uid)
    need = [os.path.join(d, uid + s) for s in ("_dfs.pkl", "_grid.pkl", "_trans_prob.npz")]
    missing = [p for p in need if not os.path.exists(p)]
    if missing:
        print(f"WARNING: {uid}: preprocessing not finished, missing {[os.path.basename(p) for p in missing]}")
        return dict(row, status="missing")
    dfs, grid = _load(need[0]), _load(need[1])
    h, tol, m = float(run["timestep_h"]), float(run.get("tolerance", 0.2)), int(run.get("min_seq_len", 3))
    dt, cheb, act, lens, keys, no_act = [], [], [], [], [], []
    for key, segs in dfs.items():
        p = os.path.join(d, f"{uid}_{key}_actions.pkl")
        if os.path.exists(p):
            act += [np.asarray(a).ravel() for a in _load(p)]
        else:
            no_act.append(key)
        for sg in segs:
            t = pd.to_datetime(sg["timestamp"], utc=True).dt.tz_localize(None).to_numpy("datetime64[s]")
            r, c = df_to_cells(sg, grid)
            dt.append(np.diff(t).astype(float) / 3600.0)
            cheb.append(np.maximum(np.abs(np.diff(r)), np.abs(np.diff(c))))
            lens.append(len(sg))
            keys.append(key)
    dt, cheb = np.concatenate(dt), np.concatenate(cheb)
    act = np.concatenate(act) if act else np.zeros(0, int)
    lens, keys = np.array(lens), np.array(keys)
    use = lens >= m
    freq = np.bincount(act, minlength=9) / max(len(act), 1)
    row.update(status="ok", grid_res_deg=float(grid.grid_res_lon_deg), n_animals=len(dfs), n_segments=len(lens),
               n_steps=int(len(dt)), median_segment_fixes=float(np.median(lens)), min_seq_len=m,
               n_animals_usable=int(len(set(keys[use]))), n_steps_usable=int((lens[use] - 1).sum()),
               usable_step_frac=float((lens[use] - 1).sum() / len(dt)),
               on_schedule_frac=float(np.mean(np.abs(dt - h) <= tol * h)), max_interval_h=float(dt.max()),
               stay_frac=float(np.mean(cheb == 0)), one_cell_frac=float(np.mean(cheb == 1)),
               multi_cell_frac=float(np.mean(cheb > 1)),
               max_direction_frac=float(freq[1:].max()), n_actions_missing=len(no_act),
               actions_match=bool(len(act) == len(dt)))
    return row


def apply_checks(row, checks):
    if row.get("status") != "ok":
        return dict(row, verdict="missing", failed_checks="")
    bad = []
    for k, (lo, hi) in (checks or {}).items():
        v = row[k]
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            bad.append(f"{k}={v:.3g} not in [{'' if lo is None else lo}, {'' if hi is None else hi}]")
    if not row["actions_match"]:
        bad.append("action files do not match the segments")
    return dict(row, verdict="review" if bad else "ok", failed_checks="; ".join(bad))


def run(cfg):
    df = pd.DataFrame([apply_checks(summarize_run(r), cfg.get("checks")) for r in cfg["runs"]])
    first = ["run", "verdict", "failed_checks"]
    df = df[first + [c for c in df.columns if c not in first]]
    os.makedirs(os.path.dirname(os.path.abspath(cfg["out_csv"])), exist_ok=True)
    df.to_csv(cfg["out_csv"], index=False)
    print(df.T.to_string())
    print("wrote", cfg["out_csv"])
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    with open(ap.parse_args(argv).yaml) as f:
        run(yaml.safe_load(f))


if __name__ == "__main__":
    main()
