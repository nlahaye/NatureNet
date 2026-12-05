"""
Mask movement fixes as invalid (-1) environment states for a filtered refit (sensitivity analyses, any use case).

Reads a run YAML (actions glob, positions: auto, df_dir, df_run_uid), marks every fix matching a step_filter
(naturenet.drivers.step_filter) as INVALID_STATE in copies of the <...>_states_abstract_env.pkl files and links the
matching <...>_actions.pkl files next to them. Point a derived run YAML at the new directory (actions: <out_dir>/<same
glob basename>) and refit as usual.

Why masking instead of re-splitting: with segment_policy chunk / variable, build_dataset already splits each segment
at -1 states and (variable) drops runs shorter than min_seq_len; trans_prob_from_segments skips transitions that
touch a -1 state. Segment indices stay aligned with <df_run_uid>_dfs.pkl, the _states_input.pkl and the
availability files, so build_track_series, plot_hiavi / plot_swirl_new, reward_env_projection and habitat_tests all
work unchanged with the original df_dir / df_run_uid. segment_policy exact would drop every masked segment whole.

Augmented copies (__augN) are masked from their own movement DataFrame when present, else from the source
animal's (same fixes, same timestamps). Files whose segments do not match the DataFrames are warned about and
skipped (not copied), as are missing DataFrames.

    python -m naturenet.environment.mask_segments -y run.yaml -f filter.yaml -o /data/.../masked/ [--key step_filter] \
        [--folds_in <folds_dir>/folds_5_seed0.json --folds_out <new folds_dir>/folds_5_seed0.json]
      filter.yaml holds the filter block (top level, or under --key)
      --folds_*: copy the CV fold file without the animals left with no sequence (>= min_seq_len valid states), so a
      K-fold rerun keeps the original fold assignment (get_folds rebuilds folds when the animal set differs)
Outputs in out_dir: masked _states_abstract_env.pkl + linked _actions.pkl per input file, mask_report.csv (per
animal: fixes, masked fixes, segments, sequences with >= min_seq_len valid states before / after), mask_done.json.
"""
import argparse
import json
import os
import pickle
import re
import shutil

import numpy as np
import pandas as pd
import yaml

from naturenet.drivers.step_filter import fix_mask
from naturenet.environment.pipeline_checks import INVALID_STATE
from naturenet.models.irl.swirl_data import _key_from_filename, group_from_filename, _load_pickle, _valid_runs, input_files


def _n_runs(states, actions, min_len):
    return sum(len(s) >= min_len for s, _, _ in _valid_runs(states, actions))


def _link(src, dst, copy=False):
    if os.path.lexists(dst):
        os.remove(dst)
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(os.path.abspath(src), dst)


def mask_run(yml, spec, out_dir, copy_actions=False, overwrite=False):
    os.makedirs(out_dir, exist_ok=True)
    act_files, pos_files = input_files(yml)
    df_uid = str(yml["df_run_uid"])
    with open(os.path.join(yml["df_dir"], df_uid + "_dfs.pkl"), "rb") as f:
        movement_dfs = pd.read_pickle(f)
    min_len = int(yml.get("min_seq_len", 3))
    pre = df_uid + "_"
    rows, n_written, n_skipped = [], 0, 0
    for af, pf in zip(act_files, pos_files):
        out_pf = os.path.join(out_dir, os.path.basename(pf))
        out_af = os.path.join(out_dir, os.path.basename(af))
        key = _key_from_filename(af)
        dkey = key[len(pre):] if key.startswith(pre) else key
        base = re.sub(r"__aug\d+", "", dkey)
        src = dkey if dkey in movement_dfs else base
        if src not in movement_dfs:
            print(f"WARNING: no movement DataFrame for {dkey} ({os.path.basename(af)}) - skipped")
            n_skipped += 1
            continue
        if not os.path.exists(pf):
            print(f"WARNING: missing positions file {pf} - skipped")
            n_skipped += 1
            continue
        acts, poss = _load_pickle(af), _load_pickle(pf)
        dfs = movement_dfs[src]
        if len(poss) != len(dfs) or len(acts) != len(poss):
            print(f"WARNING: {os.path.basename(pf)}: {len(poss)} state / {len(acts)} action segments vs {len(dfs)} "
                  f"movement segments for {src} - skipped")
            n_skipped += 1
            continue
        new, bad = [], False
        fixes = masked = runs_b = runs_a = 0
        for j, (a, s) in enumerate(zip(acts, poss)):
            s = np.asarray(s).astype(np.int64).ravel()
            a = np.asarray(a).astype(np.int64).ravel()
            df = dfs[j]
            if len(df) != len(s):
                print(f"WARNING: {os.path.basename(pf)} segment {j}: {len(s)} states vs {len(df)} fixes - file skipped")
                bad = True
                break
            sub = pd.DataFrame({"latitude": np.asarray(df["latitude"], float),
                                "longitude": np.asarray(df["longitude"], float),
                                "timestamp": pd.to_datetime(df["timestamp"], utc=True).dt.tz_localize(None),
                                "uid": base})
            drop = ~fix_mask(sub, spec)
            s2 = s.copy()
            s2[drop] = INVALID_STATE
            fixes += len(s)
            masked += int((drop & (s != INVALID_STATE)).sum())
            runs_b += _n_runs(s, a, min_len)
            runs_a += _n_runs(s2, a, min_len)
            new.append(s2)
        if bad:
            n_skipped += 1
            continue
        if overwrite or not os.path.exists(out_pf):
            tmp = out_pf + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump(new, f)
            os.replace(tmp, out_pf)
        _link(af, out_af, copy_actions)
        n_written += 1
        rows.append(dict(file=os.path.basename(pf), animal=base, group=group_from_filename(af), augmented=dkey != base, segments=len(new),
                         fixes=fixes, masked=masked, share_masked=masked / fixes if fixes else np.nan,
                         sequences_before=runs_b, sequences_after=runs_a))
    rep = pd.DataFrame(rows)
    rep.to_csv(os.path.join(out_dir, "mask_report.csv"), index=False)
    if not rep.empty:
        orig = rep[~rep["augmented"]]
        print(f"mask_segments {spec.get('name', 'filter')}: {n_written} files written, {n_skipped} skipped; "
              f"original animals: {int(orig['masked'].sum())}/{int(orig['fixes'].sum())} fixes masked, "
              f"sequences (>= {min_len} states) {int(orig['sequences_before'].sum())} -> "
              f"{int(orig['sequences_after'].sum())}; animals with no sequence left: "
              f"{int((orig.groupby('animal')['sequences_after'].sum() == 0).sum())}")
    if n_written == 0:
        raise RuntimeError("mask_segments: no files written (see warnings)")
    with open(os.path.join(out_dir, "mask_done.json"), "w") as f:
        json.dump(dict(filter=spec, written=n_written, skipped=n_skipped), f, indent=1, default=str)
    return rep


def subset_folds(rep, folds_in, folds_out):
    """Original fold groups restricted to animals that keep at least one sequence."""
    with open(folds_in) as f:
        folds = json.load(f)
    alive = set(rep.groupby("group")["sequences_after"].sum().loc[lambda x: x > 0].index.astype(str))
    new = [[g for g in fg if str(g) in alive] for fg in folds]
    lost = sorted({str(g) for fg in folds for g in fg} - alive)
    if any(len(fg) == 0 for fg in new):
        print("WARNING: a CV fold has no animal left")
    os.makedirs(os.path.dirname(os.path.abspath(folds_out)), exist_ok=True)
    with open(folds_out, "w") as f:
        json.dump(new, f, indent=1)
    print(f"folds: {folds_out} ({sum(map(len, new))} animals; removed {lost})")


def load_filter(path, key="step_filter"):
    with open(path) as f:
        d = yaml.safe_load(f)
    return d.get(key, d) if isinstance(d, dict) else d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-y", "--yaml", required=True, help="run YAML (actions, positions, df_dir, df_run_uid)")
    ap.add_argument("-f", "--filter", required=True, help="YAML with the step_filter block")
    ap.add_argument("--key", default="step_filter", help="key of the filter block inside -f (default step_filter)")
    ap.add_argument("-o", "--out_dir", required=True)
    ap.add_argument("--copy_actions", action="store_true", help="copy the actions files instead of symlinking")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--folds_in")
    ap.add_argument("--folds_out")
    a = ap.parse_args()
    with open(a.yaml) as f:
        yml = yaml.safe_load(f)
    rep = mask_run(yml, load_filter(a.filter, a.key), a.out_dir, a.copy_actions, a.overwrite)
    if a.folds_in and a.folds_out:
        if os.path.exists(a.folds_in):
            subset_folds(rep, a.folds_in, a.folds_out)
        else:
            print(f"WARNING: {a.folds_in} not found; the K-fold rerun will build new folds")


if __name__ == "__main__":
    main()
