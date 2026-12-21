"""
Grouped (pack / herd aware) and temporal split manifests.

    python -m naturenet.telemetry.splits -y naturenet-terrestrial-studies/config/telemetry/splits_canada_wolves.yaml

Config::

    movement_csv: /data/.../canada_wolves_movement_2h.csv      # audit export (uid, timestamp, ..., group_id)
    df_run_uid: wolves_2h                                       # NatureNet preprocessing df_run_uid
    n_folds: 5
    fold_seeds: [0, 1, 2]
    group_by: group_id               # group_id (pack / herd) | uid (individual)
    actions_glob: /data/.../wolves_2h_*_actions.pkl   # optional: only animals NatureNet segmented
    folds_dir: /data/.../folds/wolves_2h
    temporal: {n_blocks: 4}          # contiguous time blocks for forward-simulation evaluation (optional)

Writes ``folds_<n>_seed<s>.json`` in exactly the format ``naturenet.models.irl.swirl_data.get_folds`` reads: a list
of folds, each a list of animal group ids ``"<df_run_uid>_<uid>"``. Every animal of one pack / herd lands in the
same fold, and folds are balanced by fix count (greedy largest-first), so SWIRL / ARHMM / choice-model CV never trains
on a packmate of a test animal. ``get_folds`` reuses the file as long as the animal set matches. Also writes
``split_manifest.json`` (group -> fold, sizes) and, with ``temporal``, ``temporal_blocks.csv`` (block, start, end).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from .provenance import code_versions, now_utc


def animal_group_id(df_run_uid, uid):
    """Group id used by swirl_data.group_from_filename for '<df_run_uid>_<uid>_actions.pkl'."""
    return f"{df_run_uid}_{str(uid).strip()}"


def grouped_folds(sizes_by_unit, members_by_unit, n_folds, seed):
    """Greedy balanced assignment of units (packs) to folds; returns list of member lists."""
    rng = np.random.default_rng(seed)
    units = list(sizes_by_unit)
    rng.shuffle(units)                                   # random tie-breaking across seeds
    units.sort(key=lambda u: -sizes_by_unit[u])
    load = np.zeros(n_folds)
    folds = [[] for _ in range(n_folds)]
    for u in units:
        k = int(np.flatnonzero(load == load.min())[rng.integers((load == load.min()).sum())])
        folds[k].extend(members_by_unit[u])
        load[k] += sizes_by_unit[u]
    return [sorted(f) for f in folds]


def temporal_blocks(times, n_blocks):
    q = np.quantile(times.astype("int64"), np.linspace(0, 1, n_blocks + 1))
    edges = pd.to_datetime(q)
    return pd.DataFrame(dict(block=np.arange(n_blocks), start=edges[:-1], end=edges[1:]))


def run(cfg, force=False):
    fd = cfg["folds_dir"]
    os.makedirs(fd, exist_ok=True)
    df = pd.read_csv(cfg["movement_csv"], parse_dates=["timestamp"])
    df["uid"] = df["uid"].astype(str).str.strip()
    by = cfg.get("group_by", "group_id")
    if by not in df.columns or df[by].isna().all():
        print(f"WARNING: {by} not available; falling back to per-individual folds")
        by = "uid"
    unit = df[by].astype(str).where(df[by].notna(), df["uid"]) if by != "uid" else df["uid"]
    df = df.assign(_unit=unit)
    sizes = df.groupby("_unit").size().to_dict()
    members = {u: sorted({animal_group_id(cfg["df_run_uid"], x) for x in g["uid"]})
               for u, g in df.groupby("_unit")}
    if cfg.get("actions_glob"):
        # keep only animals NatureNet actually segmented (get_folds rebuilds when the animal sets differ)
        import glob
        sfx = "_actions.pkl"
        have = {os.path.basename(p)[:-len(sfx)] for p in glob.glob(cfg["actions_glob"])}
        if not have:
            print(f"WARNING: no NatureNet action files match {cfg['actions_glob']}: preprocessing has not finished "
                  "(or wrote elsewhere). No folds written; rerun after movement_preprocess completes.")
            return None
        members = {u: [m for m in ms if m in have] for u, ms in members.items()}
        dropped = [u for u, ms in members.items() if not ms]
        if dropped:
            print(f"WARNING: {len(dropped)} {by} units have no segmented animals; left out of the folds")
        members = {u: ms for u, ms in members.items() if ms}
        sizes = {u: sizes[u] for u in members}
    n = int(cfg.get("n_folds", 5))
    if len(sizes) < 2:
        print(f"WARNING: only {len(sizes)} {by} units; at least 2 are needed for folds. No folds written.")
        return None
    if len(sizes) < n:
        print(f"WARNING: only {len(sizes)} {by} units for {n} folds; using {len(sizes)} folds")
        n = len(sizes)
    man = dict(df_run_uid=cfg["df_run_uid"], group_by=by, n_folds=n, units={u: members[u] for u in members},
               folds={}, created=now_utc(), code_versions=code_versions())
    for s in cfg.get("fold_seeds", [0]):
        path = os.path.join(fd, f"folds_{n}_seed{int(s)}.json")
        if os.path.exists(path) and not force:
            folds = json.load(open(path))
            print(f"exists: {path}")
        else:
            folds = grouped_folds(sizes, members, n, int(s))
            with open(path, "w") as f:
                json.dump(folds, f, indent=1)
        man["folds"][str(s)] = dict(path=path, n_animals=[len(f) for f in folds])
    if cfg.get("temporal"):
        tb = temporal_blocks(df["timestamp"], int(cfg["temporal"].get("n_blocks", 4)))
        tb.to_csv(os.path.join(fd, "temporal_blocks.csv"), index=False)
        man["temporal_blocks"] = os.path.join(fd, "temporal_blocks.csv")
    with open(os.path.join(fd, "split_manifest.json"), "w") as f:
        json.dump(man, f, indent=1, default=str)
    return man


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        run(yaml.safe_load(f), force=a.force)


if __name__ == "__main__":
    main()
