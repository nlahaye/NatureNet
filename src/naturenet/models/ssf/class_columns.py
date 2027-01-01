"""
Classes of the environment beside ring choice tables on map cells, so that classed views can be read next to the measured variables:
SIT-FUSE classes where their rasters exist, k-means classes of the measured variables, and shuffled classes as a placebo.

    python -m naturenet.models.ssf.class_columns -y <config> [--only wa_coyotes] [--force]

Writes ``layers_classes.parquet`` (keys stratum_id, alt_id) and ``.json`` beside each table; map_swirl reads it with ``own_join``::

    state      SIT-FUSE class of the cell at the time of the step (left out with a warning when there are no rasters)
    km         k-means class of ``kmeans.columns``, fitted on cells drawn as alternatives, never on which one was used
    km_wrong   km handed to other cells of the table (placebo)

Config::

    manifests: [...]
    environment: {scene_index_csv: ..., env_meta_json: ..., max_age_days: 32}
    classes:
      states: {template: ".../washington_ppp_t{t}.zarr.no_heir.clust.data_*clusters.no_geo.tif", scale: 1000}
      kmeans: {columns: [ndvi, snow, ...], k: 100, max_rows: 200000, seed: 0}
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
import yaml

from naturenet.models.ssf.layer_features import store


def kmeans(t, o):
    """(classes, shuffled classes, columns used)."""
    from sklearn.cluster import MiniBatchKMeans
    cols = [c for c in o["columns"] if c in t and t[c].notna().any()]
    if len(cols) < len(o["columns"]):
        print(f"WARNING: k-means without {sorted(set(o['columns']) - set(cols))}: not in the table")
    if not cols:
        return None, None, cols
    x = t[cols].to_numpy(np.float32)
    mu, sd = np.nanmean(x, 0), np.nanstd(x, 0)
    x = np.nan_to_num((x - mu) / np.where(sd > 1e-6, sd, 1))
    rng = np.random.default_rng(int(o.get("seed", 0)))
    drawn = np.flatnonzero(t["alt_id"].to_numpy() > 0)
    drawn = rng.permutation(drawn)[:int(o.get("max_rows", 200000))]
    m = MiniBatchKMeans(int(o.get("k", 100)), random_state=int(o.get("seed", 0)), n_init=3, batch_size=4096).fit(x[drawn])
    c = m.predict(x)
    cell, inv = np.unique(t[["row", "col"]].to_numpy(), axis=0, return_inverse=True)      # one wrong class per cell, whatever the date
    inv = inv.ravel()
    last = np.zeros(len(cell), int)
    last[inv] = c
    return c, rng.permutation(last)[inv], cols


def run(cfg, only=(), force=False):
    env, o, n = cfg["environment"], cfg["classes"], 0
    for mp in cfg["manifests"]:
        if only and not any(x in mp for x in only):
            continue
        out = os.path.join(os.path.dirname(mp), "layers_classes.parquet")
        if not os.path.exists(mp):
            print(f"WARNING: no choice table {mp}; skipped")
            continue
        if os.path.exists(out) and not force:
            print(f"{out}: done; kept")
            n += 1
            continue
        with open(mp) as f:
            t = pd.read_parquet(json.load(f)["choices"]).reset_index(drop=True)
        new, info = {}, {}
        s = o.get("states")
        if s and glob.glob(re.sub(r"\{[^}]*\}", "*", s["template"])):
            from naturenet.environment.scene_stack import SceneStack
            from naturenet.models.ssf.build_issf import sample_states
            st = SceneStack(env["scene_index_csv"], env["env_meta_json"], mode="past_only", max_age_days=env.get("max_age_days", 32), cache_size=2)
            new["state"] = sample_states(t, st, t["time"], s)
        else:
            print("WARNING: no SIT-FUSE class rasters; the class view is left out, k-means classes stay")
        km, wrong, info["kmeans_columns"] = kmeans(t, o["kmeans"])
        if km is not None:
            new.update(km=km, km_wrong=wrong)
        if not new:
            print(f"WARNING: {mp}: no classes at all")
            continue
        d = pd.concat([t[["stratum_id", "alt_id"]], pd.DataFrame(new).astype(np.float32)], axis=1)
        store(d, out, dict(info, missing_share={c: float(d[c].isna().mean()) for c in new}, classes_in_use={c: int(d[c].nunique()) for c in new}, config=o))
        print(f"{os.path.basename(os.path.dirname(mp))}: classes {list(new)}")
        n += 1
    if not n:
        raise SystemExit("STOP: no choice table found")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        run(yaml.safe_load(f), a.only, a.force)


if __name__ == "__main__":
    main()
