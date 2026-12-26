"""
Space-time sample of the scenes and their SIT-FUSE states: fixed cells followed through time (parquet, one row per
cell and scene). Input of ``state_diagnostics`` and ``models.ssf.cluster_levels``.

    python -m naturenet.environment.state_cube -y naturenet-terrestrial-studies/config/diagnostics/state_cube.yaml

Config::

    scene_index_csv: ...            # complete scenes only
    env_meta_json: ...
    states: {template: ".../canada_wolf_caribou_t{t}.zarr.no_heir.clust.data_*clusters.no_geo.tif", scale: 1000}
    tables: [.../canada_wolves_issf_choices.parquet]     # chosen end points (columns row, col) -> group "used"
    n_random: 2000                  # cells drawn from all land cells -> group "random"
    n_used: 2000                    # cells drawn from the end points animals chose, spread evenly over the tables
    every: 2                        # keep every 2nd scene
    seed: 0
    workers: 8
    out: .../cube.parquet

Columns: t, date, year, month, cell, group, row, col, all channels, state (-1 = no state).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml


def read_state(spec, t):
    """2-D integer state map of scene ``t`` (-1 = none), or None without a raster."""
    import rasterio
    hits = glob.glob(spec["template"].replace("{t}", str(int(t))))
    if not hits:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(max(hits, key=os.path.getmtime)) as src:
            a = src.read(1).astype(np.float64)
    return np.where(np.isfinite(a) & (a >= 0), np.rint(a * float(spec.get("scale", 1000))), -1).astype(np.int32)


def _scene(path, fill):
    import zarr
    a = np.asarray(zarr.open_array(path, mode="r")[...], dtype=np.float32)
    if fill is not None:
        a[a == fill] = np.nan
    return a


def pick_cells(valid, tables, n_random, n_used, seed):
    rng = np.random.default_rng(seed)
    r, c = np.nonzero(valid)
    s = rng.choice(len(r), min(n_random, len(r)), replace=False)
    parts = [pd.DataFrame(dict(row=r[s], col=c[s], group="random"))]
    have = [p for p in tables or [] if os.path.exists(p)]
    for p in sorted(set(tables or []) - set(have)):
        print(f"WARNING: choice table not found, skipping: {p}")
    for p in have:
        d = pd.read_parquet(p, columns=["row", "col", "chosen"])
        d = d[(d["chosen"] == 1) & (d["row"] >= 0)][["row", "col"]]
        d = d[valid[d["row"], d["col"]]].drop_duplicates()
        parts.append(d.sample(min(len(d), n_used // len(have)), random_state=seed).assign(group="used"))
    return pd.concat(parts, ignore_index=True).drop_duplicates(["row", "col"], keep="last").reset_index(drop=True)


def run(cfg, force=False):
    out = cfg["out"]
    if os.path.exists(out) and not force:
        print(f"exists: {out}")
        return out
    for k in ("scene_index_csv", "env_meta_json"):
        if not os.path.exists(cfg[k]):
            print(f"WARNING: {cfg[k]} not found; nothing written")
            return None
    with open(cfg["env_meta_json"]) as f:
        meta = json.load(f)
    idx = pd.read_csv(cfg["scene_index_csv"], parse_dates=["date"])
    if "complete" in idx:
        idx = idx[idx["complete"].astype(bool)]
    idx = idx.sort_values("date").iloc[::int(cfg.get("every", 2))].reset_index(drop=True)
    if idx.empty:
        print("WARNING: no complete scene; nothing written")
        return None
    fill, ch = meta.get("fill_value"), list(meta["channels"])
    valid = np.isfinite(_scene(idx["path"].iat[len(idx) // 2], fill)).all(0)
    cells = pick_cells(valid, cfg.get("tables"), int(cfg.get("n_random", 2000)), int(cfg.get("n_used", 2000)),
                       int(cfg.get("seed", 0)))
    r, c = cells["row"].to_numpy(), cells["col"].to_numpy()
    print(f"{len(idx)} scenes x {len(cells)} cells ({cells['group'].value_counts().to_dict()})")

    def one(i):
        a = _scene(idx["path"].iat[i], fill)[:, r, c]
        d = pd.DataFrame(a.T, columns=ch)
        s = read_state(cfg["states"], idx["t"].iat[i])
        st = np.full(len(r), -1, np.int32)
        if s is not None:
            m = (r < s.shape[0]) & (c < s.shape[1])
            st[m] = s[r[m], c[m]]
        t = idx["date"].iat[i]
        head = pd.DataFrame(dict(t=np.int32(idx["t"].iat[i]), date=t, year=t.year, month=t.month,
                                 cell=np.arange(len(r)), group=cells["group"], row=r, col=c))
        return pd.concat([head, d.assign(state=st)], axis=1), s is None

    with ThreadPoolExecutor(int(cfg.get("workers", 8))) as ex:
        res = list(ex.map(one, range(len(idx))))
    lost = sum(x[1] for x in res)
    if lost:
        print(f"WARNING: no state raster for {lost}/{len(idx)} scenes")
    cube = pd.concat([x[0] for x in res], ignore_index=True)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    cube.to_parquet(out + ".tmp", index=False, compression="zstd")
    os.replace(out + ".tmp", out)
    print(f"{len(cube)} rows, {np.mean(cube['state'] >= 0):.1%} with a state -> {out}")
    return out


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
