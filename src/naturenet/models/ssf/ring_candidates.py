"""
Choice table over map cells: stay, or move to one of 8 compass sectors at one of several distances.

    python -m naturenet.models.ssf.ring_candidates -y naturenet-terrestrial-studies/config/choice/canada_ring_candidates.yaml

Every step becomes a choice between bins: bin 0 = stay in the same grid cell, then distance ring x compass sector (N, NE,
.. NW), measured in true km between cell centres. In each bin up to ``n_per_bin`` cells are drawn evenly and without looking
at the cell the animal used, so they describe what the bin offers. All points are cell centres. Same columns as ``build_issf``
(so ``choice_features`` and ``sit_fuse.inference.export_point_features`` work unchanged), plus

    role                 0 = used cell, 1 = the current cell (stay), 2 = drawn cell
    bin, slot, cell      bin number (0 = stay), place within the bin, grid cell (row * nx + col)
    seq_id               uninterrupted run of steps (a new one after every gap)
    prev_km, prev_bearing, prev_stay     the step before (known when the choice is made)

A small subset of animals is used: ``n_animals`` drawn from those with at least ``min_steps`` usable steps, and from each
``n_blocks`` runs of ``block_steps`` spread evenly over its record. Steps longer than the last ring are dropped and counted.

Config::

    manifest: ..., movement_csv: ..., max_dt_h: 2.42, seed: 0
    ring_edges_km: [0, 0.5, 1, 2, 4, 8, 12]
    n_per_bin: 4
    subset: {n_animals: 24, min_steps: 200, n_blocks: 4, block_steps: 100}
    environment: {scene_index_csv: ..., env_meta_json: ..., mode: past_only, max_age_days: 32, states: {template: ..., scale: 1000}}
    exclude_animals_of: [<manifest>]      # optional: leave out every animal used in these choice tables
    out_dir: ...
"""
from __future__ import annotations

import argparse
import functools
import json
import os

import numpy as np
import pandas as pd
import yaml

from naturenet.telemetry.provenance import code_versions, now_utc
from naturenet.telemetry.schema import read_manifest, read_manifest_or_warn, require, write_manifest

from .candidates import bearings_and_steps

KM_PER_DEG = 111.195
N_SECTORS = 8


class RingGeometry:
    """Bins of the cells around a cell. ``grid`` has res, lat_max, lon_min, ny, nx (a SceneStack or any object)."""

    def __init__(self, grid, edges_km):
        self.g, self.edges = grid, np.asarray(edges_km, float)
        self.n_rings = len(self.edges) - 1
        self.n_bins = 1 + self.n_rings * N_SECTORS
        self._table = functools.lru_cache(maxsize=None)(self._build)

    def _build(self, k):                                                  # k = latitude in steps of 0.1 degree
        dy = self.g.res * KM_PER_DEG
        dx = dy * np.cos(np.deg2rad(k / 10))
        hr, hc = int(self.edges[-1] / dy) + 1, int(self.edges[-1] / dx) + 1
        r, c = np.mgrid[-hr:hr + 1, -hc:hc + 1]
        d = np.hypot(r * dy, c * dx)
        ring = np.searchsorted(self.edges, d, side="right") - 1           # edge values belong to the outer ring
        sector = np.floor(((np.rad2deg(np.arctan2(c * dx, -r * dy)) + 180 / N_SECTORS) % 360) / (360 / N_SECTORS)).astype(int)
        b = np.where(ring < self.n_rings, 1 + ring * N_SECTORS + sector, -1)
        b[(r == 0) & (c == 0)] = 0
        cells = [np.c_[r[b == i], c[b == i]] for i in range(self.n_bins)]
        return b, hr, hc, cells

    def table(self, lat):
        return self._table(int(round(float(lat) * 10)))

    def bin_of(self, lat, dr, dc):
        b, hr, hc, _ = self.table(lat)
        return int(b[dr + hr, dc + hc]) if abs(dr) <= hr and abs(dc) <= hc else -1

    def draw(self, lat, row, col, m, rng):
        """(bin, slot, row, col) of up to m different cells per bin; cells outside the grid are left out."""
        out = []
        for i, o in enumerate(self.table(lat)[3]):
            n = len(o)
            if n == 0:
                continue
            j = np.arange(n) if n <= m else rng.choice(n, m, replace=False) if n < 64 else np.unique(rng.integers(0, n, m))
            out.append(np.c_[np.full(len(j), i), np.arange(len(j)), o[j] + (row, col)])
        x = np.concatenate(out)
        return x[(x[:, 2] >= 0) & (x[:, 2] < self.g.ny) & (x[:, 3] >= 0) & (x[:, 3] < self.g.nx)]

    def centre(self, row, col):
        return self.g.lat_max - (np.asarray(row) + 0.5) * self.g.res, self.g.lon_min + (np.asarray(col) + 0.5) * self.g.res


def usable_steps(tr, max_dt_h):
    """One row per step with a step before it, both within ``max_dt_h``: uid, k and times, places, previous step."""
    rows = []
    for uid, g in tr.sort_values("timestamp").groupby("uid", sort=True):
        if len(g) < 3:
            continue
        lat, lon, t = g["latitude"].to_numpy(), g["longitude"].to_numpy(), g["timestamp"].to_numpy()
        d, b = bearings_and_steps(lat, lon)
        dt = np.diff(t).astype("timedelta64[s]").astype(float) / 3600
        k = np.arange(1, len(d))
        k = k[(dt[k] <= max_dt_h) & (dt[k - 1] <= max_dt_h)]
        rows.append(pd.DataFrame(dict(uid=uid, group_id=g["group_id"].iloc[0] if "group_id" in g else None, k=k,
                                      time_start=t[k], time=t[k + 1], lat0=lat[k], lon0=lon[k], lat1=lat[k + 1], lon1=lon[k + 1],
                                      lat_p=lat[k - 1], lon_p=lon[k - 1], prev_km=d[k - 1], prev_bearing=b[k - 1])))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def pick_subset(st, sub, rng):
    """Random animals, and evenly spread runs of consecutive usable steps within each."""
    n = st.groupby("uid").size()
    ok = n.index[n >= int(sub.get("min_steps", 200))].to_numpy()
    if len(ok) == 0:
        return st.iloc[:0]
    uids = sorted(rng.permutation(ok)[:int(sub.get("n_animals", 24))])
    nb, bs = int(sub.get("n_blocks", 4)), int(sub.get("block_steps", 100))
    keep = []
    for u in uids:
        i = np.flatnonzero((st["uid"] == u).to_numpy())
        if len(i) <= nb * bs:
            keep.append(i)
            continue
        part = np.array_split(i, nb)
        keep += [p[s:s + bs] for p in part for s in [int(rng.integers(0, len(p) - bs + 1))]]
    return st.iloc[np.concatenate(keep)]


def build(tr, grid, edges_km, max_dt_h, n_per_bin=4, subset=None, seed=0):
    """(choice table, info dict)."""
    rng = np.random.default_rng(seed)
    st = usable_steps(tr, max_dt_h)
    info = dict(n_usable=len(st), ring_edges_km=[float(e) for e in edges_km], n_per_bin=int(n_per_bin))
    if len(st) and subset:
        st = pick_subset(st, subset, rng)
    if st.empty:
        return st, info
    geo = RingGeometry(grid, edges_km)
    rc = lambda la, lo: (np.floor((grid.lat_max - st[la].to_numpy()) / grid.res).astype(int),
                         np.floor((st[lo].to_numpy() - grid.lon_min) / grid.res).astype(int))
    (r0, c0), (r1, c1), (rp, cp) = rc("lat0", "lon0"), rc("lat1", "lon1"), rc("lat_p", "lon_p")
    inside = (r0 >= 0) & (r0 < grid.ny) & (c0 >= 0) & (c0 < grid.nx) & (r1 >= 0) & (r1 < grid.ny) & (c1 >= 0) & (c1 < grid.nx)
    lat_c = geo.centre(r0, c0)[0]
    ub = np.array([geo.bin_of(a, b, c) for a, b, c in zip(lat_c, r1 - r0, c1 - c0)])
    ok = inside & (ub >= 0)
    info.update(n_selected=len(st), outside_grid=int((~inside).sum()), beyond_last_ring=int((inside & (ub < 0)).sum()))
    uid, k = st["uid"].to_numpy(), st["k"].to_numpy()
    parts, seq, last = [], -1, (None, None)
    for i in np.flatnonzero(ok):
        seq += (uid[i], k[i] - 1) != last
        last = (uid[i], k[i])
        x = geo.draw(lat_c[i], r0[i], c0[i], n_per_bin, rng)
        role = np.where(x[:, 0] == 0, 1, 2)
        x = np.r_[[[ub[i], -1, r1[i], c1[i]]], x]
        parts.append(np.c_[np.full(len(x), i), np.arange(len(x)), x, np.r_[0, role], np.full(len(x), seq)])
    a = np.concatenate(parts).astype(np.int64)
    i = a[:, 0]
    lat, lon = geo.centre(a[:, 4], a[:, 5])
    la0, lo0 = geo.centre(r0[i], c0[i])
    s = st.iloc[i]
    tab = pd.DataFrame(dict(
        stratum_id=np.searchsorted(np.flatnonzero(ok), i), alt_id=a[:, 1], chosen=(a[:, 1] == 0).astype(int), uid=s["uid"].to_numpy(),
        group_id=s["group_id"].to_numpy(), time=s["time"].to_numpy(), time_start=s["time_start"].to_numpy(),
        lat_start=la0.round(6), lon_start=lo0.round(6), latitude=lat.round(6), longitude=lon.round(6), role=a[:, 6], bin=a[:, 2],
        slot=a[:, 3], cell=a[:, 4] * grid.nx + a[:, 5], seq_id=a[:, 7], prev_km=s["prev_km"].to_numpy().round(4),
        prev_bearing=s["prev_bearing"].to_numpy().round(4), prev_stay=((rp == r0) & (cp == c0)).astype(int)[i]))
    info.update(n_strata=int(ok.sum()), n_animals=int(pd.unique(uid[ok]).size), n_sequences=int(seq + 1), n_bins=geo.n_bins,
                stay_share=float((ub[ok] == 0).mean()))
    return tab, info


def animals_in(manifests):
    """Names of the animals in these choice tables. A missing table is an error: its animals would come back in unnoticed."""
    out = set()
    for p in manifests or []:
        c = read_manifest(p)["choices"]
        t = pd.read_parquet(c, columns=["uid"]) if str(c).endswith(".parquet") else pd.read_csv(c, usecols=["uid"], dtype=str)
        out |= set(t["uid"].astype(str))
    return out


def run(cfg, force=False):
    tm = read_manifest_or_warn(cfg.get("manifest"), "ring candidates")
    if tm is None:
        return None
    require(tm, "build_candidate_steps")
    did, od = tm["dataset_id"], cfg["out_dir"]
    out, mp = os.path.join(od, f"{did}_issf_choices.csv.gz"), os.path.join(od, f"{did}_issf_manifest.json")
    if os.path.exists(out) and os.path.exists(mp) and not force:
        print(f"exists: {out}")
        return read_manifest(mp)
    env = cfg["environment"]
    for p in (cfg["movement_csv"], env["scene_index_csv"], env["env_meta_json"]):
        if not os.path.exists(p):
            print(f"WARNING: ring candidates: not found, skipping: {p}")
            return None
    from naturenet.environment.scene_stack import SceneStack

    from .build_issf import sample_states
    grid = SceneStack(env["scene_index_csv"], env["env_meta_json"], mode=env.get("mode", "past_only"),
                      max_age_days=env.get("max_age_days"), cache_size=2)
    tr = pd.read_csv(cfg["movement_csv"], parse_dates=["timestamp"], dtype={"uid": str, "group_id": str})
    if cfg.get("uids"):
        tr = tr[tr["uid"].isin([str(u) for u in cfg["uids"]])]
    used = animals_in(cfg.get("exclude_animals_of"))
    tr = tr[~tr["uid"].isin(used)]
    tab, info = build(tr, grid, cfg["ring_edges_km"], float(cfg["max_dt_h"]), int(cfg.get("n_per_bin", 4)), cfg.get("subset"),
                      int(cfg.get("seed", 0)))
    if tab.empty or "stratum_id" not in tab:
        print("WARNING: no usable steps; nothing written")
        return None
    if used:
        info["n_animals_excluded"] = len(used)
    if env.get("states"):
        tab["state"] = sample_states(tab, grid, tab["time"], env["states"])
        info["share_with_state"] = float(tab["state"].notna().mean())
    os.makedirs(od, exist_ok=True)
    tab.to_csv(out + ".tmp", index=False, compression={"method": "gzip", "compresslevel": 3})
    os.replace(out + ".tmp", out)
    print(f"{did}: {json.dumps(info)}")
    write_manifest(mp, dict(dataset_id=f"{did}_issf", choices=out, source_manifest=cfg["manifest"], features=["state"], context=[],
                            ring_candidates=info, n_strata=info["n_strata"], env_mode=env.get("mode"),
                            capabilities=dict(tm["capabilities"], choice_sets=True), created=now_utc(), code_versions=code_versions()))
    return read_manifest(mp)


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
