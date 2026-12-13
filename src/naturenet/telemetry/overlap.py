"""
Cross-dataset spatiotemporal overlap (e.g. wolves vs caribou): can interaction analyses be supported at all?

    python -m naturenet.telemetry.overlap -y naturenet-terrestrial-studies/config/telemetry/overlap_wolf_caribou.yaml

Config::

    manifests: {wolves: /data/.../canada_wolves_manifest.json, caribou: /data/.../canada_caribou_manifest.json}
    pairs: [[wolves, caribou]]
    grid_res_deg: 0.05            # occupancy grid for spatial overlap
    period: M                     # pandas period for temporal bins (M = month, W = week)
    encounter: {max_km: [1, 5, 10], max_dt_h: 2}
    out_dir: /data/.../audit/overlap

Outputs: ``overlap_<a>_<b>_by_period.csv`` (fixes / individuals / occupied cells / shared cells / Jaccard per
period), ``encounters_<a>_<b>.csv`` (close approaches: uid_a, uid_b, time, distance) and ``overlap_summary.json``.
A pair is reported ``interaction_supported`` only with shared individuals-in-time and close approaches; otherwise
the downstream plan should treat the species as separate single-species studies.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from .ingest import read_tracks
from .provenance import code_versions, now_utc
from .schema import read_manifest

R_EARTH_KM = 6371.0088


def to_xyz(lat, lon):
    la, lo = np.deg2rad(np.asarray(lat, float)), np.deg2rad(np.asarray(lon, float))
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def chord_for_km(km):
    return 2 * np.sin(np.asarray(km, float) / (2 * R_EARTH_KM))


def period_overlap(a, b, res, period):
    rows = []
    for df in (a, b):
        df["_p"] = df["timestamp"].dt.to_period(period).astype(str)
        df["_cell"] = (np.floor((90 - df["latitude"]) / res).astype(np.int64) * 100000 +
                       np.floor((df["longitude"] + 180) / res).astype(np.int64))
    for p in sorted(set(a["_p"]) | set(b["_p"])):
        ga, gb = a[a["_p"] == p], b[b["_p"] == p]
        ca, cb = set(ga["_cell"]), set(gb["_cell"])
        inter, union = len(ca & cb), len(ca | cb)
        rows.append(dict(period=p, fixes_a=len(ga), fixes_b=len(gb), ind_a=ga["uid"].nunique(),
                         ind_b=gb["uid"].nunique(), cells_a=len(ca), cells_b=len(cb), shared_cells=inter,
                         jaccard=inter / union if union else np.nan))
    return pd.DataFrame(rows)


def encounters(a, b, max_km, max_dt_h):
    """Close approaches: for every fix of a, fixes of b within max_km and |dt| <= max_dt_h (KD-tree per bin)."""
    from scipy.spatial import cKDTree
    if not len(a) or not len(b):
        return pd.DataFrame(columns=["uid_a", "uid_b", "time_a", "time_b", "dist_km"])
    bin_h = max(float(max_dt_h), 1e-3)
    ta = (a["timestamp"].astype("int64") // 10 ** 9) / 3600.0
    tb = (b["timestamp"].astype("int64") // 10 ** 9) / 3600.0
    bin_a, bin_b = np.floor(ta / bin_h).astype(np.int64), np.floor(tb / bin_h).astype(np.int64)
    xa, xb = to_xyz(a["latitude"], a["longitude"]), to_xyz(b["latitude"], b["longitude"])
    r = float(chord_for_km(max_km))
    idx_b = pd.Series(np.arange(len(b))).groupby(bin_b).apply(np.asarray).to_dict()
    out = []
    for kb, ia in pd.Series(np.arange(len(a))).groupby(bin_a):
        cand = [idx_b.get(kb + d) for d in (-1, 0, 1)]
        cand = np.concatenate([c for c in cand if c is not None]) if any(c is not None for c in cand) else None
        if cand is None or not len(cand):
            continue
        tree = cKDTree(xb[cand])
        ia = ia.to_numpy()
        for i, js in zip(ia, tree.query_ball_point(xa[ia], r)):
            for j in cand[js] if len(js) else ():
                if abs(ta.iat[i] - tb.iat[j]) <= max_dt_h:
                    d = 2 * R_EARTH_KM * np.arcsin(min(np.linalg.norm(xa[i] - xb[j]) / 2, 1.0))
                    out.append((a["uid"].iat[i], b["uid"].iat[j], a["timestamp"].iat[i], b["timestamp"].iat[j], d))
    return pd.DataFrame(out, columns=["uid_a", "uid_b", "time_a", "time_b", "dist_km"])


def run(cfg, force=False):
    od = cfg["out_dir"]
    os.makedirs(od, exist_ok=True)
    sp = os.path.join(od, "overlap_summary.json")
    if os.path.exists(sp) and not force:
        print(f"overlap exists ({sp})")
        return json.load(open(sp))
    tracks = {}
    for name, m in cfg["manifests"].items():
        if not os.path.exists(m):
            print(f"WARNING: manifest {m} missing; pairs with {name} skipped")
            continue
        tracks[name] = read_tracks(read_manifest(m)["tracks"])
    enc = cfg.get("encounter", {})
    radii = enc.get("max_km", [5])
    radii = radii if isinstance(radii, list) else [radii]
    summary = dict(pairs={}, created=now_utc(), code_versions=code_versions())
    for a_name, b_name in cfg.get("pairs", []):
        if a_name not in tracks or b_name not in tracks:
            continue
        a, b = tracks[a_name].copy(), tracks[b_name].copy()
        po = period_overlap(a, b, float(cfg.get("grid_res_deg", 0.05)), cfg.get("period", "M"))
        po.to_csv(os.path.join(od, f"overlap_{a_name}_{b_name}_by_period.csv"), index=False)
        e = encounters(a, b, max(radii), float(enc.get("max_dt_h", 2)))
        e.to_csv(os.path.join(od, f"encounters_{a_name}_{b_name}.csv"), index=False)
        both = po[(po["ind_a"] > 0) & (po["ind_b"] > 0)]
        by_r = {str(r): dict(n=int((e["dist_km"] <= r).sum()),
                             pairs=int(e.loc[e["dist_km"] <= r, ["uid_a", "uid_b"]].drop_duplicates().shape[0]))
                for r in radii}
        summary["pairs"][f"{a_name}__{b_name}"] = dict(
            periods_both_tracked=int(len(both)), periods_with_shared_cells=int((both["shared_cells"] > 0).sum()),
            mean_jaccard_when_both=float(both["jaccard"].mean()) if len(both) else None,
            encounters_by_radius_km=by_r,
            interaction_supported=bool(len(both) and by_r[str(max(radii))]["n"] > 0))
    with open(sp, "w") as f:
        json.dump(summary, f, indent=1, default=str)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        run(yaml.safe_load(f), force=a.force)


if __name__ == "__main__":
    main()
