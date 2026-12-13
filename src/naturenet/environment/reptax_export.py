"""
Export environment patches / embeddings at used and available locations in the Rep_Taxonomy input layout.

    python -m naturenet.environment.reptax_export -y naturenet-terrestrial-studies/config/environment/reptax_export_canada.yaml

Layout (read by ``python -m reptaxonomy.robustness.geo_intrinsic_dimension``; no import of Rep_Taxonomy here)::

    <root>/embeddings/<condition>/<model>/test/embd_<stem>.npy     (C, h, w) patch or (C,) vector
    <root>/work/manifests/<condition>.json                         stems, lats, lons, times, tags, point_tags

Config::

    root: /data/.../reptax/canada
    conditions:
      wolves_used:      {movement_csv: /data/.../canada_wolves_movement_2h.csv, kind: used, max_points: 5000}
      wolves_available: {movement_csv: /data/.../canada_wolves_movement_2h.csv, kind: available, per_used: 1,
                         buffer_km: 10, max_points: 5000}
    models:
      raw_env:   {scene_index_csv: ..., env_meta_json: ..., channels: null, patch: 9, mode: historical_replay}
      sitfuse_k: {sitfuse_npz: [/data/.../embed/canada.*.npz], max_dist_km: 2, max_dt_days: 8}
    seed: 0

``available`` points are drawn uniformly within ``buffer_km`` of a random used fix at the same time (a local
availability design, matching the iSSF framing). ``raw_env`` writes (C, patch, patch) windows from SceneStack;
``sitfuse_*`` matches each point to the nearest SIT-FUSE export pixel (embed_views ``<name>.<pair_id>.npz`` fields
row, col, lat, lon, time, embed) within distance / time tolerances and writes its (C,) embedding.
Existing ``embd_<stem>.npy`` files are kept (rerun fills only missing ones).
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import yaml

from naturenet.models.ssf.candidates import destination
from naturenet.telemetry.provenance import code_versions, now_utc


def points_for_condition(spec, rng):
    tr = pd.read_csv(spec["movement_csv"], parse_dates=["timestamp"])
    tr["uid"] = tr["uid"].astype(str)
    n = int(spec.get("max_points", 5000))
    used = tr.sample(n=min(n, len(tr)), random_state=int(rng.integers(1 << 31))) if len(tr) > n else tr
    if spec.get("kind", "used") == "used":
        pts = used[["uid", "timestamp", "latitude", "longitude"]].copy()
    else:
        k = int(spec.get("per_used", 1))
        base = used.loc[used.index.repeat(k)]
        r = float(spec.get("buffer_km", 10)) * np.sqrt(rng.uniform(size=len(base)))
        b = rng.uniform(0, 2 * np.pi, size=len(base))
        la, lo = destination(base["latitude"].to_numpy(), base["longitude"].to_numpy(), b, r)
        pts = pd.DataFrame(dict(uid=base["uid"].to_numpy(), timestamp=base["timestamp"].to_numpy(), latitude=la,
                                longitude=lo))
    pts = pts.reset_index(drop=True)
    pts["stem"] = [f"{spec.get('kind', 'used')}_{i:07d}" for i in range(len(pts))]
    return pts


def write_manifest(root, cond, pts, kind, extra_tags=None):
    p = os.path.join(root, "work", "manifests", f"{cond}.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    man = dict(stems=list(pts["stem"]), lats=[float(x) for x in pts["latitude"]],
               lons=[float(x) for x in pts["longitude"]], times=[str(t) for t in pts["timestamp"]],
               tags=dict(dict(kind=kind), **(extra_tags or {})),
               point_tags=dict(uid=list(pts["uid"].astype(str)), kind=[kind] * len(pts)))
    with open(p, "w") as f:
        json.dump(man, f)
    return p


def export_raw(root, cond, model, spec, pts):
    from .scene_stack import SceneStack
    st = SceneStack(spec["scene_index_csv"], spec["env_meta_json"], mode=spec.get("mode", "historical_replay"),
                    max_age_days=spec.get("max_age_days"))
    d = os.path.join(root, "embeddings", cond, model, "test")
    os.makedirs(d, exist_ok=True)
    n_new = 0
    for r in pts.itertuples(index=False):
        p = os.path.join(d, f"embd_{r.stem}.npy")
        if os.path.exists(p):
            continue
        a = st.patch(r.latitude, r.longitude, r.timestamp, int(spec.get("patch", 9)), spec.get("channels"))
        np.save(p, a)
        n_new += 1
    return n_new


def _load_sitfuse(paths):
    rows = []
    for p in paths:
        try:
            z = np.load(p)
        except Exception as e:  # noqa: BLE001
            print(f"WARNING: {p}: {e}")
            continue
        rows.append(dict(lat=z["lat"].ravel(), lon=z["lon"].ravel(), time=np.asarray(z["time"]).ravel(),
                         embed=np.asarray(z["embed"], np.float32).reshape(len(z["lat"].ravel()), -1)))
    if not rows:
        return None
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def export_sitfuse(root, cond, model, spec, pts):
    from scipy.spatial import cKDTree
    from naturenet.telemetry.overlap import chord_for_km, to_xyz
    paths = sorted(p for g in spec["sitfuse_npz"] for p in glob.glob(g))
    E = _load_sitfuse(paths)
    if E is None:
        print(f"WARNING: no SIT-FUSE exports for {model}; skipped")
        return 0
    et = pd.to_datetime(pd.Series(E["time"]), errors="coerce").to_numpy("datetime64[ns]")
    tree = cKDTree(to_xyz(E["lat"], E["lon"]))
    d = os.path.join(root, "embeddings", cond, model, "test")
    os.makedirs(d, exist_ok=True)
    r_max = float(chord_for_km(float(spec.get("max_dist_km", 2))))
    dt_max = np.timedelta64(int(float(spec.get("max_dt_days", 8)) * 86400), "s")
    q = to_xyz(pts["latitude"], pts["longitude"])
    n_new, n_miss = 0, 0
    for i, cand in enumerate(tree.query_ball_point(q, r_max)):
        p = os.path.join(d, f"embd_{pts['stem'].iat[i]}.npy")
        if os.path.exists(p):
            continue
        t = np.datetime64(pts["timestamp"].iat[i], "ns")
        cand = [j for j in cand if np.isnat(et[j]) or abs(et[j] - t) <= dt_max]
        if not cand:
            n_miss += 1
            continue
        j = cand[int(np.argmin(np.linalg.norm(tree.data[cand] - q[i], axis=1)))]
        np.save(p, E["embed"][j])
        n_new += 1
    if n_miss:
        print(f"WARNING: {model}/{cond}: {n_miss} points without a SIT-FUSE pixel within tolerance")
    return n_new


def run(cfg):
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    root = cfg["root"]
    summary = dict(conditions={}, created=now_utc(), code_versions=code_versions())
    for cond, spec in cfg["conditions"].items():
        mp = os.path.join(root, "work", "manifests", f"{cond}.json")
        if os.path.exists(mp):
            man = json.load(open(mp))
            pts = pd.DataFrame(dict(stem=man["stems"], latitude=man["lats"], longitude=man["lons"],
                                    timestamp=pd.to_datetime(man["times"]), uid=man["point_tags"]["uid"]))
        else:
            if not os.path.exists(spec["movement_csv"]):
                print(f"WARNING: {spec['movement_csv']} missing; condition {cond} skipped")
                continue
            pts = points_for_condition(spec, rng)
            write_manifest(root, cond, pts, spec.get("kind", "used"), spec.get("tags"))
        summary["conditions"][cond] = dict(n_points=len(pts), models={})
        for model, mspec in cfg["models"].items():
            n = export_sitfuse(root, cond, model, mspec, pts) if "sitfuse_npz" in mspec else \
                export_raw(root, cond, model, mspec, pts)
            summary["conditions"][cond]["models"][model] = n
    os.makedirs(os.path.join(root, "work"), exist_ok=True)
    with open(os.path.join(root, "work", "naturenet_export_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        run(yaml.safe_load(f))


if __name__ == "__main__":
    main()
