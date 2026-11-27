"""
Number of SIT-FUSE environment classes at every level (fine, parent, coarse K cuts), in the scenes and along tracks.

Generic for any SIT-FUSE / NatureNet use case with heir (fine) labels: fine id = num_child * parent + child.
Sources (any subset; every count says where it came from):
  --fine_level_json   <levels or base dir>/env_clusters/<output_uid>_level.json of the fine env_data_format run
                      (level_ids = every valid fine id in the scene calendar = K_env); older runs without it
                      fall back to the sibling <output_uid>_class_mapper.pkl
  --level_json        name=path for other levels (e.g. parent=.../levels/parent/env_clusters/final_env_maps__level.json);
                      their n_clusters is reported as written and checked against the fine-derived count
  --hierarchy_json    SIT-FUSE cluster_hierarchy.json (parents seen when the hierarchy was built, pixel counts,
                      core parents >= min_parent_pixels, cuts {K: {parent: coarse}})
  --series_dir        exported final-run series (*_time_series_pd.csv, column `env` = state index 0..K_env-1 of the
                      fine class mapper); gives the classes actually visited by the tracks
Outputs (<out_dir>/<tag>_*):
  level_counts.csv    level, source, n_classes (+ n_core for parents, n_fixes for tracks)
  parent_table.csv    parent, n_children (fine ids seen), pixels, core, coarse_K<k>, track fixes
  level_counts.json   the same numbers plus the settings

    python -m naturenet.environment.level_counts --tag whales \\
        --fine_level_json /data/nlahaye/NatureNet/Blue_Whale_v2/env_clusters/final_env_maps__level.json \\
        --level_json parent=/data/nlahaye/NatureNet/Blue_Whale_v2/levels/parent/env_clusters/final_env_maps__level.json \\
        --hierarchy_json /data/nlahaye/output/Learnergy/COP_WHALE_V2/hierarchy/cluster_hierarchy.json \\
        --series_dir /data/nlahaye/NatureNet/Blue_Whale_v2/final/hiql_kin/plots/series_hiavi_s1 \\
        --out_dir /data/nlahaye/NatureNet/Blue_Whale_v2/drivers/level_counts
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd


def read_json(p):
    with open(p) as f:
        return json.load(f)


def read_level(p):
    """<output_uid>_level.json, or (older env_data_format runs) the sibling <output_uid>_class_mapper.pkl."""
    if os.path.exists(p):
        return read_json(p)
    pk = p[:-len("_level.json")] + "_class_mapper.pkl" if p.endswith("_level.json") else None
    if pk and os.path.exists(pk):
        import pickle
        with open(pk, "rb") as f:
            m = pickle.load(f)
        ids = sorted(int(round(k)) for k, v in m.items() if v is not None and v >= 0)
        print(f"level_counts: {p} missing - using {pk}")
        return dict(level="fine", n_clusters=len(ids), level_ids=ids)
    raise FileNotFoundError(p)


def load_series_env(series_dirs, exclude_uid_regex=None):
    rows = []
    for d in series_dirs or []:
        files = sorted(glob.glob(os.path.join(d, "*_time_series_pd.csv")))
        if not files:
            print(f"level_counts: no *_time_series_pd.csv in {d} - skipped")
            continue
        for f in files:
            t = pd.read_csv(f, usecols=lambda c: c in ("uid", "env"), dtype={"uid": str})
            t["series_dir"] = d
            rows.append(t)
    if not rows:
        return None
    s = pd.concat(rows, ignore_index=True)
    s = s[np.isfinite(s["env"])]
    if exclude_uid_regex:
        s = s[~s["uid"].astype(str).str.contains(exclude_uid_regex, regex=True)]
    return s


def counts(fine_level_json=None, level_jsons=None, hierarchy_json=None, series_dirs=None, ks=None, num_child=None,
           exclude_uid_regex=None):
    rows, info = [], {}
    h = read_json(hierarchy_json) if hierarchy_json and os.path.exists(hierarchy_json) else None
    if hierarchy_json and h is None:
        print(f"level_counts: {hierarchy_json} missing - hierarchy counts skipped")
    nc = int(num_child or (h or {}).get("num_child") or 5)
    info["num_child"] = nc
    fine_ids = None
    if fine_level_json:
        fl = read_level(fine_level_json)
        if fl.get("level", "fine") != "fine":
            raise ValueError(f"{fine_level_json} is level {fl.get('level')}, not fine")
        fine_ids = np.array(sorted(int(i) for i in fl["level_ids"]), dtype=np.int64)
        rows.append(dict(level="fine", source="scenes (fine class mapper)", n_classes=len(fine_ids)))
        par = np.unique(fine_ids // nc)
        rows.append(dict(level="parent", source="scenes (fine ids // num_child)", n_classes=len(par)))
        ch = pd.Series(fine_ids // nc).value_counts()
        info["children_per_parent"] = {str(k): int(v) for k, v in ch.value_counts().sort_index().items()}
    for name, p in (level_jsons or {}).items():
        try:
            lj = read_level(p)
        except FileNotFoundError:
            print(f"level_counts: {p} missing - {name} skipped")
            continue
        rows.append(dict(level=name, source=f"scenes ({name} class mapper)", n_classes=int(lj["n_clusters"])))
    cuts = {}
    if h is not None:
        parents = np.array(h["parents"], dtype=np.int64)
        core = set(int(p) for p in h.get("core_parents", []))
        rows.append(dict(level="parent", source="hierarchy build scenes", n_classes=len(parents), n_core=len(core),
                         min_parent_pixels=h.get("min_parent_pixels")))
        cuts = {int(k): {int(p): int(c) for p, c in m.items()} for k, m in h["cuts"].items()}
        for k in sorted(ks or cuts, reverse=True):
            if k not in cuts:
                print(f"level_counts: no cut K = {k} in {hierarchy_json}")
                continue
            used = len(set(cuts[k].values()))
            rows.append(dict(level=f"k{k}", source="hierarchy cut", n_classes=used))
    s = load_series_env(series_dirs, exclude_uid_regex)
    track_par = None
    if s is not None:
        env = s["env"].to_numpy(np.int64)
        if fine_ids is None:
            rows.append(dict(level="state index", source="tracks", n_classes=int(np.unique(env).size),
                             n_fixes=len(env)))
        else:
            ok = (env >= 0) & (env < len(fine_ids))
            info["track_fixes_outside_mapper"] = int((~ok).sum())       # absorbing / invalid state
            fid = fine_ids[env[ok]]
            rows.append(dict(level="fine", source="tracks", n_classes=int(np.unique(fid).size), n_fixes=int(ok.sum())))
            tp = fid // nc
            track_par = pd.Series(tp).value_counts()
            rows.append(dict(level="parent", source="tracks", n_classes=int(track_par.size), n_fixes=int(ok.sum())))
            for k in sorted(ks or cuts, reverse=True):
                if k in cuts:
                    cl = [cuts[k].get(int(p)) for p in tp]
                    rows.append(dict(level=f"k{k}", source="tracks",
                                     n_classes=len({c for c in cl if c is not None}), n_fixes=int(ok.sum()),
                                     n_unmapped=int(sum(c is None for c in cl))))
    table = None
    if h is not None or fine_ids is not None:
        pids = np.array(sorted(set(h["parents"]) if h is not None else set(np.unique(fine_ids // nc))), np.int64)
        table = pd.DataFrame(dict(parent=pids))
        if fine_ids is not None:
            ch = pd.Series(fine_ids // nc).value_counts()
            table["n_children"] = table["parent"].map(ch).fillna(0).astype(int)
        if h is not None:
            px = dict(zip(h["parents"], h.get("parent_pixels", [np.nan] * len(h["parents"]))))
            table["pixels"] = table["parent"].map(px)
            table["core"] = table["parent"].isin(h.get("core_parents", []))
            for k in sorted(ks or cuts, reverse=True):
                if k in cuts:
                    table[f"coarse_K{k}"] = table["parent"].map(cuts[k])
        if track_par is not None:
            table["track_fixes"] = table["parent"].map(track_par).fillna(0).astype(int)
    return pd.DataFrame(rows), table, info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--fine_level_json")
    ap.add_argument("--level_json", nargs="*", default=[], help="name=path")
    ap.add_argument("--hierarchy_json")
    ap.add_argument("--series_dir", nargs="*", default=[])
    ap.add_argument("--ks", type=int, nargs="*", default=None)
    ap.add_argument("--num_child", type=int, default=None)
    ap.add_argument("--exclude_uid_regex", default=None, help="e.g. '__' to drop augmented copies")
    a = ap.parse_args(argv)
    lj = dict(x.split("=", 1) for x in a.level_json)
    t, table, info = counts(a.fine_level_json, lj, a.hierarchy_json, a.series_dir, a.ks, a.num_child,
                            a.exclude_uid_regex)
    os.makedirs(a.out_dir, exist_ok=True)
    pre = os.path.join(a.out_dir, a.tag + "_")
    t.to_csv(pre + "level_counts.csv", index=False)
    if table is not None:
        table.to_csv(pre + "parent_table.csv", index=False)
    info.update(counts=t.to_dict(orient="records"), inputs=dict(fine_level_json=a.fine_level_json, level_json=lj,
                hierarchy_json=a.hierarchy_json, series_dir=a.series_dir))
    with open(pre + "level_counts.json", "w") as f:
        json.dump(info, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(t.to_string(index=False))
    print(f"level_counts -> {pre}level_counts.csv")


if __name__ == "__main__":
    main()
