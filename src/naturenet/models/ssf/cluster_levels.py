"""
How much of the useful variables survives clustering, by number of clusters, input set and an extra layer?

    python -m naturenet.models.ssf.cluster_levels -y naturenet-terrestrial-studies/config/diagnostics/cluster_levels.yaml

Every labelling (the SIT-FUSE states, the states split into sub-clusters, k-means of a feature block at several K) is
summarised by the mean of each target variable per cluster. Two outputs:

``k_curve.csv``              share of each target's variance the cluster means explain in cells not used for fitting
``<table>_levels.parquet``   the cluster means at every choice end point, columns ``<target>__<labelling>``. A choice model
                             on them needs one coefficient per variable whatever K is, so labellings compare fairly:
                             its gain / the gain of the measured variables = information kept

Config::

    cube: .../cube.parquet                      # naturenet.environment.state_cube
    cube_features: null                         # optional export_point_features output(s) for the cube: a path or a list
    tables: {canada_wolves: {choices: ..., features: null}}     # features: the same export for the end points
    targets: [elevation, slope, ruggedness, ndvi, snow, lc_forest, lc_shrub, lc_herb]
    blocks:                                     # columns to cluster: a list, a prefix (emb_*), or all_channels
      raw: all_channels
      core: [elevation, slope, ruggedness, ndvi, snow, lc_forest, lc_shrub, lc_herb]
    k: {active: active, k400: 400, k2000: 2000}   # active = number of SIT-FUSE states with >= 0.2 % of the sample
    labels: {child: child}                      # optional labellings already in the features: {name: column}, e.g. the
                                                # trained SIT-FUSE child heads (export_point_features, child_labels: true)
    sub: 5                                      # sub-clusters per SIT-FUSE state (null = off)
    max_fit: 300000
    seed: 0
    out_dir: ...

Blocks are z-scored per column; ``emb_*`` / ``raww_*`` / ``head_*`` components keep their relative variances.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from naturenet.environment.state_diagnostics import META

KEY = ["t", "row", "col"]
COMPONENTS = ("emb_", "raww_", "head_")


class Labeller:
    """k-means (optionally one model per parent state) on a block of columns."""

    def __init__(self, cols, k, seed=0, parents=None):
        self.cols, self.k, self.seed, self.parents = list(cols), int(k), seed, parents

    def _z(self, d):
        return ((d[self.cols].to_numpy(np.float32) - self.mu) / self.sd).astype(np.float32)

    def fit(self, d):
        X = d[self.cols].to_numpy(np.float64)
        self.mu = X.mean(0).astype(np.float32)
        sd = X.std(0)
        if all(c.startswith(COMPONENTS) for c in self.cols):
            sd = np.full_like(sd, sd.max())
        self.sd = np.where(sd > 0, sd, 1).astype(np.float32)
        Z = self._z(d)
        if self.parents is None:
            self.m = {None: _kmeans(Z, self.k, self.seed)}
        else:
            s = d["state"].to_numpy()
            self.m = {int(u): _kmeans(Z[s == u], self.k, self.seed) for u in np.unique(s)}
        self.n = sum(m.n_clusters for m in self.m.values())
        return self

    def predict(self, d):
        Z = self._z(d)
        if self.parents is None:
            return self.m[None].predict(Z).astype(np.int64)
        s, out = d["state"].to_numpy(), np.full(len(d), -1, np.int64)
        for i, (u, m) in enumerate(self.m.items()):
            q = np.flatnonzero(s == u)
            if len(q):
                out[q] = i * self.k + m.predict(Z[q])
        return out


class ColumnLabels:
    """A labelling that is already a column (the SIT-FUSE states, or labels of trained child heads)."""

    def __init__(self, col="state"):
        self.col = col

    def fit(self, d):
        self.n = d[self.col].nunique()
        return self

    def predict(self, d):
        return d[self.col].to_numpy(np.int64)


def _kmeans(Z, k, seed):
    from sklearn.cluster import MiniBatchKMeans
    k = max(1, min(k, len(Z) // 10))
    return MiniBatchKMeans(k, random_state=seed, batch_size=max(4096, 4 * k), n_init=3, max_iter=60).fit(Z)


def cluster_means(d, lab, targets):
    g = d[targets].groupby(lab).mean()
    return g, d[targets].mean()


def apply_means(lab, mu, overall):
    """Cluster means per row; clusters unseen in the fit get the overall mean."""
    return mu.reindex(lab).fillna(overall).to_numpy(np.float32)


def resolve_block(spec, columns, channels):
    if spec == "all_channels":
        return list(channels)
    if isinstance(spec, str):
        return [c for c in columns if c.startswith(spec.rstrip("*"))]
    miss = [c for c in spec if c not in columns]
    if miss:
        print(f"WARNING: block columns missing, dropped: {miss}")
    return [c for c in spec if c in columns]


def _load(path, features, what):
    if not os.path.exists(path):
        print(f"WARNING: {what} not found: {path}")
        return None
    d = pd.read_parquet(path)
    for path in [features] if isinstance(features, str) else features or []:
        if not os.path.exists(path):
            print(f"WARNING: features of {what} not found: {path}")
            return None
        f = pd.read_parquet(path)
        d = d.merge(f[[c for c in f.columns if c in KEY or c not in d.columns]], on=KEY, how="left")
    return d


def run(cfg, force=False):
    od = cfg["out_dir"]
    curve = os.path.join(od, "k_curve.csv")
    outs = {n: os.path.join(od, f"{n}_levels.parquet") for n in cfg["tables"]}
    if os.path.exists(curve) and all(os.path.exists(p) for p in outs.values()) and not force:
        print(f"exists: {curve}")
        return curve
    cube = _load(cfg["cube"], cfg.get("cube_features"), "space-time sample")
    if cube is None:
        return None
    os.makedirs(od, exist_ok=True)
    label_cols = {n: c for n, c in (cfg.get("labels") or {}).items() if c in cube}
    for n in set(cfg.get("labels") or {}) - set(label_cols):
        print(f"WARNING: label column of {n} missing, skipped")
    channels = [c for c in cube.columns if c not in META and not c.startswith(COMPONENTS)
                and c not in ("state_check", "state_prob", *label_cols.values())]
    targets = [c for c in cfg["targets"] if c in cube]
    blocks = {n: resolve_block(s, cube.columns, channels) for n, s in cfg["blocks"].items()}
    blocks = {n: c for n, c in blocks.items() if c}
    need = sorted({*targets, *sum(blocks.values(), []), *label_cols.values()})
    cube = cube[(cube["state"] >= 0) & np.isfinite(cube[need]).all(axis=1)]
    if cube.empty or not (blocks or label_cols):
        print("WARNING: no usable row or block; nothing written")
        return None
    seed = int(cfg.get("seed", 0))
    rng = np.random.default_rng(seed)
    test_cells = set(rng.permutation(cube["cell"].unique())[: max(1, cube["cell"].nunique() // 4)])
    te_m = cube["cell"].isin(test_cells)
    fit, test = (d.sample(min(len(d), int(cfg.get("max_fit", 300000))), random_state=seed) for d in (cube[~te_m], cube[te_m]))
    share = fit["state"].value_counts(normalize=True)
    active = int((share >= 0.002).sum())
    labs = {"state": ColumnLabels(), **{n: ColumnLabels(c) for n, c in label_cols.items()}}
    for b, cols in blocks.items():
        for kn, k in (cfg.get("k") or {}).items():
            labs[f"{b}_{kn}"] = Labeller(cols, active if k == "active" else k, seed)
        if cfg.get("sub"):
            labs[f"{b}_sub"] = Labeller(cols, int(cfg["sub"]), seed, parents=True)
    rows, fitted = [], {}
    var = ((test[targets] - fit[targets].mean()) ** 2).mean()
    for n, L in labs.items():
        L.fit(fit)
        mu, ov = cluster_means(fit, L.predict(fit), targets)
        fitted[n] = (L, mu, ov)
        err = ((test[targets].to_numpy() - apply_means(L.predict(test), mu, ov)) ** 2).mean(0)
        r2 = 1 - err / np.where(var > 0, var, np.nan)
        rows += [dict(labelling=n, n_clusters=int(L.n), variable=t, r2=float(v)) for t, v in zip(targets, r2)]
        rows.append(dict(labelling=n, n_clusters=int(L.n), variable="MEAN", r2=float(np.nanmean(r2))))
        print(f"{n:16s} K={L.n:5d}  mean R2 {np.nanmean(r2):.3f}")
    for name, spec in cfg["tables"].items():
        d = _load(spec["choices"], spec.get("features"), name)
        if d is None:
            continue
        d["state"] = d["state"].fillna(-1)
        ok = (d["state"] >= 0).to_numpy() & np.isfinite(d[need].to_numpy(float)).all(1)
        q = d[ok].astype({"state": np.int64})
        res = d[["stratum_id", "alt_id"]].copy()
        cols = {}
        for n, (L, mu, ov) in fitted.items():
            v = np.full((len(d), len(targets)), np.nan, np.float32)
            v[ok] = apply_means(L.predict(q), mu, ov)
            cols.update({f"{t}__{n}": v[:, j] for j, t in enumerate(targets)})
        res = pd.concat([res, pd.DataFrame(cols, index=d.index)], axis=1)
        res.to_parquet(outs[name] + ".tmp", index=False, compression="zstd")
        os.replace(outs[name] + ".tmp", outs[name])
        print(f"{name}: {ok.mean():.1%} of end points labelled -> {outs[name]}")
    pd.DataFrame(rows).to_csv(curve, index=False)
    with open(os.path.join(od, "levels.json"), "w") as f:
        json.dump(dict(active_states=active, labellings={n: int(L.n) for n, L in labs.items()}, targets=targets,
                       blocks=blocks, n_fit=len(fit), n_test=len(test)), f, indent=1)
    return curve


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
