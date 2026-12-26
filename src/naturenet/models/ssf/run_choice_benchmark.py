"""
Grouped cross-validated choice-model benchmark.

    python -m naturenet.models.ssf.run_choice_benchmark -y naturenet-terrestrial-studies/config/choice/washington_elk.yaml

Config::

    manifest: /data/.../washington_elk_manifest.json       # capabilities must include choice_sets
    choices: null                    # default: manifest["choices"]
    workflow: fit_choice_model       # or encounter_conditioned_choice (lion-zebra)
    group_col: group_id              # CV unit (herd / pack / individual); falls back to uid
    n_folds: 5
    seed: 0
    l2: 1.0e-3
    offset_col: null                 # log_q for importance-corrected iSSF
    standardize: true
    models:                          # name -> feature list (+ optional context interactions)
      null_movement: [sl, log_sl, cos_ta]
      env:          [sl, log_sl, cos_ta, ndvi, slope]
      env_context:  {features: [sl, log_sl, cos_ta, ndvi, slope], context: [winter], interact: [ndvi]}
      homing:       {features: [sl, log_sl, cos_ta, d_home_km], context: [pm, trip_day],
                     interactions: {d_home_km: [pm, trip_day]}}       # feature-specific context products
      full:         {groups: [move, env, season]}        # several named groups; one whose columns are missing is dropped
    categorical: {state: {min_share: 0.002}}   # features replaced by one 0/1 column per value (rarer values = reference)
    groups:                          # optional building blocks: {features, context, interactions}
      move:   [sl, log_sl, cos_ta]
      env:    [ndvi, slope]
      season: {context: [winter], interactions: {ndvi: [winter]}}
    join: [{path: /data/.../features.parquet, keys: [t, row, col]}]   # optional extra columns (csv or parquet)
    baseline: null_movement
    comparisons: [[env, null_movement]]   # extra (model, reference) pairs for the bootstrap
    incomplete: stratum              # stratum (drop it) | alternative (drop only the unavailable end points)
    purge_col: null                  # also remove training rows sharing this column with the test fold (e.g. group_col
                                     # trip_year + purge_col group_id: neither the year nor the animal is seen)
    bootstrap: {n: 1000, seed: 0}
    out_dir: /data/.../choice/washington_elk/benchmark

Outputs: ``strata_scores.csv`` (per held-out stratum and model: log score, rank), ``coefficients.csv`` (full-data
fit per model with SEs), ``benchmark_summary.json`` (mean log score, top-1, mean rank, log score gain vs baseline
with a grouped-bootstrap 95% interval). Existing outputs are reused unless --force.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from naturenet.telemetry.provenance import code_versions, now_utc
from naturenet.telemetry.schema import read_manifest_or_warn, require

from . import clogit
from .choice_sets import (add_interactions, drop_incomplete_strata, drop_unavailable_alternatives, standardize,
                          validate)


def _model_spec(spec):
    if isinstance(spec, dict):
        return list(spec.get("features", [])), list(spec.get("context", [])), list(spec.get("interact", []))
    return list(spec), [], []


def read_table(path, **kw):
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path, **kw)


def join_tables(df, joins):
    """Left-join extra feature tables; a missing file only warns, so the models that need it are skipped."""
    for j in joins or []:
        if not os.path.exists(j["path"]):
            print(f"WARNING: feature table not found, skipping: {j['path']}")
            continue
        x = read_table(j["path"])
        new = [c for c in x.columns if c not in df.columns]
        df = df.merge(x[list(j["keys"]) + new].drop_duplicates(j["keys"]), on=list(j["keys"]), how="left")
    return df


def resolve_groups(models, groups, columns):
    """Expand ``groups`` references into plain model specs. Groups with missing columns are dropped (warned); a model
    that thereby equals an earlier one is dropped too, because it would only repeat its score."""
    out = {}
    for name, m in models.items():
        if not (isinstance(m, dict) and m.get("groups")):
            out[name] = m
            continue
        fs, cx, inter, lost = [], [], {}, []
        for g in list(m["groups"]) + [{k: v for k, v in m.items() if k != "groups"}]:
            s = groups[g] if isinstance(g, str) else g
            s = s if isinstance(s, dict) else {"features": list(s)}
            it = s.get("interactions") or {}
            use = {*s.get("features", []), *s.get("context", []), *it, *sum(map(list, it.values()), [])}
            if isinstance(g, str) and use - set(columns):
                lost.append(f"{g} ({', '.join(sorted(use - set(columns)))})")
                continue
            fs += [f for f in s.get("features", []) if f not in fs]
            cx += [c for c in s.get("context", []) if c not in cx]
            for f, cs in it.items():
                inter.setdefault(f, [])
                inter[f] += [c for c in cs if c not in inter[f]]
        spec = dict(features=fs, context=cx, interactions=inter)
        need = {*inter, *sum(inter.values(), [])} - {*fs, *cx}
        if need:
            raise ValueError(f"model {name!r}: interactions use {sorted(need)}, which no group lists as feature or context")
        if lost:
            print(f"WARNING: model {name!r}: groups without data dropped: {'; '.join(lost)}")
            if any(spec == o for o in out.values()):
                print(f"WARNING: model {name!r} skipped: identical to another model without them")
                continue
        out[name] = spec
    return out


def group_folds(groups, n_folds, seed):
    u = np.array(sorted(pd.unique(groups.astype(str))))
    rng = np.random.default_rng(seed)
    rng.shuffle(u)
    n_folds = min(n_folds, len(u))
    return [set(x) for x in np.array_split(u, n_folds)]


def _design(df, spec):
    feats, ctx, inter = _model_spec(spec)
    df, new = add_interactions(df, inter, ctx) if (ctx and inter) else (df, [])
    for f, cs in ((spec.get("interactions") or {}) if isinstance(spec, dict) else {}).items():
        df, n = add_interactions(df, [f], [c for c in cs if f"{f}__x__{c}" not in new])
        new = new + n
    return df, feats + ctx + new


def expand_categorical(df, models, spec):
    """Replace a categorical feature (e.g. the SIT-FUSE state) by one indicator column per value."""
    for f, o in spec.items():
        if f not in df or not any(f in _model_spec(m)[0] for m in models.values()):
            continue
        share = df[f].value_counts(normalize=True)
        keep = sorted(share.index[share >= float((o or {}).get("min_share", 0.002))])
        if len(keep) == len(share):
            keep = [v for v in keep if v != share.idxmax()]          # reference = the commonest value
        cols = {f"{f}={v:g}": (df[f] == v).to_numpy(np.float32) for v in keep}
        df = pd.concat([df, pd.DataFrame(cols, index=df.index)], axis=1)
        print(f"{f}: {len(share)} values, {len(cols)} indicator columns")
        models = {n: _swap(m, f, list(cols)) for n, m in models.items()}
    return df, models


def _swap(m, f, cols):
    fs = [x for c in _model_spec(m)[0] for x in (cols if c == f else [c])]
    return dict(m, features=fs) if isinstance(m, dict) else fs


def cross_validate(df, models, group_col, n_folds, seed, l2, offset_col, do_std, purge_col=None):
    g = df[group_col].astype(str)
    folds = group_folds(g, n_folds, seed)
    rows = []
    for k, test_g in enumerate(folds):
        te_m = g.isin(test_g)
        tr, te = df[~te_m], df[te_m]
        if purge_col:
            n0 = tr["stratum_id"].nunique()
            tr = tr[~tr[purge_col].astype(str).isin(set(te[purge_col].astype(str)))]
            print(f"fold {k}: {n0 - tr['stratum_id'].nunique()}/{n0} training strata purged ({purge_col})")
        if tr.empty or te.empty:
            print(f"WARNING: fold {k} skipped (empty training or test set)")
            continue
        for name, spec in models.items():
            feats, ctx, inter = _model_spec(spec)
            base = feats + ctx
            if do_std and base:
                tr_s, st = standardize(tr, base)
                te_s, _ = standardize(te, base, st)
            else:
                tr_s, te_s = tr, te
            tr_d, cols = _design(tr_s, spec)
            te_d, _ = _design(te_s, spec)
            f = clogit.fit(tr_d, cols, l2=l2, offset_col=offset_col)
            sc = clogit.score(te_d, f, offset_col=offset_col)
            sc["model"], sc["fold"] = name, k
            if not f.converged:
                print(f"WARNING: {name}, fold {k}: the fit did not converge")
            sc["group"] = te_d.drop_duplicates("stratum_id").set_index("stratum_id")[group_col].astype(str) \
                .loc[sc["stratum_id"]].to_numpy()
            rows.append(sc)
    return pd.concat(rows, ignore_index=True)


def grouped_bootstrap_gain(scores, model, baseline, n=1000, seed=0):
    """Mean per-stratum log-score gain (model - baseline) with groups resampled with replacement."""
    a = scores[scores["model"] == model].set_index("stratum_id")
    b = scores[scores["model"] == baseline].set_index("stratum_id")
    j = a.join(b[["logp"]], rsuffix="_base", how="inner")
    j["gain"] = j["logp"] - j["logp_base"]
    per = j.groupby("group")["gain"].agg(["sum", "size"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per), size=(n, len(per)))
    s, c = per["sum"].to_numpy()[idx].sum(1), per["size"].to_numpy()[idx].sum(1)
    boot = s / c
    return dict(gain=float(j["gain"].mean()), ci95=[float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                n_groups=int(len(per)), n_strata=int(len(j)))


def run(cfg, force=False):
    od = cfg["out_dir"]
    os.makedirs(od, exist_ok=True)
    sp = os.path.join(od, "benchmark_summary.json")
    if os.path.exists(sp) and not force:
        print(f"benchmark exists ({sp})")
        return json.load(open(sp))
    man = read_manifest_or_warn(cfg.get("manifest"), "choice benchmark")
    if man is None:
        return None
    require(man, cfg.get("workflow", "fit_choice_model"))
    df = join_tables(read_table(cfg.get("choices") or man["choices"]), cfg.get("join"))
    cfg = dict(cfg, models=resolve_groups(cfg["models"], cfg.get("groups") or {}, df.columns))
    models = {}
    for name, spec in cfg["models"].items():   # warn and skip models whose columns the table does not have
        miss = [c for c in sum(_model_spec(spec)[:2], []) if c not in df.columns]
        if miss:
            print(f"WARNING: model {name!r} skipped: choice table lacks {miss} (see dropped_columns in the manifest)")
        else:
            models[name] = spec
    if not models:
        print("WARNING: no model can be fitted with the columns in the choice table; nothing written")
        return None
    allf = sorted({c for s in models.values() for c in sum(_model_spec(s)[:2], [])})
    miss_frac = df[allf].isna().mean().sort_values(ascending=False)
    n_all = df["stratum_id"].nunique()
    drop_rep = None
    if cfg.get("incomplete", "stratum") == "alternative":
        df, drop_rep = drop_unavailable_alternatives(df, allf)
    else:
        df = drop_incomplete_strata(df, allf)
    if not len(df):
        print("WARNING: every stratum has a missing feature; nothing fitted. Missing share per feature: "
              + ", ".join(f"{c}={v:.2f}" for c, v in miss_frac.items() if v > 0))
        return None
    validate(df, allf)
    keep = {"stratum_id", "alt_id", "chosen", "uid", "group_id", cfg.get("group_col", "group_id"), cfg.get("offset_col"),
            cfg.get("purge_col"), *allf}
    df = df[[c for c in df.columns if c in keep]]          # wide tables: every fold copies what is left
    df, models = expand_categorical(df, models, cfg.get("categorical") or {})
    gcol = cfg.get("group_col", "group_id")
    if gcol not in df or df[gcol].isna().all():
        print(f"WARNING: {gcol} missing; using uid for grouped CV")
        gcol = "uid"
    l2, off = float(cfg.get("l2", 1e-3)), cfg.get("offset_col")
    sc_path = os.path.join(od, "strata_scores.csv")
    if os.path.exists(sc_path) and not force:
        scores = pd.read_csv(sc_path)
    else:
        scores = cross_validate(df, models, gcol, int(cfg.get("n_folds", 5)), int(cfg.get("seed", 0)), l2, off,
                                bool(cfg.get("standardize", True)), cfg.get("purge_col"))
        scores.to_csv(sc_path, index=False)
    coefs = []
    for name, spec in models.items():
        feats, ctx, _ = _model_spec(spec)
        d = standardize(df, feats + ctx)[0] if cfg.get("standardize", True) and (feats + ctx) else df
        d, cols = _design(d, spec)
        f = clogit.fit(d, cols, l2=l2, offset_col=off)
        coefs += [dict(model=name, feature=c, beta=b, se=s) for c, b, s in zip(cols, f.beta, f.se)]
    pd.DataFrame(coefs).to_csv(os.path.join(od, "coefficients.csv"), index=False)
    summ = dict(models={}, n_strata_total=int(n_all), n_strata_used=int(df["stratum_id"].nunique()),
                missing_share={c: float(v) for c, v in miss_frac.items()}, group_col=gcol,
                purge_col=cfg.get("purge_col"), dropped=drop_rep, created=now_utc(), code_versions=code_versions())
    for name in models:
        s = scores[scores["model"] == name]
        summ["models"][name] = dict(mean_logp=float(s["logp"].mean()), top1=float((s["rank"] == 1).mean()),
                                    mean_rank=float(s["rank"].mean()),
                                    chance_logp=float((-np.log(s["n_alt"])).mean()))
    base = cfg.get("baseline")
    bs = cfg.get("bootstrap", {})
    if base in models:
        for name in models:
            if name != base:
                summ["models"][name]["vs_" + base] = grouped_bootstrap_gain(scores, name, base, int(bs.get("n", 1000)),
                                                                           int(bs.get("seed", 0)))
    for m, ref in cfg.get("comparisons") or []:
        if m in models and ref in models:
            summ.setdefault("comparisons", {})[f"{m}_vs_{ref}"] = grouped_bootstrap_gain(
                scores, m, ref, int(bs.get("n", 1000)), int(bs.get("seed", 0)))
        else:
            print(f"WARNING: comparison {m} vs {ref} skipped (model not fitted)")
    with open(sp, "w") as f:
        json.dump(summ, f, indent=1)
    return summ


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        run(yaml.safe_load(f), force=a.force)


if __name__ == "__main__":
    main()
