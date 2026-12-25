"""
Canonical choice table and loaders.

Long format, one row per alternative::

    stratum_id   choice occasion (one chosen row + its alternatives)
    alt_id       alternative index within the stratum (0 = observed when built from tracks)
    chosen       1 for the used alternative, 0 otherwise (exactly one per stratum)
    uid, group_id, dataset_id, time (optional)
    log_q        log proposal density of the alternative (iSSF importance correction; optional)
    <features>   numeric covariates; <context> columns are constant within a stratum (e.g. season, encounter)

``load_choice_table(cfg)`` maps external used / available tables (e.g. the Washington elk SSF tables or the Hwange
zebra SSF tables, which have no coordinates or times and therefore only declare ``choice_sets``) onto this schema and
writes a dataset manifest. Several files (seasons, tactics) can be combined, each with file-level context columns.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from naturenet.telemetry.provenance import code_versions, file_record, now_utc
from naturenet.telemetry.schema import write_manifest

REQUIRED = ("stratum_id", "alt_id", "chosen")


def validate(df, features=()):
    miss = [c for c in REQUIRED + tuple(features) if c not in df.columns]
    if miss:
        raise ValueError(f"choice table lacks columns {miss}")
    n_chosen = df.groupby("stratum_id")["chosen"].sum()
    bad = n_chosen[n_chosen != 1]
    if len(bad):
        raise ValueError(f"{len(bad)} strata do not have exactly one chosen alternative (e.g. {list(bad.index[:5])})")
    sizes = df.groupby("stratum_id").size()
    if (sizes < 2).any():
        raise ValueError(f"{int((sizes < 2).sum())} strata have fewer than two alternatives")
    for f in features:
        if not np.isfinite(df[f].to_numpy(float)).all():
            raise ValueError(f"feature {f!r} has non-finite values; impute or drop strata first")
    return True


def drop_incomplete_strata(df, features):
    """Drop strata with any non-finite feature (warn with the count) so validate() passes."""
    bad = ~np.isfinite(df[list(features)].to_numpy(float)).all(1)
    if bad.any():
        s = df.loc[bad, "stratum_id"].unique()
        print(f"WARNING: dropping {len(s)} strata with missing features")
        df = df[~df["stratum_id"].isin(s)]
    return df


def drop_unavailable_alternatives(df, features, min_alternatives=2):
    """Drop only the alternatives with a missing feature (land, outside the grid); a stratum goes when its chosen
    row is missing or fewer than ``min_alternatives`` rows remain. Returns (df, counts).

    Dropping whole strata instead would remove most coastal steps, because one of the drawn end points is often on
    land. The conditional logit stays valid: land was never available, so it does not belong in the choice set.
    """
    ok = np.isfinite(df[list(features)].to_numpy(float)).all(1)
    n0, s0 = len(df), df["stratum_id"].nunique()
    chosen_ok = set(df.loc[ok & (df["chosen"] == 1), "stratum_id"])
    d = df[ok & df["stratum_id"].isin(chosen_ok)]
    size = d.groupby("stratum_id")["alt_id"].transform("size")
    d = d[size >= int(min_alternatives)]
    s1 = d["stratum_id"].nunique()
    rep = dict(n_strata_in=int(s0), n_strata_kept=int(s1), n_strata_chosen_missing=int(s0 - len(chosen_ok)),
               n_strata_too_few_alternatives=int(len(chosen_ok) - s1), n_rows_in=int(n0), n_rows_kept=int(len(d)),
               frac_alternatives_unavailable=float(np.mean(~ok[(df["chosen"] == 0).to_numpy()])),
               missing_by_feature={f: int(v) for f, v in (~np.isfinite(df[list(features)].astype(float))).sum().items()
                                   if v})
    print(f"kept {s1}/{s0} strata; {rep['frac_alternatives_unavailable']:.1%} of alternatives unavailable "
          f"(land / outside the scenes); {rep['n_strata_chosen_missing']} strata dropped because the chosen step is")
    return d, rep


def standardize(df, features, stats=None):
    """z-score features; ``stats`` from the training fold must be reused for the test fold."""
    if stats is None:
        stats = {f: (float(df[f].mean()), float(df[f].std(ddof=0)) or 1.0) for f in features}
    out = df.copy()
    for f in features:
        m, s = stats[f]
        out[f] = (out[f] - m) / s
    return out, stats


def add_interactions(df, features, context):
    """feature x context products (context constant within a stratum); returns (df, new column names)."""
    new = []
    df = df.copy()
    for c in context:
        for f in features:
            n = f"{f}__x__{c}"
            df[n] = df[f] * df[c]
            new.append(n)
    return df, new


def _truthy_int(x):
    """1/0 from bools, numbers or TRUE/FALSE / yes/no strings (R and Excel exports)."""
    if x.dtype == bool:
        return x.astype(int)
    if pd.api.types.is_numeric_dtype(x):
        return (x.astype(float) != 0).astype(int)
    m = x.astype(str).str.strip().str.lower().map({"true": 1, "t": 1, "1": 1, "yes": 1, "y": 1,
                                                    "false": 0, "f": 0, "0": 0, "no": 0, "n": 0})
    if m.isna().any():
        raise ValueError(f"unrecognized chosen values {sorted(x[m.isna()].astype(str).unique())[:5]}")
    return m.astype(int)


def _norm(name):
    """Header key ignoring case, spaces and punctuation: 'Tactic.Cont', 'tactic_cont' -> 'tacticcont'."""
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def rename_columns(d, mapping):
    """Rename with ``mapping`` (source -> target); a source matches exactly or, failing that, ignoring case, spaces
    and punctuation (R / Excel exports turn 'Step Length' into 'Step.Length', headers get quoted or re-cased)."""
    mapping = dict(mapping or {})
    loose = {_norm(k): v for k, v in mapping.items()}
    ren = {}
    for c in d.columns:
        if c in mapping:
            ren[c] = mapping[c]
        elif _norm(c) in loose and loose[_norm(c)] not in d.columns:
            ren[c] = loose[_norm(c)]
    return d.rename(columns=ren)


def _recode(x, m):
    """Map values with ``m``, matching keys exactly, then stripped, then case-insensitively; warn on leftovers."""
    low = {str(k).strip().lower(): v for k, v in m.items()}
    y = x.map(lambda v: m[v] if v in m else m.get(str(v).strip(), low.get(str(v).strip().lower(), v)))
    left = sorted({str(v) for v in y.dropna().unique()} - {str(v) for v in m.values()})
    if left and pd.to_numeric(pd.Series(left), errors="coerce").isna().any():
        print(f"WARNING: {x.name}: values not in recode map (become missing): {left[:10]}")
    return y


def source_entries(cfg):
    """[(path, tag, file_context)] from ``path`` (one file) or ``paths`` (strings / globs or
    {path, tag, context: {col: value}} dicts). Missing files warn and are skipped."""
    import glob
    raw = cfg.get("paths") or ([cfg["path"]] if cfg.get("path") else [])
    out = []
    for i, e in enumerate(raw):
        e = e if isinstance(e, dict) else {"path": e}
        hits = sorted(glob.glob(os.path.expanduser(str(e["path"]))))
        if not hits:
            from naturenet.telemetry.schema import describe_missing
            print(f"WARNING: choice table source not found, skipping: {e['path']} ({describe_missing(e['path'])})")
        for h in hits:
            tag = e.get("tag") or (os.path.splitext(os.path.basename(h))[0] if len(raw) > 1 or len(hits) > 1
                                   else None)
            out.append((h, tag, dict(e.get("context") or {})))
    return out


def _read(path, read_opts):
    opts = dict(read_opts or {})
    if "sep" not in opts and not path.lower().endswith(".csv"):
        opts.update(sep=None, engine="python")          # .txt exports: sniff tab / comma / semicolon
    return pd.read_csv(path, **opts)


def load_choice_table(cfg):
    """
    cfg::

        dataset_id: washington_elk
        path: /data/.../choices.csv            # or paths: [glob, {path, tag, context: {col: value}}, ...]
        read: {sep: "\t"}                       # optional pandas.read_csv options (.txt files are sniffed)
        columns: {step_id_: stratum_id, case_: chosen, ID: uid}   # source name -> canonical / feature name
        recode: {lion_recent: {Tactic: 1, Control: 0}}            # optional value maps (after renaming)
        features: [elev_z, slope_z, open]
        context: [summer]                       # constant within a stratum (file-level context goes here too)
        capabilities: {choice_sets: true, georeferenced_locations: false, timestamps: false}
        out_dir: /data/.../choice/washington_elk

    With several source files the stratum ids are prefixed with the file tag, so strata stay unique.
    """
    parts, used = [], []
    for path, tag, fctx in source_entries(cfg):
        d = _read(path, cfg.get("read"))
        d.columns = [str(c).strip() for c in d.columns]
        d = rename_columns(d, cfg.get("columns", {}))
        for c in REQUIRED[::2]:
            if c not in d.columns:
                raise ValueError(f"{path}: no {c!r} column after renaming (columns: {list(d.columns)[:20]})")
        if tag is not None:
            d["stratum_id"] = tag + ":" + d["stratum_id"].astype(str)
            d["source_tag"] = tag
        for k, v in fctx.items():
            d[k] = v
        parts.append(d)
        used.append((path, list(d.columns)))
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True, sort=False)
    for col, m in (cfg.get("recode") or {}).items():
        if col in df.columns:
            df[col] = _recode(df[col], m)
    df["chosen"] = _truthy_int(df["chosen"])
    if "alt_id" not in df.columns:
        # used alternative first, so alt_id 0 = observed as for tables built from tracks
        df = df.sort_values(["stratum_id", "chosen"], ascending=[True, False], kind="stable")
        df["alt_id"] = df.groupby("stratum_id").cumcount()
    for c in ("uid", "group_id"):
        if c not in df.columns:
            df[c] = pd.NA
    df["dataset_id"] = cfg["dataset_id"]
    features, context = list(cfg.get("features", [])), list(cfg.get("context", []))
    dropped = []
    for path, cols in used:             # a column missing from any file would leave NaNs -> every stratum dropped
        miss = [f for f in features + context if f not in cols]
        if miss:
            print(f"WARNING: {os.path.basename(path)}: no column for {miss} after renaming; dropping them. "
                  f"Columns in the file: {cols}. Map the right header under `columns:` to keep them.")
            dropped += [f for f in miss if f not in dropped]
    features = [f for f in features if f not in dropped]
    context = [f for f in context if f not in dropped]
    if not features:
        raise ValueError(f"{cfg['dataset_id']}: none of the configured features are present")
    feats = features + context
    for f in feats:
        if f in df.columns:
            df[f] = pd.to_numeric(df[f], errors="coerce")
    df = drop_incomplete_strata(df, feats)
    validate(df, feats)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    out = os.path.join(cfg["out_dir"], f"{cfg['dataset_id']}_choices.csv")
    df.to_csv(out, index=False)
    caps = dict(dict(choice_sets=True), **cfg.get("capabilities", {}))
    write_manifest(os.path.join(cfg["out_dir"], f"{cfg['dataset_id']}_manifest.json"),
                   dict(dataset_id=cfg["dataset_id"], choices=out, source_files=[file_record(p) for p, _ in used],
                        features=features, context=context, dropped_columns=dropped, capabilities=caps,
                        citation=cfg.get("citation", {}), created=now_utc(), code_versions=code_versions()))
    return df


def main(argv=None):
    """python -m naturenet.models.ssf.choice_sets -y washington_elk.yaml  (pre-built choice table -> manifest)"""
    import argparse
    import yaml
    ap = argparse.ArgumentParser(description="Load a pre-built choice-set table and write its manifest.")
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.yaml))
    mp = os.path.join(cfg["out_dir"], f"{cfg['dataset_id']}_manifest.json")
    if os.path.exists(mp) and not a.force:
        print(f"{mp} exists (--force to rebuild)")
        return
    df = load_choice_table(cfg)
    if df is None:
        print(f"WARNING: {cfg['dataset_id']}: no source files found; nothing written")
        return
    print(f"{df['stratum_id'].nunique()} strata -> {mp}")


if __name__ == "__main__":
    main()
