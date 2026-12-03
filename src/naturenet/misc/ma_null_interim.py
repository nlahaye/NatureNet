"""
Interim time-shift null test from the CV part files of multi-agent runs (run_hiavi_multiagent / run_scales_multiagent),
before (or without) the merge. Read-only; safe while null jobs run (atomic part writes; unreadable files skipped).

For every parts folder <run>/parts/<model>_<fingerprint>/ with cv_K<K>_obs.csv:
  per variant: observed pooled gain (sum of d_total over held-out animals), per step, animals improved, and against the
    finished null replicates cv_K<K>_null####.csv that contain the variant: null mean / sd and
    p_gain = (1 + #{null >= observed}) / (1 + n_null)      (same formula as the merge)
  selection (variants null-tested in every finished replicate, >= 2): best observed variant vs the per-replicate max
    over the same variants -> p_gain_max (kernel choice inside the null).
With n finished replicates the smallest attainable p is 1 / (n + 1); the merge's ma_summary.json is the final result.

  python -m naturenet.misc.ma_null_interim --roots <R>/multiagent <R>/multiagent_scales_kin --K 5 --out <dir>
writes <dir>/ma_null_interim.csv, ma_null_selection.csv, MA_NULLS.md
"""
import argparse
import glob
import os
import re

import pandas as pd


def _read(path):
    try:
        return pd.read_csv(path)
    except Exception:            # being written / empty
        return None


def scan(roots, K):
    rows, sel_rows = [], []
    for root in roots:
        for obs_p in sorted(glob.glob(os.path.join(root, "**", "parts", "*", f"cv_K{K}_obs.csv"), recursive=True)):
            folder = os.path.dirname(obs_p)
            run = os.path.relpath(os.path.dirname(os.path.dirname(folder)), os.path.dirname(root))
            ob = _read(obs_p)
            if ob is None or "variant" not in ob:
                continue
            nulls = []
            for p in sorted(glob.glob(os.path.join(folder, f"cv_K{K}_null[0-9]*.csv"))):
                d = _read(p)
                if d is not None and "variant" in d and len(d):
                    m = re.search(r"null(\d+)\.csv$", p)
                    d = d.assign(null_id=int(m.group(1)))
                    nulls.append(d)
            nu = pd.concat(nulls, ignore_index=True) if nulls else pd.DataFrame(columns=["variant", "null_id", "d_total"])
            base = dict(run=run, parts=os.path.basename(folder), K=K, n_null_parts=len(nulls),
                        newest_null=pd.Timestamp(max(os.path.getmtime(p) for p in
                                                     glob.glob(os.path.join(folder, f"cv_K{K}_null[0-9]*.csv"))),
                                                 unit="s").strftime("%Y-%m-%d %H:%M") if nulls else "")
            obs_by = ob.groupby("variant")
            pooled = obs_by["d_total"].sum()
            for v, g in obs_by:
                ent = dict(base, variant=v, pooled_gain=float(pooled[v]),
                           gain_per_step=float(g["d_total"].sum() / max(g["n_test_steps"].sum(), 1))
                           if "n_test_steps" in g else None,
                           animals_improved=int((g["d_total"] > 0).sum()), n_animals=int(len(g)))
                nv = nu[nu["variant"] == v]
                if len(nv):
                    npool = nv.groupby("null_id")["d_total"].sum()
                    ent.update(n_null=int(len(npool)), null_mean=float(npool.mean()), null_sd=float(npool.std(ddof=0)),
                               p_gain=float((1 + (npool >= pooled[v]).sum()) / (1 + len(npool))),
                               min_p=1.0 / (1 + len(npool)))
                else:
                    ent.update(n_null=0)
                rows.append(ent)
            if nulls:
                sets = [set(d["variant"].astype(str)) for d in nulls]
                names = sorted(set.intersection(*sets) & set(pooled.index))
                if len(names) >= 2:
                    mx = nu[nu["variant"].isin(names)].groupby(["null_id", "variant"])["d_total"].sum() \
                        .groupby("null_id").max()
                    best = pooled[names].idxmax()
                    sel_rows.append(dict(base, variants=",".join(names), best_variant=best,
                                         best_pooled_gain=float(pooled[best]), n_null=int(len(mx)),
                                         null_max_mean=float(mx.mean()),
                                         p_gain_max=float((1 + (mx >= pooled[best]).sum()) / (1 + len(mx))),
                                         min_p=1.0 / (1 + len(mx))))
    return pd.DataFrame(rows), pd.DataFrame(sel_rows)


def _md(df):
    try:
        return df.to_markdown(index=False, floatfmt=".4g")
    except ImportError:          # no tabulate
        return "```\n" + df.to_string(index=False) + "\n```"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    df, sel = scan([r for r in a.roots if os.path.isdir(r)], a.K)
    df.to_csv(os.path.join(a.out, "ma_null_interim.csv"), index=False)
    sel.to_csv(os.path.join(a.out, "ma_null_selection.csv"), index=False)
    with open(os.path.join(a.out, "MA_NULLS.md"), "w") as f:
        f.write("# Interim time-shift null test (from part files)\n\nInterim: the merged ma_summary.json is final. "
                "Smallest attainable p = 1 / (n_null + 1).\n\n")
        if len(df):
            cols = [c for c in ["run", "variant", "pooled_gain", "gain_per_step", "animals_improved", "n_animals",
                                "n_null", "null_mean", "null_sd", "p_gain", "newest_null"] if c in df]
            f.write("## Per variant\n\n" + _md(df[cols]) + "\n\n")
        if len(sel):
            cols = ["run", "variants", "best_variant", "best_pooled_gain", "n_null", "null_max_mean", "p_gain_max"]
            f.write("## Selection over the null-tested kernels\n\n" + _md(sel[cols])
                    + "\n")
        if not len(df):
            f.write("No observed parts found.\n")
    print(f"{len(df)} variant rows ({int((df['n_null'] > 0).sum()) if len(df) else 0} with nulls), "
          f"{len(sel)} selection rows -> {a.out}")


if __name__ == "__main__":
    main()
