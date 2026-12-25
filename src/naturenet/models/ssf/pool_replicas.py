"""
Pool step-selection coefficients over location-error copies of the tracks.

    python -m naturenet.models.ssf.pool_replicas --main <benchmark dir> --replicas '<dir>/rep*/benchmark' --out pooled.csv

Reads ``coefficients.csv`` of the fit on the original tracks and of the fits on K copies (each copy = every fix moved
by its own location error, telemetry.augment). Rubin's rules: pooled beta = mean over copies, variance = mean
within-copy variance + (1 + 1/K) * between-copy variance. ``shift`` compares the pooled beta with the original in
units of the pooled SE: a large shift means location error alone moves that coefficient. The copies add error to
tracks that already contain some, so the pooled values are a sensitivity check, not an error-corrected estimate.
Within-copy SEs assume independent steps; use the grouped-bootstrap gains of the benchmark for model comparison.
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd


def pool(main, reps):
    r = pd.concat([d.assign(rep=i) for i, d in enumerate(reps)], ignore_index=True)
    g = r.groupby(["model", "feature"], sort=False)
    out = pd.DataFrame(dict(n_replicas=g.size(), beta_pooled=g["beta"].mean(),
                            within_var=g["se"].apply(lambda s: float(np.mean(s ** 2))),
                            between_var=g["beta"].var(ddof=1).fillna(0.0)))
    out["se_pooled"] = np.sqrt(out["within_var"] + (1 + 1 / out["n_replicas"]) * out["between_var"])
    out["same_sign_frac"] = g["beta"].apply(lambda b: float(max((b > 0).mean(), (b < 0).mean())))
    m = main.set_index(["model", "feature"])[["beta", "se"]]
    out = m.join(out, how="inner")
    out["shift"] = (out["beta_pooled"] - out["beta"]) / out["se_pooled"].replace(0, np.nan)
    return out.reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--main", required=True)
    ap.add_argument("--replicas", required=True, help="quoted glob of benchmark directories")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    mp = os.path.join(a.main, "coefficients.csv")
    reps = sorted(p for d in glob.glob(a.replicas) for p in glob.glob(os.path.join(d, "coefficients.csv")))
    if not os.path.exists(mp) or len(reps) < 2:
        print(f"WARNING: need {mp} and at least two replica fits (found {len(reps)}); nothing written")
        raise SystemExit(3)
    out = pool(pd.read_csv(mp), [pd.read_csv(p) for p in reps])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"{len(reps)} copies pooled -> {a.out}")
    print(out[["model", "feature", "beta", "beta_pooled", "se_pooled", "shift"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
