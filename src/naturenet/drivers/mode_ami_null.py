"""
Null distribution for the adjusted mutual information (AMI) between two decoded-mode series (any use case).

    python -m naturenet.drivers.mode_ami_null --ref_series <dir> --alt_series <dir> -o <out_dir> --label <label> \
        [--n_perm 1000] [--seed 0] [--null shift|perm|both]

<dir> holds *_time_series_pd.csv (uid, segment, seg_pos, latent) from plot_hiavi / plot_swirl_new, as used by
naturenet.drivers.compare_reward_projection --match steps. Fixes are matched on (uid, segment, seg_pos).

Nulls (the alt labels are randomized, the ref labels are kept):
  perm   labels shuffled across all shared fixes. AMI is already chance-adjusted, so this null is ~0 by design;
         it is reported as a check.
  shift  labels circularly shifted by a random offset within each (uid, segment). Run lengths, mode shares
         and the per-segment mode mix are kept, and only the alignment in time is broken. This is the
         informative null for sticky, autocorrelated mode sequences.
Output: <out_dir>/ami_null_<label>.csv, with one row per null: observed AMI, null mean / sd / 95th / 99th
percentile, z, and an empirical p = (1 + #null >= observed) / (1 + n_perm).
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score


def read_series(d):
    files = sorted(glob.glob(os.path.join(d, "*_time_series_pd.csv")))
    if not files:
        raise FileNotFoundError(f"no *_time_series_pd.csv in {d}")
    s = pd.concat([pd.read_csv(f, dtype={"uid": str}, usecols=["uid", "segment", "seg_pos", "latent"])
                   for f in files], ignore_index=True)
    s = s[np.isfinite(s["latent"])]
    s["latent"] = s["latent"].astype(int)
    return s.drop_duplicates(["uid", "segment", "seg_pos"])


def _shift(alt, groups, rng):
    out = alt.copy()
    for idx in groups:
        n = len(idx)
        if n > 1:
            out[idx] = np.roll(alt[idx], rng.integers(1, n))
    return out


def ami_null(ref_dir, alt_dir, n_perm=1000, seed=0, null="both"):
    m = read_series(ref_dir).merge(read_series(alt_dir), on=["uid", "segment", "seg_pos"],
                                   suffixes=("_ref", "_alt"))
    if m.empty:
        raise ValueError("no fixes shared by the two series")
    m = m.sort_values(["uid", "segment", "seg_pos"]).reset_index(drop=True)
    ref, alt = m["latent_ref"].to_numpy(), m["latent_alt"].to_numpy()
    obs = adjusted_mutual_info_score(ref, alt)
    groups = [np.asarray(v) for v in m.groupby(["uid", "segment"]).indices.values()]
    rng = np.random.default_rng(seed)
    rows = []
    for kind in (["perm", "shift"] if null == "both" else [null]):
        vals = np.empty(n_perm)
        for i in range(n_perm):
            a = rng.permutation(alt) if kind == "perm" else _shift(alt, groups, rng)
            vals[i] = adjusted_mutual_info_score(ref, a)
        sd = vals.std(ddof=1)
        rows.append(dict(null=kind, shared_fixes=len(m), n_segments=len(groups), ami_obs=obs,
                         null_mean=vals.mean(), null_sd=sd, null_q95=np.quantile(vals, 0.95),
                         null_q99=np.quantile(vals, 0.99), z=(obs - vals.mean()) / sd if sd > 0 else np.inf,
                         p_emp=(1 + (vals >= obs).sum()) / (1 + n_perm), n_perm=n_perm, seed=seed))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref_series", required=True)
    ap.add_argument("--alt_series", required=True)
    ap.add_argument("-o", "--out_dir", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--n_perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--null", choices=["perm", "shift", "both"], default="both")
    a = ap.parse_args()
    out = os.path.join(a.out_dir, f"ami_null_{a.label}.csv")
    os.makedirs(a.out_dir, exist_ok=True)
    df = ami_null(a.ref_series, a.alt_series, a.n_perm, a.seed, a.null)
    df.to_csv(out, index=False)
    print(df.round(4).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
