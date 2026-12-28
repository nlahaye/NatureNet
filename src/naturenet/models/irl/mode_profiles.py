"""
What the modes of a finished ``map_swirl`` run do: when, where and in whom each mode occurs.

    python -m naturenet.models.irl.mode_profiles -y <the yaml used for the fits>

Reads the held-out mode of every step (the fit that left that animal or block out) for each model in ``profiles: {models: [...]}``
with two or more modes and writes ``mode_profiles.csv`` (share of steps in each mode by solar hour, month, animal, and any 0/1
column in ``profiles: {by: [...]}``) and ``mode_profiles.json``:

  labels        agreement with the resident / ranging windows of ``rhythm_timing`` (``profiles: {windows_csv: ...}``): balanced
                accuracy per step, and over animals the rank correlation of the share of time in the last mode
  hour_effect   does the share of the last mode change over the day? Range over solar hours, against each animal's modes shifted in
                time by random whole steps. Only meaningful for models without a time-of-day term, which put the rhythm in by hand

These are descriptions of modes, not evidence that a second mode exists: that is the held-out comparison in the summary.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from naturenet.models.irl import map_swirl as ms


def held_out_modes(ch, cfg, name, K):
    spec = ms.usable_models(ch, cfg).get(name)
    if spec is None:
        return None
    q = np.zeros((ch.n, K))
    for f, test in enumerate(ms.folds_of(ch, cfg)):
        r = ms._read(os.path.join(cfg["out_dir"], "fits", f"{name}_k{K}_f{f}.npz"), ms._key(ch, spec, cfg, K))
        if r is None:
            return None
        q[test] = r["modes"][test]
    return q


def labels(first, path):
    """1 = ranging, 0 = resident, NaN = no window; the window holding the step start."""
    w = pd.read_csv(path, dtype={"group_id": str, "uid": str}, parse_dates=["start", "end"])
    out = np.full(len(first), np.nan)
    t, u = pd.DatetimeIndex(first["time_start"]), first["uid"].astype(str).to_numpy()
    for r in w.itertuples():
        out[(u == r.group_id) & (t >= r.start) & (t <= r.end)] = r.trip == "ranging"
    return out


def hour_effect(z, uid, hour, rng, n=500):
    """z: share of the last mode per step; hour: 0..5 bin."""
    f = lambda z: np.ptp([z[hour == h].mean() for h in np.unique(hour)])
    ix = [np.flatnonzero(uid == u) for u in np.unique(uid)]
    o, s = f(z), []
    for _ in range(n):
        p = z.copy()
        for i in ix:
            p[i] = np.roll(z[i], rng.integers(0, len(i)))
        s.append(f(p))
    return dict(range=float(o), shifted=float(np.mean(s)), p=float((1 + (np.array(s) >= o).sum()) / (1 + n)))


def run(cfg):
    pc = cfg.get("profiles") or {}
    ch = ms.load(cfg)
    keep = np.ones(ch.n, bool) if ch.new is None else ch.new               # new animals: only those were held out
    f, uid = ch.first[keep].reset_index(drop=True), ch.uid[keep]
    t0, t1 = pd.DatetimeIndex(f["time_start"]), pd.DatetimeIndex(f["time"])
    from naturenet.models.ssf.social_features import solar_hour
    hour = (solar_hour(f["lon_start"], t0 + (t1 - t0) / 2) // 4).astype(int)
    by = {"solar_hour": [f"{4 * h:02d}-{4 * h + 4:02d}" for h in hour], "month": t0.month, "animal": f["uid"].astype(str)}
    by.update({c: f[c] for c in pc.get("by") or [] if c in f})
    lab = None
    if pc.get("windows_csv") and os.path.exists(pc["windows_csv"]):
        lab = labels(f, pc["windows_csv"])
        by["window_label"] = np.where(np.isnan(lab), None, np.where(lab == 1, "ranging", "resident"))
    elif pc.get("windows_csv"):
        print(f"WARNING: no window labels: {pc['windows_csv']}")
    rows, out, rng = [], {}, np.random.default_rng(int(cfg.get("seed", 0)))
    for name in pc.get("models") or list(cfg["models"]):
        for K in [k for k in ms.ks_of(cfg, name, cfg["models"].get(name) or {}) if k > 1]:
            q = held_out_modes(ch, cfg, name, K)
            if q is None:
                print(f"WARNING: {name} k={K}: fits missing; no profile")
                continue
            q = q[keep]
            for b, v in by.items():
                g = pd.DataFrame(q).groupby(np.asarray(v))
                for k in range(K):
                    rows += [dict(model=f"{name}_k{K}", mode=k, by=b, value=i, share=m, n_steps=c) for i, m, c in zip(g.size().index, g[k].mean(), g.size())]
            z = q[:, -1]
            e = dict(mode_share=q.mean(0).tolist(), hour_effect=hour_effect(z, uid, hour, rng))
            if lab is not None and set(lab[np.isfinite(lab)]) == {0.0, 1.0}:
                h, k = q.argmax(1) == K - 1, np.isfinite(lab)
                a = pd.DataFrame(dict(u=uid[k], m=h[k], l=lab[k])).groupby("u").mean()
                e["labels"] = dict(balanced_accuracy=float((h[lab == 1].mean() + (~h[lab == 0]).mean()) / 2), n_ranging_steps=int((lab == 1).sum()),
                                   n_ranging_animals=int((a["l"] > 0).sum()), rank_correlation_over_animals=float(a["m"].corr(a["l"], method="spearman")))
            out[f"{name}_k{K}"] = e
    if not out:
        return None
    pd.DataFrame(rows).to_csv(os.path.join(cfg["out_dir"], "mode_profiles.csv"), index=False, float_format="%.4f")
    p = os.path.join(cfg["out_dir"], "mode_profiles.json")
    with open(p + ".tmp", "w") as fh:
        json.dump(dict(profiles=out), fh, indent=1)
    os.replace(p + ".tmp", p)
    print(json.dumps(out, indent=1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        if run(yaml.safe_load(f)) is None:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
