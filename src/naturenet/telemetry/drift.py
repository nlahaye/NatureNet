"""
Drift rate of every dive from depth records (elephant seals), and its daily median: a body-condition signal.

    python -m naturenet.telemetry.drift -y config/telemetry/drift_nes.yaml

Method of Robinson et al. (2010), as in rholser/NES_TrackDive_DataProcessing (pwr_DriftDive.m): the kernel density of
vertical speed over the whole dive (Gaussian, 0.1 m/s, evaluated from -1 to 1 m/s). The peak is the drift rate, and a
peak higher than 1 makes it a drift dive. Positive = rising while drifting = more buoyant = fatter. A dive that rests on
the sea floor looks like a drift rate of zero; compare with the water depth before use.

Config::

    dataset_id: drift_nes
    paths: [/data/.../level12/*_RawCurated/*.nc]
    groups: [CLEAN_ZOC_TDR1, CLEAN_ZOC_TDR2, CLEAN_ZOC_TDR3]   # first one holding data is used
    depth: CORR_DEPTH                # metres, zero-offset corrected
    time: DATE                       # MATLAB serial date
    min_depth_m: 10                  # dives: excursions at least this deep and long
    min_duration_s: 300
    min_samples: 20
    window_days: 5
    workers: 8
    out_dir: /data/.../telemetry/drift_nes

Writes one parquet per file (kept on a rerun), then <dataset_id>_daily.parquet (uid, date, dr_median, n_drift, dr_5d,
ddr_5d; see telemetry.dives.daily_drift) and <dataset_id>_report.csv. Files that cannot be read are reported and skipped.
"""
from __future__ import annotations

import argparse
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml

from .dives import daily_drift
from .ingest import resolve_paths

EDGES = np.arange(-1.6025, 1.6026, 0.005)
MID = (EDGES[1:] + EDGES[:-1]) / 2


def drift_rates(dt_s, depth, start, stop, width=0.1):
    """Peak height and drift rate (m/s, positive = rising) for dives given as sample ranges start:stop."""
    kern = np.exp(-.5 * (np.arange(-80, 81) * 0.005 / width) ** 2) / (width * np.sqrt(2 * np.pi))
    keep = np.abs(MID) <= 1.0001
    h, r = np.full(len(start), np.nan), np.full(len(start), np.nan)
    v = -np.diff(depth) / dt_s
    for i, (a, b) in enumerate(zip(start, stop)):
        x = v[a:b - 1]
        x = x[np.isfinite(x)]
        if len(x) < 5:
            continue
        c, _ = np.histogram(np.clip(x, -1.6, 1.6), EDGES)
        d = np.convolve(c, kern, "same")[keep] / len(x)
        k = int(d.argmax())
        h[i], r[i] = d[k], MID[keep][k]
    return h, r


def find_dives(t, depth, min_depth, min_dur_s, min_n, surface=2.0):
    """Sample ranges of excursions below ``surface`` that reach min_depth and last min_dur_s."""
    under = np.r_[False, depth > surface, False]
    a = np.flatnonzero(under[1:] & ~under[:-1])
    b = np.flatnonzero(~under[1:] & under[:-1])
    if not len(a):
        return a, b
    top = np.maximum.reduceat(depth, a)                       # max until the next dive starts; the gap is at the surface
    ok = (top >= min_depth) & (b - a >= min_n)
    ok[ok] &= (t[b[ok] - 1] - t[a[ok]]) * 86400 >= min_dur_s
    return a[ok], b[ok]


def one(job):
    path, cfg, out = job
    if os.path.exists(out):
        return dict(file=path, status="kept")
    import netCDF4
    try:
        with netCDF4.Dataset(path) as ds:
            t = None
            for g in cfg["groups"]:
                q = ds.groups.get(g)
                if q is None or cfg["depth"] not in q.variables or not len(q.variables[cfg["depth"]]):
                    continue
                t = np.ma.filled(q.variables[cfg["time"]][:].astype(float), np.nan)
                z = np.ma.filled(q.variables[cfg["depth"]][:].astype(float), np.nan)
                if np.isfinite(z).sum() > 1000 and np.nanmax(z) > cfg["min_depth_m"]:
                    break
                t = None
            if t is None:
                return dict(file=path, status=f"no depth record in {cfg['groups']}; groups: {list(ds.groups)}")
        ok = np.isfinite(t) & np.isfinite(z)
        t, z = t[ok], z[ok]
        if not 6e5 < np.median(t) < 9e5:
            return dict(file=path, status=f"time {np.median(t):.0f} is not a MATLAB date")
        dt = np.diff(t) * 86400
        step = float(np.median(dt))
        if not 0 < step <= 15:                                 # coarser records blur the drift phase
            return dict(file=path, status=f"sampled every {step:.0f} s, too coarse")
        a, b = find_dives(t, z, cfg["min_depth_m"], cfg["min_duration_s"], cfg["min_samples"])
        dt[(dt <= 0) | (dt > 3 * step)] = np.nan
        h, r = drift_rates(dt, z, a, b)
        uid = re.match(r"\d+", os.path.basename(path)).group(0)
        d = pd.DataFrame(dict(uid=uid, dive_start=pd.to_datetime(t[a] - 719529, unit="D").round("s"),
                              duration_s=(t[b - 1] - t[a]) * 86400,
                              max_depth_m=[z[i:j].max() for i, j in zip(a, b)], peak=h, drift_all=r))
        d["drift_rate"] = d["drift_all"].where(d["peak"] > 1)
        d.drop(columns="drift_all").to_parquet(out + ".tmp", index=False, compression="zstd")
        os.replace(out + ".tmp", out)
        return dict(file=path, status="ok", dives=len(d), drift_dives=int(d["drift_rate"].notna().sum()), sample_s=step)
    except Exception as e:  # noqa: BLE001 - report and continue
        return dict(file=path, status=f"unreadable: {e}")


def run(cfg):
    paths, _ = resolve_paths(cfg["paths"])
    od, did = cfg["out_dir"], cfg["dataset_id"]
    if not paths:
        print(f"WARNING: {did}: no depth records at {cfg['paths']}; nothing written")
        return None
    os.makedirs(os.path.join(od, "dives"), exist_ok=True)
    jobs = [(p, cfg, os.path.join(od, "dives", os.path.splitext(os.path.basename(p))[0] + ".parquet")) for p in paths]
    with ProcessPoolExecutor(int(cfg.get("workers", 8))) as ex:
        rep = pd.DataFrame(ex.map(one, jobs))
    rep.to_csv(os.path.join(od, f"{did}_report.csv"), index=False)
    print(rep["status"].str.slice(0, 120).value_counts().head(8).to_string())
    have = [j[2] for j in jobs if os.path.exists(j[2])]
    if not have:
        print(f"WARNING: {did}: no usable depth record; nothing written")
        return None
    d = pd.concat([pd.read_parquet(p) for p in have], ignore_index=True)
    day = daily_drift(d, "drift_rate", int(cfg.get("window_days", 5)))
    out = os.path.join(od, f"{did}_daily.parquet")
    day.to_parquet(out, index=False)
    print(f"{len(d)} dives of {d['uid'].nunique()} deployments, {d['drift_rate'].notna().mean():.1%} drift dives; "
          f"daily drift rate {day['dr_median'].quantile([.05, .5, .95]).round(3).tolist()} m/s -> {out}")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-y", "--yaml", required=True)
    with open(p.parse_args(argv).yaml) as f:
        run(yaml.safe_load(f))


if __name__ == "__main__":
    main()
