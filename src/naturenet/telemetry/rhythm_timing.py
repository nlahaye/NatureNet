"""
When animals are active, next to ``rhythms`` (which measures how strong each cycle is, not when it peaks).

    python -m naturenet.telemetry.rhythm_timing -y wa_rhythms.yaml --windows     # cut tracks into windows, for rhythms.py
    python -m naturenet.telemetry.rhythm_timing -y wa_rhythms.yaml [--force]     # timing, light, pairs

``--windows`` cuts every track into pieces of ``window_days`` with their own uid (ANIMAL|w03), so that one long track gives the
"several trips per animal" that ``rhythms`` compares, and labels each piece by its extent: ``ranging`` when the 95 % radius
exceeds ``ranging.r95_km`` or the centre moved more than ``ranging.shift_km`` since the piece before, else ``resident``.

  timing_windows.csv   per window: peak hour and strength of the 24 h and 12 h activity curve in local solar time, share of the
                       variance explained, activity at night over activity by day, extent, label
  timing_summary.json  does the peak hour repeat within an animal (against windows shuffled between animals in the same month)?
                       effect of night, twilight and moonlight on activity; label differences; pairs. Intervals are over animals
  synchrony.csv        per pair: correlation of activity after removing each animal's own hour-of-day x month mean, at the same
                       time and with one track moved by whole days (what a shared daily rhythm and season explain); separately
                       while the two are more than ``apart_km`` apart. Positive then = active at the same times without company

Activity is log(1 + km/h) between fixes, so hours with several fixes apart are averages: with 4 h fixes a peak is good to
about an hour at best and cycles under 8 h are invisible.

``source_manifest`` = the whole tracks (``tracks``: a file to use instead of the one it names, e.g. the 4 h table);
``tracks_manifest`` = the windows written here, which is what ``rhythms`` reads from the same yaml.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from .ingest import read_tracks
from .provenance import code_versions, now_utc
from .schema import read_manifest_or_warn, write_manifest

KM = 111.195


def _hours(t):
    return pd.DatetimeIndex(t).to_numpy("datetime64[s]").astype(np.int64) / 3600


def cut(tk, days, rg):
    """tracks with columns ``animal``, ``window`` and a row per window with extent and label"""
    out, rows = [], []
    for u, g in tk.sort_values("timestamp").groupby("uid"):
        h = _hours(g["timestamp"])
        w = ((h - h[0]) // (24 * days)).astype(int)
        g = g.assign(animal=u, window=w, uid=[f"{u}|w{i:02d}" for i in w])
        out.append(g)
        last = None
        for i, q in g.groupby("window"):
            la, lo = q["latitude"].median(), q["longitude"].median()
            k = np.cos(np.deg2rad(la)) * KM
            r = float(np.quantile(np.hypot((q["latitude"] - la) * KM, (q["longitude"] - lo) * k), .95))
            s = np.nan if last is None or last[0] != i - 1 else float(np.hypot((la - last[1]) * KM, (lo - last[2]) * k))
            last = (i, la, lo)
            far = r > float(rg.get("r95_km", 8)) or s > float(rg.get("shift_km", 5))
            rows.append(dict(uid=f"{u}|w{i:02d}", group_id=u, trip="ranging" if far else "resident", year=q["timestamp"].iloc[0].year,
                             month=q["timestamp"].iloc[len(q) // 2].month, manipulated="N", start=q["timestamp"].iloc[0],
                             end=q["timestamp"].iloc[-1], n_fixes=len(q), r95_km=r, shift_km=s))
    return pd.concat(out, ignore_index=True), pd.DataFrame(rows)


def write_windows(cfg, force=False):
    od = cfg["out_dir"]
    did = cfg.get("dataset_id", "windows")
    mp = os.path.join(od, f"{did}_manifest.json")
    if os.path.exists(mp) and not force:
        print(f"{mp} exists")
        return True
    man = read_manifest_or_warn(cfg["source_manifest"], "rhythm windows")
    if man is None:
        return False
    os.makedirs(od, exist_ok=True)
    tk, w = cut(read_tracks(cfg.get("tracks") or man["tracks"]), float(cfg.get("window_days", 45)), cfg.get("ranging") or {})
    p = os.path.join(od, f"{did}_tracks.parquet")
    tk.to_parquet(p, index=False, compression="zstd")
    w.to_csv(os.path.join(od, "windows.csv"), index=False, float_format="%.4f")
    write_manifest(mp, dict(dataset_id=did, tracks=p, source_manifest=cfg["source_manifest"], window_days=cfg.get("window_days", 45),
                            created=now_utc(), code_versions=code_versions()))
    print(f"{w['group_id'].nunique()} animals, {len(w)} windows, {int((w['trip'] == 'ranging').sum())} ranging")
    return True


def steps(tk, max_dt_h):
    """Activity per step with its solar hour and light."""
    from naturenet.models.ssf.choice_features import sun_elevation
    from naturenet.models.ssf.social_features import moon_dark, solar_hour
    out = []
    for u, g in tk.sort_values("timestamp").groupby("animal"):
        h, la, lo = _hours(g["timestamp"]), g["latitude"].to_numpy(float), g["longitude"].to_numpy(float)
        dt, km = np.diff(h), np.hypot(np.diff(la) * KM, np.diff(lo) * KM * np.cos(np.deg2rad(la[:-1])))
        ok = (dt > 0) & (dt <= max_dt_h) & (g["window"].to_numpy()[1:] == g["window"].to_numpy()[:-1])
        t0, t1 = pd.DatetimeIndex(g["timestamp"][:-1][ok]), pd.DatetimeIndex(g["timestamp"][1:][ok])
        la, lo = la[:-1][ok], lo[:-1][ok]
        el = np.stack([sun_elevation(la, lo, t0 + (t1 - t0) * f) for f in np.linspace(0, 1, 9)])
        out.append(pd.DataFrame(dict(uid=g["uid"].to_numpy()[:-1][ok], animal=u, t=t0, h=h[:-1][ok], dt=dt[ok], lat=la, lon=lo,
                                     month=t0.month, y=np.log1p(km[ok] / dt[ok]), solar=solar_hour(lo, t0 + (t1 - t0) / 2),
                                     night=(el < -6).mean(0), twilight=((el >= -6) & (el < 6)).mean(0), moon=moon_dark(la, lo, t0, t1))))
    return pd.concat(out, ignore_index=True)


def harmonics(q):
    a = 2 * np.pi * q["solar"].to_numpy() / 24
    X = np.c_[np.ones(len(q)), np.cos(a), np.sin(a), np.cos(2 * a), np.sin(2 * a)]
    y = q["y"].to_numpy()
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b
    n, d = q["night"] > .75, q["night"] < .25
    return dict(n_steps=len(q), mean=y.mean(), amp24=np.hypot(b[1], b[2]), peak24=float(np.arctan2(b[2], b[1]) / (2 * np.pi) * 24 % 24),
                amp12=np.hypot(b[3], b[4]), peak12=float(np.arctan2(b[4], b[3]) / (2 * np.pi) * 12 % 12),
                r2=1 - (r ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12),
                night_minus_day=float(q.loc[n, "y"].mean() - q.loc[d, "y"].mean()) if n.sum() > 10 and d.sum() > 10 else np.nan)


def _alike_hours(w, col, period, rng, n):
    """Mean cosine between the peak hours of two windows of one animal, against windows shuffled between animals in a month."""
    z = np.exp(2j * np.pi * w[col].to_numpy() / period)
    ix = list(w.groupby("group_id").indices.values())
    prs = np.array([(a, b) for v in ix for k, a in enumerate(v) for b in v[k + 1:]], int).reshape(-1, 2)
    if len(prs) < 10:
        return None
    f = lambda z: float((z[prs[:, 0]] * z[prs[:, 1]].conj()).real.mean())
    mo = list(w.groupby("month").indices.values())
    s = []
    for _ in range(n):
        p = z.copy()
        for v in mo:
            p[v] = z[rng.permutation(v)]
        s.append(f(p))
    o = f(z)
    return dict(similarity=o, shuffled=float(np.mean(s)), p=float((1 + (np.array(s) >= o).sum()) / (1 + n)), n_pairs=len(prs))


def _boot(v, rng, n):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return dict(mean=float(v.mean()) if len(v) else np.nan, ci95=[np.nan, np.nan], n_animals=len(v))
    b = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return dict(mean=float(v.mean()), ci95=[float(x) for x in np.quantile(b, [.025, .975])], n_animals=len(v))


def light(st, rng, n, min_steps=200):
    """Per animal, then over animals: activity against night and twilight (month means removed) and moonlight among night steps
    (hour x month means removed), in standard deviations of the animal's activity."""
    rows = []
    for u, q in st.groupby("animal"):
        if len(q) < min_steps:
            continue
        sd = q["y"].std()
        d = q[["y", "night", "twilight"]] - q.groupby("month")[["y", "night", "twilight"]].transform("mean")
        b = np.linalg.lstsq(d[["night", "twilight"]].to_numpy(), d["y"].to_numpy(), rcond=None)[0] / sd
        r = dict(animal=u, night=b[0], twilight=b[1], moonlight=np.nan)
        k = q[q["night"] > .5]
        g = [k["month"], k["solar"].floordiv(2)]
        if len(k) >= min_steps / 4:
            e = k[["y", "moon"]] - k[["y", "moon"]].groupby(g).transform("mean")
            v = (e["moon"] ** 2).sum()
            r["moonlight"] = float((e["moon"] * e["y"]).sum() / v / sd) if v > 1e-6 else np.nan
        rows.append(r)
    t = pd.DataFrame(rows)
    return t, {c: _boot(t[c], rng, n) for c in ("night", "twilight", "moonlight")} if len(t) else {}


def synchrony(st, pairs, step_h, apart_km, shifts, min_n=40):
    st = st.assign(slot=np.round(st["h"] / step_h).astype(int))
    st["r"] = st["y"] - st.groupby(["animal", "month", st["solar"].floordiv(step_h)])["y"].transform("mean")
    by = {u: q.drop_duplicates("slot").set_index("slot") for u, q in st.groupby("animal")}
    per, rows = int(round(24 / step_h)), []
    for a, b in pairs:
        if a not in by or b not in by:
            print(f"WARNING: pair {a} / {b}: no steps")
            continue
        A, B = by[a], by[b]
        s = A.index.intersection(B.index)
        km = np.hypot((A.loc[s, "lat"] - B.loc[s, "lat"]) * KM, (A.loc[s, "lon"] - B.loc[s, "lon"]) * KM * np.cos(np.deg2rad(A["lat"].mean())))
        for part, use in (("all", s), ("apart", s[(km > apart_km).to_numpy()]), ("within_250m", s[(km <= .25).to_numpy()])):
            def c(d):
                j = use[(use + d * per).isin(B.index)]
                if len(j) < max(min_n, .4 * len(use)):
                    return np.nan
                x, y = A.loc[j, "r"].to_numpy(), B.loc[j + d * per, "r"].to_numpy()
                return float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else np.nan
            o, z = c(0), np.array([c(d) for d in shifts])
            z = z[np.isfinite(z)]
            rows.append(dict(pair=f"{a}_{b}", part=part, n_steps=len(use), r_same_time=o, r_shifted=z.mean() if len(z) else np.nan,
                             r_shifted_high=np.quantile(z, .95) if len(z) else np.nan, n_shifts=len(z),
                             p=(1 + (z >= o).sum()) / (1 + len(z)) if len(z) >= 10 and np.isfinite(o) else np.nan))
    return pd.DataFrame(rows)


def run(cfg, force=False):
    od = cfg["out_dir"]
    sp = os.path.join(od, "timing_summary.json")
    if os.path.exists(sp) and not force:
        print(f"{sp} exists")
        return True
    if not write_windows(cfg, force):
        return False
    rng, n = np.random.default_rng(int(cfg.get("seed", 0))), int(cfg.get("n_resamples", 2000))
    tk = read_tracks(os.path.join(od, f"{cfg.get('dataset_id', 'windows')}_tracks.parquet"))
    w = pd.read_csv(os.path.join(od, "windows.csv"), dtype={"uid": str, "group_id": str})
    h = float(cfg["track_step_h"])
    st = steps(tk, 1.2 * h)
    need = float(cfg.get("min_cover", .5)) * float(cfg.get("window_days", 45)) * 24 / h
    f = pd.DataFrame({u: harmonics(q) for u, q in st.groupby("uid") if len(q) >= need}).T
    w = w.merge(f, left_on="uid", right_index=True, how="inner").reset_index(drop=True)
    if w.empty:
        print("WARNING: no window is complete enough; nothing written")
        return False
    w.to_csv(os.path.join(od, "timing_windows.csv"), index=False, float_format="%.4f")
    lt, ls = light(st, rng, n)
    lt.to_csv(os.path.join(od, "light_by_animal.csv"), index=False, float_format="%.4f")
    one = w.groupby("group_id")[["amp24", "amp12", "r2", "night_minus_day"]].mean()
    s = dict(n_animals=int(w["group_id"].nunique()), n_windows=len(w), window_days=cfg.get("window_days", 45),
             curve={c: _boot(one[c], rng, n) for c in one}, light=ls,
             peak_repeats_within_animal={c: _alike_hours(w, c, p, rng, n) for c, p in (("peak24", 24), ("peak12", 12))})
    # typical peak: every animal counts once, windows weighted by the strength of the cycle
    mean = lambda q, c, a, p: float(np.angle(np.mean([np.sum(g[a] * np.exp(2j * np.pi * g[c] / p)) / g[a].sum() for _, g in q.groupby("group_id")])) / (2 * np.pi) * p % p)
    s["typical_peak_solar_hour"] = {k: dict(peak24=mean(q, "peak24", "amp24", 24), peak12=mean(q, "peak12", "amp12", 12), n_windows=len(q),
                                            n_animals=int(q["group_id"].nunique()))
                                    for k, q in [("all", w), ("summer", w[w["month"].isin([6, 7, 8])]), ("winter", w[w["month"].isin([12, 1, 2])]),
                                                 *w.groupby("trip")] if len(q)}
    both = w.groupby(["group_id", "trip"])[["mean", "amp24", "amp12", "r2", "night_minus_day"]].mean().unstack("trip")
    if {"ranging", "resident"} <= set(w["trip"]):
        s["ranging_minus_resident_same_animal"] = {c: _boot((both[c]["ranging"] - both[c]["resident"]).dropna(), rng, n)
                                                   for c in ("mean", "amp24", "amp12", "r2", "night_minus_day")}
    if cfg.get("pairs"):
        lo, hi = cfg.get("shift_days", [7, 35])
        y = synchrony(st, cfg["pairs"], h, float(cfg.get("apart_km", 1)), [k * d for d in range(int(lo), int(hi) + 1) for k in (-1, 1)])
        y.to_csv(os.path.join(od, "synchrony.csv"), index=False, float_format="%.4f")
        s["pairs"] = y.astype(object).where(y.notna(), None).to_dict("records")
    s.update(created=now_utc(), code_versions=code_versions())
    with open(sp + ".tmp", "w") as fh:
        json.dump(s, fh, indent=1, default=float)
    os.replace(sp + ".tmp", sp)
    print(json.dumps({k: v for k, v in s.items() if k not in ("code_versions",)}, indent=1, default=float))
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--windows", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    if not (write_windows(cfg, a.force) if a.windows else run(cfg, a.force)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
