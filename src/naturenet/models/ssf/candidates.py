"""
Integrated step-selection (iSSF) alternatives from regular tracks.

For every observed step (t -> t+1, with a previous step for the heading) draw ``n_alt`` alternatives from a
tentative gamma step-length x von Mises turning-angle distribution fitted to the training steps, and record the
movement covariates (``sl``, ``log_sl``, ``cos_ta``, and per stratum ``log_sl_prev``, the previous step length: slow
= searching, fast = travelling, known before the step) plus the log proposal density ``log_q`` of each alternative
(gamma x von Mises, per unit length / angle). Two standard ways to use them:

* covariates: include ``sl``, ``log_sl``, ``cos_ta`` in the clogit (Avgar et al. 2016 iSSF; the movement kernel is
  then recovered from the tentative parameters + coefficients);
* offset: pass ``offset_col="log_q"`` to clogit.fit so selection coefficients are importance corrected.

Endpoints are returned as lat / lon (+ the step time) so any feature provider (naturenet.environment.scene_stack)
can annotate them; ``annotate(table, provider, channels)`` does that.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

R_EARTH_KM = 6371.0088


def bearings_and_steps(lat, lon):
    """Step length (km) and bearing (rad, clockwise from north) of consecutive fixes (length n-1)."""
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    dla, dlo = np.diff(la), np.diff(lo)
    a = np.sin(dla / 2) ** 2 + np.cos(la[:-1]) * np.cos(la[1:]) * np.sin(dlo / 2) ** 2
    d = 2 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    y = np.sin(dlo) * np.cos(la[1:])
    x = np.cos(la[:-1]) * np.sin(la[1:]) - np.sin(la[:-1]) * np.cos(la[1:]) * np.cos(dlo)
    return d, np.arctan2(y, x)


def destination(lat, lon, bearing, dist_km):
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    dr = np.asarray(dist_km) / R_EARTH_KM
    la2 = np.arcsin(np.sin(la) * np.cos(dr) + np.cos(la) * np.sin(dr) * np.cos(bearing))
    lo2 = lo + np.arctan2(np.sin(bearing) * np.sin(dr) * np.cos(la), np.cos(dr) - np.sin(la) * np.sin(la2))
    return np.rad2deg(la2), (np.rad2deg(lo2) + 540) % 360 - 180


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def fit_tentative(tracks, min_step_km=1e-3):
    """Gamma (shape, scale) for step lengths and von Mises (kappa, mu) for turning angles."""
    sls, tas = [], []
    for _, g in tracks.sort_values("timestamp").groupby("uid", sort=False):
        if len(g) < 3:
            continue
        d, b = bearings_and_steps(g["latitude"].to_numpy(), g["longitude"].to_numpy())
        sls.append(d)
        tas.append(wrap(np.diff(b))[d[1:] > min_step_km])
    sl = np.concatenate(sls) if sls else np.array([1.0])
    sl = np.clip(sl, min_step_km, None)
    ta = np.concatenate(tas) if tas else np.array([0.0])
    shape, _, scale = stats.gamma.fit(sl, floc=0)
    kappa, mu, _ = stats.vonmises.fit(ta, fscale=1)
    return dict(gamma_shape=float(shape), gamma_scale=float(scale), vm_kappa=float(kappa), vm_mu=float(mu),
                n_steps=int(len(sl)))


def log_q(sl, ta, tent):
    return (stats.gamma.logpdf(sl, tent["gamma_shape"], scale=tent["gamma_scale"]) +
            stats.vonmises.logpdf(ta, tent["vm_kappa"], loc=tent["vm_mu"]))


def build_candidates(tracks, tent, n_alt=10, seed=0, min_step_km=1e-3, max_dt_h=None):
    """Long-format choice table: one stratum per observed step that has a previous step."""
    rng = np.random.default_rng(seed)
    rows = []
    sid = 0
    for uid, g in tracks.sort_values("timestamp").groupby("uid", sort=False):
        if len(g) < 3:
            continue
        lat, lon = g["latitude"].to_numpy(), g["longitude"].to_numpy()
        t = g["timestamp"].to_numpy()
        d, b = bearings_and_steps(lat, lon)
        grp = g["group_id"].iloc[0] if "group_id" in g else None
        dt_h = np.diff(t).astype("timedelta64[s]").astype(float) / 3600
        for k in range(1, len(d)):
            if max_dt_h and (dt_h[k] > max_dt_h or dt_h[k - 1] > max_dt_h):
                continue
            heading = b[k - 1]
            sl_obs = max(d[k], min_step_km)
            ta_obs = wrap(b[k] - heading)
            sl_a = np.clip(rng.gamma(tent["gamma_shape"], tent["gamma_scale"], n_alt), min_step_km, None)
            ta_a = wrap(stats.vonmises.rvs(tent["vm_kappa"], loc=tent["vm_mu"], size=n_alt, random_state=rng))
            sl_all = np.r_[sl_obs, sl_a]
            ta_all = np.r_[ta_obs, ta_a]
            la2, lo2 = destination(lat[k], lon[k], heading + ta_all, sl_all)
            la2[0], lo2[0] = lat[k + 1], lon[k + 1]
            lq = log_q(sl_all, ta_all, tent)
            for j in range(n_alt + 1):
                rows.append((sid, j, int(j == 0), uid, grp, t[k + 1], t[k], lat[k], lon[k], la2[j], lo2[j], sl_all[j],
                             np.log(sl_all[j]), np.cos(ta_all[j]), lq[j], np.log(max(d[k - 1], min_step_km))))
            sid += 1
    cols = ["stratum_id", "alt_id", "chosen", "uid", "group_id", "time", "time_start", "lat_start", "lon_start", "latitude",
            "longitude", "sl", "log_sl", "cos_ta", "log_q", "log_sl_prev"]
    return pd.DataFrame(rows, columns=cols)


def add_central_place(table, tracks):
    """Distance of every end point to where the track started, and time since then (only past information).

    ``d_home_km`` (end point to the first fix), ``trip_day`` (days from the first fix to the step start) and
    ``trip_year`` (year of the first fix). Without them, a seal that heads out and comes home looks as if it selects
    whatever the ocean does along that route.
    """
    f = tracks.sort_values("timestamp").groupby("uid")[["timestamp", "latitude", "longitude"]].first()
    f = f.loc[table["uid"].astype(str)]
    la1, lo1 = np.deg2rad(f["latitude"].to_numpy()), np.deg2rad(f["longitude"].to_numpy())
    la2, lo2 = np.deg2rad(table["latitude"].to_numpy()), np.deg2rad(table["longitude"].to_numpy())
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    t0 = pd.to_datetime(f["timestamp"]).reset_index(drop=True)
    out = table.copy()
    out["d_home_km"] = 2 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    out["trip_day"] = (pd.to_datetime(table["time_start"]).reset_index(drop=True) - t0).dt.total_seconds().to_numpy() \
        / 86400
    out["trip_year"] = t0.dt.year.to_numpy()
    return out


def annotate(table, provider, channels=None, time_col="time"):
    """Add end-point environmental features from ``provider.sample(lat, lon, time, channels)`` (dict of arrays)."""
    vals = provider.sample(table["latitude"].to_numpy(), table["longitude"].to_numpy(),
                           pd.to_datetime(table[time_col]).to_numpy(), channels)
    out = table.copy()
    for k, v in vals.items():
        out[k] = v
    return out
