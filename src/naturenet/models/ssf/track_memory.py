"""
What an animal may remember, split by age, beside ring choice tables (plan 23): own places of the last weeks, of earlier years at
the same time of year and at other times, regularly used sites, and controls for the memory of recent conditions.

    python -m naturenet.models.ssf.track_memory -y <config> [--only canada_wolves] [--force]

Writes ``layers_memory.parquet`` (keys stratum_id, alt_id) and ``.json`` beside each table in ``manifests``; map_swirl reads it with
``own_join``. The choice tables are not changed. ``fam_`` of choice_features counts every own fix older than a week; here it is split.

Places. ``_n`` = log1p(fixes within ``radius_km`` of the cell), ``_d`` = log(km to the nearest + 0.1); 0 in every cell of a step
without such fixes, so nothing is learned from it::

    tm_rec_n, _d    own fixes ``recent_days`` old (default 7 to 60 days)
    tm_yr_n, _d     own fixes at least ``year_days`` old, within ``season_window`` days of the same day of the year
    tm_off_n, _d    own fixes older than the recent ones, from other times of the year (known range, but not that of this season)
    tm_oth_n, _d    the same as tm_yr of all OTHER animals together: a corridor everyone uses is not memory
    tm_site_d       log km to the nearest regularly used site (``min_visits`` own visits at least ``gap_h`` apart in the last
                    ``window_days``, on squares of ``cell_km``) other than the one it is at (``at_km``)
    tm_xsite_d      the same sites moved ``moved_km`` north (placebo)
    tm_since        log1p hours since it was last at such a site (the same for every cell; for products with tm_site_d)
    tm_has_yr, tm_has_site, tm_has_month    1 where the step has them: questions can be read on those steps only

Conditions (channels of the scenes), controls for the ``mf_`` memory of step_views::

    mo_<c>          -(value in the cell - m)^2, m = decayed mean of <c> along its own track as it was ``month_days`` earlier
    mi_<c>          the same with m = mean of <c> over its whole track so far (``min_history_days``): its usual conditions
    ay_<c>          value in the cell on this date averaged over all OTHER years: the usual season of the place. Years after the step
                    are used too; it describes the place, not a forecast

If closeness to the last days' conditions is memory of them, it has to beat closeness to the conditions of a month ago and to its usual
ones. Everything but ay_ uses only what was known before the step.

Config::

    manifests: [...]
    environment: {scene_index_csv: ..., env_meta_json: ..., max_age_days: 32}
    memory:
      tracks: {canada_wolves: .../canada_wolves_movement_2h.csv, canada_caribou: ...}
      radius_km: 1.0
      recent_days: [7, 60]
      year_days: 300
      season_window: 30
      sites: {cell_km: 0.5, window_days: 90, min_visits: 3, gap_h: 24, at_km: 1.0, moved_km: 11.1}
      conditions: {columns: [ndvi, snow, elevation, lc_forest], half_life_h: 48, month_days: 30, max_gap_days: 3, min_history_days: 30}
      average_year: {columns: [ndvi, snow]}
"""
from __future__ import annotations

import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd
import yaml

from naturenet.models.ssf.step_views import COLS, KM, Window, by_scene, rowcol

DAY = np.timedelta64(86400, "s")


def naive(x):
    return pd.DatetimeIndex(pd.to_datetime(x, utc=True)).tz_convert(None).to_numpy("datetime64[ns]")


def apart(a, b):
    """Days between two days of the year, around the year."""
    d = np.abs(np.asarray(a, float) - b) % 365.25
    return np.minimum(d, 365.25 - d)


def days(n):
    return np.timedelta64(int(round(float(n) * 86400)), "s")


class Tracks:
    """Fixes of all animals of one species: km from a common origin, time order within each animal."""

    def __init__(self, path, la0):
        d = pd.read_csv(path, usecols=lambda c: c in ("uid", "timestamp", "latitude", "longitude"))
        d = d.assign(uid=d["uid"].astype(str), t=naive(d["timestamp"])).dropna(subset=["latitude", "longitude"])
        d = d.sort_values(["uid", "t"], kind="stable").drop_duplicates(["uid", "t"]).reset_index(drop=True)
        self.la0 = float(la0)                                            # of the map: later fixes must not move the squares of sites
        self.xy = self.km(d["latitude"].to_numpy(float), d["longitude"].to_numpy(float))
        self.t, self.doy, self.d = d["t"].to_numpy("datetime64[ns]"), d["t"].dt.day_of_year.to_numpy(float), d
        self.at = {u: np.arange(k.min(), k.max() + 1) for u, k in d.groupby("uid").indices.items()}

    def km(self, la, lo):
        return np.column_stack([np.asarray(lo, float) * KM * np.cos(np.deg2rad(self.la0)), np.asarray(la, float) * KM])


def near(p, q, radius):
    """(log1p fixes q within the radius, log km to the nearest) for each point p; zeros when there are none."""
    if not len(q):
        return np.zeros(len(p)), np.zeros(len(p))
    d = np.hypot(p[:, None, 0] - q[None, :, 0], p[:, None, 1] - q[None, :, 1])
    return np.log1p((d <= radius).sum(1)), np.log(d.min(1) + 0.1)


def steps_of(t):
    """Per step: rows, uid, start time; a step's rows need not be next to each other."""
    k = t.groupby("stratum_id", sort=False).indices
    f = t.groupby("stratum_id", sort=False).head(1)
    return [(k[s], u, w) for s, u, w in zip(f["stratum_id"], f["uid"].astype(str), f["time_start"].to_numpy("datetime64[ns]"))]


# --- places ------------------------------------------------------------------------------------------------------------------------

def sites_of(xy, t, o):
    """Centres (km) of the squares visited at least ``min_visits`` times, visits at least ``gap_h`` apart."""
    if not len(t):
        return np.zeros((0, 2))
    s = float(o.get("cell_km", 0.5))
    c = np.floor(xy / s).astype(np.int64)
    d = pd.DataFrame(dict(x=c[:, 0], y=c[:, 1], t=t)).sort_values(["x", "y", "t"], kind="stable")
    g = d.groupby(["x", "y"])["t"]
    d["new"] = g.diff().isna() | (g.diff() >= pd.Timedelta(hours=float(o.get("gap_h", 24))))
    v = d.groupby(["x", "y"])["new"].sum()
    v = v[v >= int(o.get("min_visits", 3))]
    return (np.array(v.index.tolist(), float).reshape(-1, 2) + 0.5) * s


def places(t, tr, m, out):
    n = len(t)
    for c in ("rec_n", "rec_d", "yr_n", "yr_d", "off_n", "off_d", "oth_n", "oth_d", "site_d", "xsite_d", "since", "has_yr", "has_site"):
        out[f"tm_{c}"] = np.zeros(n, np.float32)
    R, (r0, r1), Y, S = float(m.get("radius_km", 1)), m.get("recent_days", [7, 60]), days(m.get("year_days", 300)), float(m.get("season_window", 30))
    o = dict(m.get("sites") or {})
    at, win, gap = float(o.get("at_km", 1)), days(o.get("window_days", 90)), days(float(o.get("gap_h", 24)) / 24)
    P = tr.km(t["_lat"], t["_lon"])
    A = tr.km(t["lat_start"], t["lon_start"])
    found = {}
    for k, u, w in steps_of(t):
        i = tr.at.get(u)
        if i is None:
            continue
        ft, xy, dy = tr.t[i], tr.xy[i], float(pd.Timestamp(w).day_of_year)
        rec = (ft <= w - days(r0)) & (ft > w - days(r1))
        old = ft <= w - Y
        same = apart(tr.doy[i], dy) <= S
        for name, q in (("rec", rec), ("yr", old & same), ("off", (ft <= w - days(r1)) & ~same)):
            out[f"tm_{name}_n"][k], out[f"tm_{name}_d"][k] = near(P[k], xy[q], R)
        out["tm_has_yr"][k] = float((old & same).any())
        day = (u, str(w.astype("datetime64[D]")))
        if day not in found:                                             # sites as known at the start of the day
            d0 = w.astype("datetime64[D]").astype("datetime64[ns]")
            q = (ft <= d0 - gap) & (ft > d0 - win)
            found[day] = sites_of(xy[q], ft[q], o)
        s = found[day]
        if not len(s):
            continue
        past = (ft <= w) & (ft > w - win)
        close = (np.hypot(xy[past][:, None, 0] - s[None, :, 0], xy[past][:, None, 1] - s[None, :, 1]) <= at).any(1)
        if close.any():
            out["tm_since"][k] = np.log1p((w - ft[past][close].max()) / np.timedelta64(3600, "s"))
        s = s[np.hypot(*(s - A[k[0]]).T) > at]
        if len(s):
            out["tm_has_site"][k] = 1
            out["tm_site_d"][k] = near(P[k], s, R)[1]
            out["tm_xsite_d"][k] = near(P[k], s + [0, float(o.get("moved_km", 11.1))], R)[1]
    others(t, tr, P, R, Y, S, out)


def others(t, tr, P, R, Y, S, out):
    """Earlier years of all other animals, one tree per animal and month of the steps."""
    from scipy.spatial import cKDTree
    d = pd.DataFrame(dict(u=tr.d["uid"], x=np.floor(tr.xy[:, 0] / 0.25), y=np.floor(tr.xy[:, 1] / 0.25), day=tr.t.astype("datetime64[D]")))
    one = ~d.duplicated().to_numpy()                                     # one fix per animal, square of 250 m and day
    U, X, T, D = d["u"].to_numpy()[one], tr.xy[one], tr.t[one], tr.doy[one]
    month = pd.DatetimeIndex(t["time_start"]).to_period("M")
    for (u, mo), k in t.groupby([t["uid"].astype(str).to_numpy(), month]).indices.items():
        a = mo.start_time.to_datetime64()
        q = (U != u) & (T <= a - Y) & (apart(D, float(mo.start_time.day_of_year + 14)) <= S + 15)
        if q.any():
            tree = cKDTree(X[q])
            out["tm_oth_n"][k] = np.log1p(tree.query_ball_point(P[k], R, return_length=True))
            out["tm_oth_d"][k] = np.log(tree.query(P[k])[0] + 0.1)


# --- conditions --------------------------------------------------------------------------------------------------------------------

def usable(cs, st, what, static=True):
    lost = [c for c in cs if c not in st.channels or (not static and c in st.static)]
    if lost:
        print(f"WARNING: {what}: not in the scenes or without a season, left out: {lost}")
    return [c for c in cs if c not in lost]


def conditions(t, tr, st, W, o, out):
    cols = usable(o.get("columns") or [], st, "conditions")
    if not cols:
        return
    n, hl, lag = len(t), float(o.get("half_life_h", 48)), days(o.get("month_days", 30))
    gap, hist = days(o.get("max_gap_days", 3)), days(o.get("min_history_days", 30))
    here = np.flatnonzero(tr.d["uid"].isin(set(t["uid"].astype(str))))
    r, c = rowcol(st, tr.d["latitude"].to_numpy()[here], tr.d["longitude"].to_numpy()[here])
    pick, _ = st.scene_for(tr.t[here])
    seen = {k: np.full(len(tr.t), np.nan) for k in cols}
    cell = {k: np.full(n, np.nan, np.float32) for k in cols}
    now, _ = st.scene_for(t["time_start"].to_numpy("datetime64[ns]"))
    for j, k in by_scene(pick).items():
        for ch in cols:
            seen[ch][here[k]] = W.at(W.read(j, ch), r[k], c[k])
    for j, k in by_scene(now).items():
        for ch in cols:
            cell[ch][k] = W.at(W.read(j, ch), t["row"].to_numpy()[k], t["col"].to_numpy()[k])
    recent, usual = {k: np.full(n, np.nan) for k in cols}, {k: np.full(n, np.nan) for k in cols}
    S = steps_of(t)
    for u in sorted({s[1] for s in S} & set(tr.at)):
        i, mine = tr.at[u], [s for s in S if s[1] == u]
        ft = tr.t[i]
        w = np.array([s[2] for s in mine])
        dt = np.r_[0.0, np.diff(ft) / np.timedelta64(3600, "s")]
        a = np.searchsorted(ft, w - lag, side="right") - 1               # last fix known a month before
        ok_a = (a >= 0) & (w - lag - ft[np.maximum(a, 0)] <= gap)
        b = np.searchsorted(ft, w - 7 * DAY, side="right") - 1
        ok_b = (b >= 0) & (w - 7 * DAY - ft[0] >= hist)
        for ch in cols:
            x = seen[ch][i]
            f = np.isfinite(x)
            m, num, den = np.full(len(x), np.nan), 0.0, 0.0
            for q in range(len(x)):
                z = 0.5 ** (dt[q] / hl)
                num, den = num * z + (x[q] if f[q] else 0.0), den * z + float(f[q])
                m[q] = num / den if den > 1e-6 else np.nan
            mean = np.cumsum(np.where(f, x, 0)) / np.maximum(np.cumsum(f), 1)
            for q, (k, _, _) in enumerate(mine):
                recent[ch][k] = m[a[q]] if ok_a[q] else np.nan
                usual[ch][k] = mean[b[q]] if ok_b[q] else np.nan
    for ch in cols:
        out[f"mo_{ch}"], out[f"mi_{ch}"] = -(cell[ch] - recent[ch]) ** 2, -(cell[ch] - usual[ch]) ** 2
    out["tm_has_month"] = np.isfinite(np.stack([recent[c] + usual[c] for c in cols])).all(0).astype(np.float32)


def average_year(t, st, W, o, out):
    cols = usable(o.get("columns") or [], st, "average_year", static=False)
    if not cols:
        return {}
    time = pd.DatetimeIndex(t["time_start"])
    s, k = {c: np.zeros(len(t)) for c in cols}, {c: np.zeros(len(t)) for c in cols}
    for y in sorted(set(pd.DatetimeIndex(st.dates).year)):
        pick, _ = st.scene_for(shift_year(time, y))
        pick = np.where(time.year == y, -1, pick)
        for j, i in by_scene(pick).items():
            for c in cols:
                v = W.at(W.read(j, c), t["row"].to_numpy()[i], t["col"].to_numpy()[i])
                f = np.isfinite(v)
                s[c][i[f]] += v[f]
                k[c][i[f]] += 1
    for c in cols:
        out[f"ay_{c}"] = np.where(k[c] > 0, s[c] / np.maximum(k[c], 1), np.nan)
    return dict(average_year_median_years={c: float(np.median(k[c])) for c in cols})


def shift_year(time, y):
    """The same dates in year y (29 February becomes 28 February)."""
    u, inv = np.unique(time.to_numpy("datetime64[D]"), return_inverse=True)
    v = pd.DatetimeIndex([pd.Timestamp(d) + pd.DateOffset(year=int(y)) for d in u]).to_numpy("datetime64[ns]")
    return v[inv]


# --- tables ------------------------------------------------------------------------------------------------------------------------

def run(cfg, only=(), force=False):
    from naturenet.environment.scene_stack import SceneStack
    from naturenet.models.ssf.layer_features import store
    env, m = cfg["environment"], cfg["memory"]
    for p in (env["scene_index_csv"], env["env_meta_json"]):
        if not os.path.exists(p):
            raise SystemExit(f"STOP: {p} missing; build the scenes first (plan 12)")
    st = SceneStack(env["scene_index_csv"], env["env_meta_json"], mode="past_only", max_age_days=env.get("max_age_days", 32))
    n, seen = 0, {}
    for mp in cfg["manifests"]:
        if only and not any(o in mp for o in only):
            continue
        folder = os.path.dirname(mp)
        name = os.path.basename(folder)
        if not os.path.exists(mp):
            print(f"WARNING: no choice table {mp}; skipped")
            continue
        out_p = os.path.join(folder, "layers_memory.parquet")
        if os.path.exists(out_p) and not force:
            print(f"{name}: memory done; kept")
            n += 1
            continue
        sp = next((s for s in m["tracks"] if s in name), None)
        if sp is None or not os.path.exists(m["tracks"][sp]):
            print(f"WARNING: {name}: no tracks {m['tracks'].get(sp)}; skipped")
            continue
        tr = seen[sp] = seen.get(sp) or Tracks(m["tracks"][sp], (st.lat_max + st.lat_min) / 2)
        with open(mp) as f:
            t = pd.read_parquet(json.load(f)["choices"], columns=COLS).reset_index(drop=True)
        t["time_start"] = naive(t["time_start"])
        ok = ((t["row"] >= 0) & (t["col"] >= 0)).to_numpy()
        t["_lat"], t["_lon"] = st.lat_max - (t["row"] + 0.5) * st.res, st.lon_min + (t["col"] + 0.5) * st.res
        mine = tr.d["uid"].isin(set(t["uid"].astype(str)))
        r, c = rowcol(st, tr.d.loc[mine, "latitude"].to_numpy(), tr.d.loc[mine, "longitude"].to_numpy())
        rr, cc = np.r_[t["row"][ok].to_numpy(), r[r >= 0]], np.r_[t["col"][ok].to_numpy(), c[c >= 0]]
        W = Window(st, rr.min(), rr.max(), cc.min(), cc.max())
        print(f"{name}: {len(t)} rows, {t['stratum_id'].nunique()} steps, {t['uid'].nunique()} animals", flush=True)
        new = {}
        places(t, tr, m, new)
        conditions(t, tr, st, W, dict(m.get("conditions") or {}), new)
        info = average_year(t, st, W, dict(m.get("average_year") or {}), new)
        new = {c: np.where(ok | c.startswith(("tm_has", "tm_since")), v, np.nan).astype(np.float32) for c, v in new.items()}
        first = ~t.duplicated("stratum_id").to_numpy()
        has = {c: dict(share_of_steps=float(new[c][first].mean()), animals=int(t.loc[first & (new[c] > 0), "uid"].nunique())) for c in new if "_has_" in c}
        miss = {c: round(float(np.isnan(v).mean()), 4) for c, v in new.items()}
        store(pd.concat([t[["stratum_id", "alt_id"]], pd.DataFrame(new)], axis=1), out_p,
              dict(info, n_steps=int(first.sum()), steps_with=has, missing_share=miss, config=m,
                   future_information="ay_ averages all other years, later ones too; everything else is known before the step"))
        print(f"{name}: steps with {json.dumps(has)}")
        n += 1
    if not n:
        raise SystemExit("STOP: no choice table with tracks found; run plans 14 and 16 first")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--only", action="append", default=[], help="only manifests whose path contains this")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        run(cfg, a.only, a.force)


if __name__ == "__main__":
    main()
