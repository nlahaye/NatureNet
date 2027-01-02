"""
How do animals leave? Terms of the first days of a trip for the models on map cells (destination_reward), and their reading.

    python -m naturenet.models.irl.departure summary -y departure.yaml      # after destination_reward fit and simulate

Terms (named in ``terms`` of a model; weights by window of ``departure.days`` and by trip type where given):

  depart:heading   distance made good to the north and to the east of home: one compass course shared by all animals
  depart:coast     distance made good along the coast (order of ``departure.coast``) and away from it: the coast is followed
                   Both have two numbers per window and trip type, so neither is favoured by its size.
  depart:offshore  only the distance made good away from the coast: get to the open ocean first, whatever the direction along it
  start_own        - log km to where the animal went in the first days of its EARLIER trips of the same type
  goal_own         - distance (1000 km) to the farthest point of those trips: does it aim at where it went before?
  start_other, goal_other   the same from as many trips of other animals (same type and colony, same year where three animals
                   have one): what a shared corridor or a shared goal explains is not memory
  Fronts of the long-term average are a view (cell_views: ``average``, ``until_day``).

Both maps are potentials: within one choice only differences between cells count, so the weight acts on the displacement of the
step. They end with the last window; later steps are untouched except through the other weights fitted with them. Only trips of
the training set serve as earlier trips, and only trips that began before the one that is scored.

Config (destination yaml)::

    departure:
      days: [6, 12]                  # ends of the windows; a step belongs to the window of the middle of its day bin
      coast: [[lat, lon], ...]       # outer coast in the order of the outbound trip
      reference: {animal: swirl, repeat: swirl}
      read: {animal: [[model, reference], ...], repeat: [...]}
      min_share: 0.25                # of the miss of the first window that must go
      types: {"0": short, "1": long}
      colonies: {mexico: {lat: [0, 31]}}   # for terms like depart:coast@mexico: what these colonies do differently

summary writes, with intervals over animals:
  departure_steps.csv    by window, trip type and colony: course seen and expected, miss = length of the mean difference between the
                         expected and the observed move (km per step), miss and score against the reference
  departure_trips.csv    simulated trips by trip type: latitude error and distance (energy score) against the reference
  departure_summary.json per comparison: first_days (miss down by min_share, interval above 0), score (better in the first window),
                         later (no loss beyond min_gain afterwards), short_trips (closer at ``check_day``, latitude error not larger)
The mean miss is easy to remove for a term that may set the mean course; the score of the first window and the simulated trips
show whether single animals are described better. Two terms whose difference includes 0 are not told apart, which
is expected where the coast is straight.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

KM = 111.195
TERMS = ("depart:heading", "depart:coast", "depart:offshore")
OWN = ("start_own", "start_other", "goal_own", "goal_other")


def xyz(la, lo):
    a, b = np.radians(np.asarray(la, float)), np.radians(np.asarray(lo, float))
    return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1)


def km_chord(c):
    return 2 * 6371.0 * np.arcsin(np.clip(np.asarray(c) / 2, 0, 1))


def windows(c):
    d = [float(x) for x in (c.get("departure") or {}).get("days", [6, 12])]
    return list(zip([0.0] + d[:-1], d))


def coast_coordinates(lat, lon, line, every=5.0):
    """km along the coast line (from its first point) and km away from it, for every position."""
    p = xyz(*np.asarray(line, float).T)
    d = km_chord(np.linalg.norm(np.diff(p, axis=0), axis=1))
    pts, at, s0 = [], [], 0.0
    for a, b, k in zip(p[:-1], p[1:], d):
        t = np.linspace(0, 1, max(int(np.ceil(k / every)), 1) + 1)[:, None]
        q = a + t * (b - a)
        pts.append(q / np.linalg.norm(q, axis=1, keepdims=True))
        at.append(s0 + t[:, 0] * k)
        s0 += k
    r, i = cKDTree(np.vstack(pts)).query(xyz(lat, lon))
    return np.concatenate(at)[i], km_chord(r)


def maps(P, term):
    """(groups, bins, W, F) and names: one or two distances (100 km) per window and trip type."""
    c, k = P.c, P.keys
    term, _, only = term.partition("@")                          # @<name of departure.colonies>: these colonies only, both trip types
    here = np.ones(len(k), bool)
    if only:
        r = ((c.get("departure") or {}).get("colonies") or {}).get(only)
        if not r:
            raise SystemExit(f"STOP: {term}@{only} needs departure.colonies.{only}: {{lat: [from, to]}}")
        here = k["la"].between(*r["lat"]).to_numpy()
        if not here.any():
            print(f"WARNING: no trip starts from {only}; {term}@{only} does nothing")
    la0, lo0 = k["la"].to_numpy(), k["lo"].to_numpy()
    if term == "depart:heading":
        n = (P.lat[None] - la0[:, None]) * KM / 100
        e = (P.lon[None] - lo0[:, None]) * KM * np.cos(np.radians(la0))[:, None] / 100
        v, what = np.stack([n, e], -1), ("north", "east")
    elif term in ("depart:coast", "depart:offshore"):
        line = (c.get("departure") or {}).get("coast")
        if not line:
            raise SystemExit(f"STOP: {term} needs departure.coast, points of the coast line")
        a, o = coast_coordinates(P.lat, P.lon, line)
        v, what = np.broadcast_to(np.stack([a, o], -1)[None] / 100, (len(k), P.W, 2)), ("along", "offshore")
        if term == "depart:offshore":
            v, what = v[..., 1:], what[1:]
    else:
        raise SystemExit(f"STOP: unknown term {term}")
    mid, out, names = (np.arange(P.nb) + 0.5) * P.step, [], []
    for lo, hi in windows(c):
        for t in [None] if only else np.unique(P.pm):
            on = ((mid >= lo) & (mid < hi))[None] & (here if t is None else k["pm"].to_numpy() == t)[:, None]
            out.append((v[:, None] * on[:, :, None, None]).astype(np.float32))
            names += [f"{term}:{w}:day{lo:g}-{hi:g}:" + (only if t is None else f"type{int(t)}") for w in what]
    return np.concatenate(out, 3), names


def earlier(P):
    """uid -> (own earlier training trips of the same type, as many of other animals); only trips that have both."""
    s = P.s[P.s["rep"] == 0]
    t = s.groupby("uid").agg(a=("group_id", "first"), pm=("pm", "first"), y=("trip_year", "first"), t0=("time_start", "min"),
                             h=("home_lat", "first"))
    t["a"], t["h"] = t["a"].astype(str), t["h"].round()
    tr = t[t.index.isin(set(P.s["uid"].iloc[P.tr]))]
    rng, out = np.random.default_rng(int(P.cfg.get("seed", 0)) + 7), {}
    for u, r in t.iterrows():
        q = tr[(tr["pm"] == r["pm"]) & (tr.index != u)]
        mine = q[(q["a"] == r["a"]) & (q["t0"] < r["t0"])]
        theirs, oth = [], q[(q["a"] != r["a"]) & (q["h"] == r["h"])]
        for v in mine.itertuples():
            x = oth[~oth.index.isin(theirs)]
            z = x[x["y"] == v.y]
            x = z if z["a"].nunique() >= 3 else x
            if len(x):
                theirs.append(x.index[rng.integers(len(x))])
        if len(mine) and len(theirs) == len(mine):
            out[u] = (list(mine.index), theirs)
    return out


def personal(P):
    """{term: {uid: (bins, W)}}: 0 after the last window and for animals without an earlier trip."""
    s, end = P.s[P.s["rep"] == 0].sort_values("time_start"), windows(P.c)[-1][1]
    path, far = {}, {}
    for u, g in s.groupby("uid"):
        h = km_chord(np.linalg.norm(xyz(g["lat2"], g["lon2"]) - xyz(g["home_lat"], g["home_lon"]), axis=1))
        i = int(h.argmax())
        far[u] = (g["lat2"].iloc[i], g["lon2"].iloc[i])
        q = g[g["trip_day"] < end]
        if len(q):
            f = np.linspace(0, 1, 7)[:, None]                     # the move between two positions: points every half day or so
            path[u] = ((q["lat"].to_numpy() + f * (q["lat2"] - q["lat"]).to_numpy()).ravel(),
                       (q["lon"].to_numpy() + f * (q["lon2"] - q["lon"]).to_numpy()).ravel())
    on = ((np.arange(P.nb) + 0.5) * P.step < end)[:, None]
    cells, out = xyz(P.lat, P.lon), {x: {} for x in OWN}
    for u, pair in earlier(P).items():
        if not all(any(v in path for v in ref) for ref in pair):
            continue
        for who, ref in zip(("own", "other"), pair):
            pts = np.vstack([xyz(*path[v]) for v in ref if v in path])
            out[f"start_{who}"][u] = (-np.log1p(km_chord(cKDTree(pts).query(cells)[0]))[None] * on).astype(np.float32)
            goal = xyz(*np.array([far[v] for v in ref]).T)
            out[f"goal_{who}"][u] = (-km_chord(cKDTree(goal).query(cells)[0])[None] / 1000 * on).astype(np.float32)
    return out


# ---------------------------------------------------------------- reading
def course(e, n):
    return np.degrees(np.arctan2(e, n)) % 360


def read_steps(b, d, wins, rng, n):
    """Rows for model d against reference b (both indexed by stratum_id), by window, trip type and colony."""
    an = pd.factorize(b["group"])[0]
    W = rng.multinomial(an.max() + 1, np.ones(an.max() + 1) / (an.max() + 1), n).astype(float)
    day, rows = b["trip_day"].to_numpy(), []
    sub = [("all", "all", np.ones(len(b), bool))] + [(t, "all", (b["pm"] == t).to_numpy()) for t in sorted(b["pm"].unique())]
    if "home" in b and b["home"].nunique() > 1:
        sub += [("all", h, (b["home"] == h).to_numpy()) for h in sorted(b["home"].dropna().unique())]
    if "has_earlier" in b and b["has_earlier"].any():
        sub.append(("has earlier trip", "all", b["has_earlier"].to_numpy(bool)))
    for lo, hi in wins:
        for kind, home, on in sub:
            s = on & (day >= lo) & (day < hi)
            if b["group"][s].nunique() < 5:
                continue

            def tot(v):
                return np.bincount(an[s], np.asarray(v, float)[s], minlength=W.shape[1])
            c, nS, eS = tot(np.ones(len(b))), tot(b["north_seen"]), tot(b["east_seen"])
            nm, em, nr, er, dl = tot(d["north_km"]), tot(d["east_km"]), tot(b["north_km"]), tot(b["east_km"]), tot(d["logp"] - b["logp"])

            def miss(w, x, y):
                return np.hypot(w @ (x - nS), w @ (y - eS)) / np.maximum(w @ c, 1e-9)
            one, w = np.ones(len(c)), W[W @ c > 0]
            m, r, less = miss(one, nm, em), miss(one, nr, er), np.quantile(miss(w, nr, er) - miss(w, nm, em), [.025, .975])
            g = np.quantile((w @ dl) / (w @ c), [.025, .975])
            rows.append(dict(window=f"{lo:g}-{hi:g}", trips=kind, home=home, steps=int(c.sum()), animals=int((c > 0).sum()),
                             course_seen=course(eS.sum(), nS.sum()), course_expected=course(em.sum(), nm.sum()),
                             course_reference=course(er.sum(), nr.sum()), miss_km=m, miss_reference_km=r, less_miss_km=r - m,
                             less_low=less[0], less_high=less[1], share_gone=(r - m) / max(r, 1e-9),
                             score_gain=dl.sum() / c.sum(), score_low=g[0], score_high=g[1]))
    return rows


def read_trips(z, m, ref, rng, n):
    a, b = (z[z["model"] == x].set_index(["uid", "day"]) for x in (m, ref))
    i = a.index.intersection(b.index)
    a, b, rows = a.loc[i], b.loc[i], []
    day = i.get_level_values("day").to_numpy()
    sub = [("all", np.ones(len(a), bool))] + [(t, (a["pm"] == t).to_numpy()) for t in sorted(a["pm"].unique())]
    if "has_earlier" in a and a["has_earlier"].any():
        sub.append(("has earlier trip", a["has_earlier"].to_numpy(bool)))
    for kind, on in sub:
        for d in sorted(set(day) - {0}):
            s = on & (day == d)
            g = pd.factorize(a["group"][s])
            if len(g[1]) < 5:
                continue
            W = rng.multinomial(len(g[1]), np.ones(len(g[1])) / len(g[1]), n).astype(float)

            def tot(v):
                return np.bincount(g[0], np.asarray(v, float), minlength=len(g[1]))
            c = tot(np.ones(s.sum()))

            def ci(v):
                return np.quantile((W @ tot(v)) / (W @ c), [.025, .975])
            e, la, lb = (b["energy_km"] - a["energy_km"])[s], a["lat_error"][s], b["lat_error"][s]
            smaller = np.abs(W @ tot(lb) / (W @ c)) - np.abs(W @ tot(la) / (W @ c))
            q, h, k = ci(e), ci(la), np.quantile(smaller, [.025, .975])
            rows.append(dict(day=int(d), trips=kind, n=int(s.sum()), animals=len(g[1]), energy_km=a["energy_km"][s].mean(),
                             closer_km=e.mean(), closer_low=q[0], closer_high=q[1], lat_error=la.mean(), lat_low=h[0], lat_high=h[1],
                             lat_error_reference=lb.mean(), lat_smaller=abs(lb.mean()) - abs(la.mean()), lat_smaller_low=k[0],
                             lat_smaller_high=k[1]))
    return rows


def summary(cfg, suffix=""):
    from . import destination_reward as dr
    c, n = cfg["destination"], int((cfg.get("bootstrap") or {}).get("n", 2000))
    o, least = c.get("departure") or {}, float(cfg.get("min_gain", 1e-3))
    wins = windows(c)
    wins = wins + [(wins[-1][1], np.inf)]
    steps, trips, res, types = [], [], {}, {float(k): v for k, v in (o.get("types") or {"0": "short", "1": "long"}).items()}
    check, share = int(c.get("check_day", 30)), float(o.get("min_share", 0.25))
    for k in c["states"]:
        for split in c["splits"]:
            sp, have, sim = dr.specs(cfg, split, k), {}, []
            nf = int(cfg["splits"][split]["folds"])
            dirs = [dr.model_dir(cfg, k, split, f) for f in range(nf)]
            if not any(os.path.exists(os.path.join(d, m + ".parquet")) for d in dirs for m in sp):
                print(f"{k} states, {split}: not run")
                continue
            for m in sp:
                p = [os.path.join(d, m + ".parquet") for d in dirs]
                if all(os.path.exists(x) for x in p):
                    have[m] = pd.concat([pd.read_parquet(x) for x in p]).set_index("stratum_id").sort_index()
                    have[m]["trip_day"] = (np.floor(have[m]["trip_day"] / (float(cfg["step_h"]) / 24)) + 0.5) * float(cfg["step_h"]) / 24
                else:
                    print(f"WARNING: {k} states, {split}: folds missing for {m}; left out")
            for d in dirs:
                if os.path.exists(x := os.path.join(d, "simulated.parquet")):
                    sim.append(pd.read_parquet(x))
            extra = next((q.reset_index().drop_duplicates("uid").set_index("uid") for q in have.values() if "home" in q), None)
            sim = pd.concat(sim, ignore_index=True) if sim else None
            if extra is not None:                                 # fits copied from earlier runs do not have these columns
                for q in have.values():
                    for x in [x for x in ("home", "has_earlier") if x in extra and x not in q]:
                        q[x] = q["uid"].map(extra[x])
                if sim is not None and "has_earlier" in extra:
                    sim["has_earlier"] = sim["uid"].map(extra["has_earlier"]).fillna(False).astype(bool)
            for m, ref in (o.get("read") or {}).get(split, []):
                if m not in have or ref not in have:
                    continue
                a, b = have[m], have[ref]
                if not a.index.equals(b.index):
                    i = a.index.intersection(b.index)
                    print(f"WARNING: {m} and {ref}: {len(a.index.union(b.index)) - len(i)} steps are not in both")
                    a, b = a.loc[i], b.loc[i]
                rng, key = np.random.default_rng(0), dict(states=k, split=split, model=m, reference=ref)
                r = pd.DataFrame(read_steps(b, a, wins, rng, n))
                r["trips"] = r["trips"].map(lambda x: types.get(x, x))
                steps.append(r.assign(**key))
                f = r[(r["trips"] == "all") & (r["home"] == "all")]
                f, late = f.iloc[0], f.iloc[-1]
                v = dict(first_days=bool(f.less_low > 0 and f.share_gone >= share), share_gone=round(float(f.share_gone), 3),
                         miss_km=round(float(f.miss_km), 1), miss_reference_km=round(float(f.miss_reference_km), 1),
                         score=bool(f.score_low > 0 and f.score_gain >= least), score_gain_first_days=round(float(f.score_gain), 4),
                         later=bool(late.score_low > -least), score_gain_later=round(float(late.score_gain), 4))
                if sim is not None and {m, ref} <= set(sim["model"]):
                    t = pd.DataFrame(read_trips(sim, m, ref, rng, n))
                    t["trips"] = t["trips"].map(lambda x: types.get(x, x))
                    trips.append(t.assign(**key))
                    s = t[(t["day"] == check) & (t["trips"] == types.get(0.0, 0.0))]
                    if len(s):
                        s = s.iloc[0]
                        v.update(short_trips=bool(s.closer_low > 0 and s.lat_smaller >= 0), short_closer_km=round(float(s.closer_km), 1),
                                 short_lat_error=round(float(s.lat_error), 2), short_lat_error_reference=round(float(s.lat_error_reference), 2))
                v["passes"] = bool(v["first_days"] and v["score"] and v["later"] and v.get("short_trips", False))
                res[f"{split}, {k} states: {m} over {ref}"] = v
    if not steps:
        raise SystemExit("STOP: no comparison has both models finished (stage fit)")
    first = ["states", "split", "model", "reference"]
    out = dict(steps=pd.concat(steps, ignore_index=True))
    if trips:
        out["trips"] = pd.concat(trips, ignore_index=True)
    for x, t in out.items():
        t[first + [q for q in t if q not in first]].to_csv(os.path.join(c["out_dir"], f"departure_{x}{suffix}.csv"), index=False, float_format="%.5f")
    p = os.path.join(c["out_dir"], f"departure_summary{suffix}.json")
    with open(p + ".tmp", "w") as f:
        json.dump(dict(results=res, windows=[list(x) for x in windows(c)], min_share=share, min_gain=least, check_day=check,
                       created=dr.now_utc(), code_versions=dr.code_versions()), f, indent=1)
    os.replace(p + ".tmp", p)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(pd.DataFrame(res).T.to_string())


def main(argv=None):
    from . import destination_reward as dr
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["summary"])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args(argv)
    summary(dr.load(a.yaml), a.suffix)


if __name__ == "__main__":
    main()
