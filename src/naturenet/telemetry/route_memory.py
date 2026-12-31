"""
Do land migrants reuse their own route and dates, and do they keep to a line? (plan 23)

    python -m naturenet.telemetry.route_memory known   -y <config>     # simulated animals with known rules (gate)
    python -m naturenet.telemetry.route_memory route   -y <config>     # also: line, dates
    python -m naturenet.telemetry.route_memory summary -y <config>

The land version of telemetry.course_correction (seals), on the daily positions and dates of telemetry.migration_timing. Trips are the
days between departure and arrival, in two views of the dates that are kept apart: from distance and from elevation.

route   course = goal + w (own route of an earlier year - goal). w 0: straight for the goal, 1: along the route. The goal is where the
        earlier trip ended, so nothing of the present year is used; the course is taken a day after the position. Compared with routes of
        OTHER animals between the same ranges, their ends moved onto its own (a corridor of the terrain or the herd is not memory), and
        with the own route mirrored about its straight line (same length and bends, wrong side). ``route_distance``: is it closer to
        its own earlier route than to those of others? Easier to see, but says only where it went, not how it steers.
line    Seals were pushed aside by currents; nothing pushes a caribou, so re-aiming cannot be tested here: aiming at the end from
        wherever it is and wandering to a known end leave the same tracks. What can be tested: is it closer to the straight line than its
        own daily moves in another order (same start, end and distances)? Ratio below 1: keeps to a line. About 1: aims or wanders.
        Above 1: the same side for days, as along terrain or a bent route. In blocks of days too, as moves of neighbouring days resemble
        each other. ``aim``: error of the course to the end by distance from it, against the same reordered moves.
dates   Does the own date of an earlier year predict this year's beyond the calendar (the mean of the herd)? Slope on the own earlier date
        (1 = its own habit, 0 = the calendar only), error in days on animals left out, and earlier dates swapped between animals.

``known`` runs the tests on as many simulated animals as the data have and writes how often a real rule is found and an absent one is
seen. With few animals "not found" is no evidence of absence; the summary says so. A lasting preference for a place looks like memory.

Config::

    migration_dir: .../migration
    species: canada_caribou
    out_dir: .../migration/route_memory
    views: [distance, elevation]
    trip: {pad_days: 2, min_days: 5, max_days: 120, min_km: 15, max_gap_days: 2}
    route: {ahead_km: 8, smooth_km: 10, max_off_km: 25, min_goal_km: 5, min_move_km: 1, match_km: 25, min_others: 3, n_other: 500, max_ratio: 0.7, min_animals: 10}
    line: {blocks: [1, 3], n_orders: 300, rings_km: [5, 15, 30, 60, 120]}
    dates: {min_animals: 10, n_permutations: 2000}
    known: {n_runs: 40, n_animals: 16, max_false: 0.1, min_power: 0.6}
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from .course_correction import along_route
from .daily_light import _km, draws
from .migration_timing import KM, animal_boot, design, loao
from .navigation import Within, bearing, chance, row, turn
from .provenance import code_versions, now_utc
from .rhythms import bh

TESTS = ("route", "line", "dates")
SEASONS = {"spring": ("spring_departure", "spring_arrival"), "autumn": ("autumn_departure", "autumn_arrival")}
PRE = {"distance": "", "elevation": "elev_"}


# --- trips -------------------------------------------------------------------------------------------------------------------------

def load(cfg):
    d = os.path.join(cfg["migration_dir"], cfg["species"])
    out = []
    for f in ("daily.parquet", "segments.parquet"):
        p = os.path.join(d, f)
        if not os.path.exists(p):
            raise SystemExit(f"STOP: {p} missing; run plan 19 first")
        t = pd.read_parquet(p)
        out.append(t.assign(uid=t["uid"].astype(str), group_id=t["group_id"].astype(str)))
    return out


def trips_of(D, S, season, view, cfg):
    """{(uid, year): (days, lat/lon per day)} of the days between departure and arrival, short gaps filled."""
    o, (a, b), p = cfg["trip"], SEASONS[season], PRE[view]
    if p + a not in S:
        return {}
    at, out = D.groupby(["uid", "year"]).indices, {}
    s = S[(S[p + "status"] == "migrant") & S[p + a].notna() & S[p + b].notna()]
    for u, y, t0, t1 in zip(s["uid"], s["year"], s[p + a], s[p + b]):
        g = D.iloc[at.get((u, y), [])].sort_values("doy")
        g = g[(g["doy"] >= t0 - float(o["pad_days"])) & (g["doy"] <= t1 + float(o["pad_days"]))]
        if len(g) < int(o["min_days"]) or len(g) > int(o["max_days"]) or g["doy"].diff().max() > float(o["max_gap_days"]) + 1:
            continue
        t = np.arange(g["doy"].iloc[0], g["doy"].iloc[-1] + 1)
        x = np.column_stack([np.interp(t, g["doy"], g[c]) for c in ("lat", "lon")])
        if _km(*x[0], *x[-1]) >= float(o["min_km"]):
            out[u, int(y)] = (t, x)
    return out


def dense(x, km=1.0):
    """The same line with a point about every km."""
    s = np.r_[0, np.cumsum(_km(x[:-1, 0], x[:-1, 1], x[1:, 0], x[1:, 1]))]
    k = np.r_[True, np.diff(s) > 0]
    q = np.linspace(0, s[-1], max(int(s[-1] / km), 2) + 1)
    return np.column_stack([np.interp(q, s[k], x[k, i]) for i in (0, 1)])


def smooth(x, km):
    """A route with a point per km averaged over about ``km``, its ends kept: the way, not the wiggles of single days."""
    k = np.arange(len(x))
    w = np.exp(-0.5 * ((k[:, None] - k) / max(km / 2, 1e-6)) ** 2)
    line = x[0] + (x[-1] - x[0]) * (k / k[-1])[:, None]                    # the ends stay where they are
    return line + ((w @ (x - line)) / w.sum(1, keepdims=True)) * np.minimum(1, np.minimum(k, k[::-1]) / max(km, 1))[:, None]


def aligned(x, a, b):
    """Route x turned and stretched so that it starts at a and ends at b: only the way between is compared."""
    f = np.cos(np.radians(a[0]))
    z = (x[:, 1] * f + 1j * x[:, 0])
    s, e = a[1] * f + 1j * a[0], b[1] * f + 1j * b[0]
    q = s + (z - z[0]) * (e - s) / (z[-1] - z[0])
    return np.column_stack([q.imag, q.real / f])


def flat(x, la0):
    return np.column_stack([x[:, 1] * KM * np.cos(np.radians(la0)), x[:, 0] * KM])


def mirrored(x):
    """The route on the other side of the straight line from its start to its end."""
    f = np.array([np.cos(np.radians(x[0, 0])), 1.0])                     # lon, lat
    v = (x[:, ::-1] - x[0, ::-1]) * f
    e = v[-1] / max(np.hypot(*v[-1]), 1e-9)
    m = 2 * (v @ e)[:, None] * e - v
    return (m / f + x[0, ::-1])[:, ::-1]


# --- own earlier route -------------------------------------------------------------------------------------------------------------

def route_test(T, cfg, seed=0, n_other=None):
    """T: {(uid, year): (days, positions)}. Weight of the own earlier route, of others' and of the mirrored one; None when too few."""
    c = cfg["route"]
    R = {k: smooth(dense(v[1]), float(c.get("smooth_km", 10))) for k, v in T.items()}
    use, own, pool = [], {}, {}
    for (u, y) in sorted(T):
        before = [k for k in T if k[0] == u and k[1] < y]
        if not before:
            continue
        b = max(before)
        others = [k for k in T if k[0] != u and _km(*R[k][0], *R[b][0]) < float(c["match_km"]) and _km(*R[k][-1], *R[b][-1]) < float(c["match_km"])]
        if len({k[0] for k in others}) < int(c["min_others"]):
            continue
        use.append((u, y))
        own[u, y], pool[u, y] = b, others
    n = len({k[0] for k in use})
    if n < int(c["min_animals"]):
        return dict(animals=n, trips=len(use))
    P = {k: (T[k][1][:-2], T[k][1][1:-1], T[k][1][2:]) for k in use}       # position, then the course of the day after
    leg = np.concatenate([np.full(len(P[k][0]), i) for i, k in enumerate(use)])
    animal = np.concatenate([np.full(len(P[k][0]), k[0], dtype=object) for k in use])
    A, B, C = (np.concatenate([P[k][i] for k in use]) for i in range(3))
    course, moved = bearing(B[:, 0], B[:, 1], C[:, 0], C[:, 1]), _km(B[:, 0], B[:, 1], C[:, 0], C[:, 1])
    rows = {k: np.flatnonzero(leg == i) for i, k in enumerate(use)}
    mirror = {k: mirrored(R[own[k]]) for k in use}
    other = {k: [aligned(R[j], R[own[k]][0], R[own[k]][-1]) for j in pool[k]] for k in use}

    def measure(route, ci):
        X = np.empty((len(leg), 3))
        far = np.empty(len(leg))
        for k in use:
            i, goal = rows[k], R[own[k]][-1]                              # always its own earlier end: only the way differs
            X[i] = np.column_stack(along_route(A[i], route(k), goal, float(c["ahead_km"])))
            far[i] = _km(A[i, 0], A[i, 1], *goal)
        y, x = turn(course - X[:, 1]), turn(X[:, 0] - X[:, 1])
        ok = (np.abs(y) < 90) & (np.abs(x) < 90) & (X[:, 2] < float(c["max_off_km"])) & (far > float(c["min_goal_km"])) & (moved > float(c["min_move_km"]))
        if ok.sum() < 30:
            return None
        W = Within(y[ok], [], np.ones(ok.sum()), leg[ok], animal[ok], cfg)
        f = W.fit([x[ok]], ci)
        apart = pd.Series(X[:, 2]).groupby(animal).mean().mean()                 # all days of the trip, each animal once
        return ((f[0][0], f[1][0], f[2][0]) if ci else (f[0], np.nan, np.nan)) + (float(apart), int(ok.sum()), W.animals)

    est, mir = measure(lambda k: R[own[k]], True), measure(lambda k: mirror[k], True)
    if est is None:
        return dict(animals=n, trips=len(use))
    rng, null = np.random.default_rng(seed), []
    for _ in range(int(n_other or c["n_other"])):
        m = measure(lambda k: other[k][rng.integers(len(other[k]))], False)
        null.append((np.nan,) * 4 if m is None else m)
    return dict(animals=est[5], trips=len(use), est=est, mirror=mir, null=np.array([(m[0], m[3]) for m in null]))


def route(cfg):
    D, S = load(cfg)
    out = []
    for view in cfg["views"]:
        for season in SEASONS:
            r = route_test(trips_of(D, S, season, view, cfg), cfg, int(cfg.get("seed", 0)))
            name = f"{season}, {view}"
            if "est" not in r:
                print(f"WARNING: route, {name}: {r['animals']} animals with an earlier trip and others between the same ranges; not tested")
                continue
            e, m, z = r["est"], r["mirror"], r["null"]
            out.append(row("route", name, "weight of the own earlier route against the goal", *e[:3], z[:, 0], "share", "1 route, 0 goal", e[4], e[5]))
            if m is not None:
                out.append(row("route_mirror", name, "weight of the own route mirrored (placebo)", *m[:3], [], "share", "about 0 or below", m[4], m[5], primary=False))
            out.append(row("route_distance", name, "distance to the own earlier route", e[3], np.nan, np.nan, z[:, 1], "km", "< others", e[4], e[5]))
    return out


# --- keeping to a line ------------------------------------------------------------------------------------------------------------

def off_line(v):
    """v (..., days, 2) daily moves: root mean square distance from the straight line start to end."""
    x = np.cumsum(v, axis=-2)
    e = x[..., -1, :]
    e = e / np.maximum(np.linalg.norm(e, axis=-1, keepdims=True), 1e-9)
    x = x[..., :-1, :]
    return np.sqrt((((x[..., 0] * e[..., None, 1]) - (x[..., 1] * e[..., None, 0])) ** 2).mean(-1))


def orders(n, block, m, rng):
    """m random orders of n days, moved in blocks."""
    out = np.empty((m, n), int)
    for i in range(m):
        s = int(rng.integers(0, block))
        parts = np.split(np.arange(n), np.arange(s if s else block, n, block))
        out[i] = np.concatenate([parts[j] for j in rng.permutation(len(parts))])
    return out


def aim_error(v):
    """Angle between each daily move and the direction of the end, and the distance to the end (from a day after the position)."""
    x = np.concatenate([np.zeros_like(v[..., :1, :]), np.cumsum(v, axis=-2)], axis=-2)
    to = x[..., -1:, :] - x[..., :-1, :]
    a = np.degrees(np.arctan2(v[..., 1:, 0], v[..., 1:, 1]) - np.arctan2(to[..., :-1, 0], to[..., :-1, 1]))
    return np.abs(turn(a)), np.linalg.norm(to[..., :-1, :], axis=-1)


def line_test(T, cfg, block, seed=0, m=None):
    """Per trip: log of the distance from the line over that of its reordered moves; the share of orders closer to the line."""
    rng, rows = np.random.default_rng(seed), []
    for (u, y), (_, x) in sorted(T.items()):
        v = np.diff(flat(x, x[0, 0]), axis=0)
        if len(v) < 5:
            continue
        z = off_line(v[orders(len(v), block, int(m or cfg["line"]["n_orders"]), rng)])
        rows.append(dict(uid=u, year=y, days=len(v), off_km=float(off_line(v)), off_reordered_km=float(z.mean()),
                         log_ratio=float(np.log(max(off_line(v), 1e-3)) - np.log(np.maximum(z, 1e-3)).mean())))
    return pd.DataFrame(rows)


def over_animals(d, cfg):
    """Mean over animals (each counted once) with its interval."""
    v = d.groupby("uid")["log_ratio"].mean().to_numpy()
    b = draws(len(v), cfg) @ v / len(v)
    return v.mean(), *np.quantile(b, [.025, .975]), len(v)


def line(cfg):
    D, S = load(cfg)
    out, trips = [], []
    for view in cfg["views"]:
        for season in SEASONS:
            T, name = trips_of(D, S, season, view, cfg), f"{season}, {view}"
            if len({k[0] for k in T}) < int(cfg["route"]["min_animals"]):
                print(f"WARNING: line, {name}: {len({k[0] for k in T})} animals; not tested")
                continue
            for b in cfg["line"]["blocks"]:
                d = line_test(T, cfg, int(b), int(cfg.get("seed", 0)))
                trips.append(d.assign(travel=name, block=b))
                e = np.exp(over_animals(d, cfg)[:3])
                out.append(row("line", name, "distance from the straight line over that of its own moves reordered" + (f", blocks of {b} days" if b > 1 else ""), *e, [],
                               "ratio", "< 1 keeps to a line", int(d["days"].sum()), d["uid"].nunique(), primary=b == 1))
            rng, cut = np.random.default_rng(int(cfg.get("seed", 0))), cfg["line"]["rings_km"]
            E = []
            for (u, _), (_, x) in sorted(T.items()):
                v = np.diff(flat(x, x[0, 0]), axis=0)
                a, k = aim_error(v)
                za, zk = aim_error(v[orders(len(v), 1, 50, rng)])
                E += [pd.DataFrame(dict(uid=u, err=a, km=k, real=True)), pd.DataFrame(dict(uid=u, err=za.ravel(), km=zk.ravel(), real=False))]
            E = pd.concat(E, ignore_index=True)
            for r0, r1 in zip(cut[:-1], cut[1:]):
                g = E[(E["km"] >= r0) & (E["km"] < r1)].groupby(["uid", "real"])["err"].mean().unstack()
                g = g.dropna() if g.shape[1] == 2 else g.iloc[:0]
                if len(g) < int(cfg["route"]["min_animals"]):
                    continue
                q = np.quantile(draws(len(g), cfg) @ g[True].to_numpy() / len(g), [.025, .975])
                r = row("aim_ring", name, f"course error {r0:g}-{r1:g} km from the end", g[True].mean(), *q, [], "degrees", "", int(E["real"].sum()), len(g), primary=False)
                r["chance_mean"] = g[False].mean()
                out.append(r)
    if trips:
        pd.concat(trips).to_csv(os.path.join(cfg["out_dir"], "line_trips.csv"), index=False, float_format="%.4f")
    return out


# --- own dates --------------------------------------------------------------------------------------------------------------------

def pairs(S, event, view):
    """The latest year of each animal with a date and the date of its year before that one."""
    c = PRE[view] + event
    if c not in S:
        return pd.DataFrame(columns=["uid", "group_id", "date", "before"])
    s = S[(S[PRE[view] + "status"] == "migrant") & S[c].notna()].sort_values(["uid", "year"])
    g = s.groupby("uid")
    s = s.assign(before=g[c].shift(1), date=s[c])[g.cumcount(ascending=False) == 0]
    s = s[s["before"].notna()].reset_index(drop=True)
    few = s.groupby("group_id")["uid"].transform("size") < 4
    return s.assign(group_id=np.where(few, "others", s["group_id"]))[["uid", "group_id", "year", "date", "before"]]


def date_test(p, cfg, seed=0, n_perm=None):
    g = pd.factorize(p["group_id"])[0]

    def within(v):
        return v - (np.bincount(g, v) / np.bincount(g))[g]

    y, x = within(p["date"].to_numpy(float)), within(p["before"].to_numpy(float))
    slope = (x @ y) / max(x @ x, 1e-9)
    b = animal_boot(p["uid"].to_numpy(), [x * y, x * x], int(cfg.get("n_bootstrap", 1000)), seed)
    ci = np.nanquantile(b[:, 0] / np.maximum(b[:, 1], 1e-9), [.025, .975])
    rng, null = np.random.default_rng(seed), []
    for _ in range(int(n_perm or cfg["dates"]["n_permutations"])):
        o = np.lexsort([rng.random(len(g)), g])                          # swapped within the herd
        z = np.empty(len(g))
        z[np.lexsort([np.arange(len(g)), g])] = x[o]
        null.append((z @ y) / max(z @ z, 1e-9))
    herds, obs, uid = sorted(p["group_id"].unique()), p["date"].to_numpy(float), p["uid"].to_numpy()
    cal, _ = loao(obs, design(p, [], herds), uid)
    own, _ = loao(obs, design(p, ["before"], herds), uid)
    closer = np.abs(obs - cal) - np.abs(obs - own)
    q = np.quantile(draws(len(p), cfg) @ closer / len(p), [.025, .975])
    return dict(slope=slope, ci=ci, null=np.array(null), closer=closer.mean(), closer_ci=q, mae_calendar=float(np.abs(obs - cal).mean()))


def dates(cfg):
    _, S = load(cfg)
    out = []
    for view in cfg["views"]:
        for ev in [e for s in SEASONS.values() for e in s]:
            p, name = pairs(S, ev, view), f"{ev}, {view}"
            if len(p) < int(cfg["dates"]["min_animals"]):
                print(f"WARNING: dates, {name}: {len(p)} animals with an earlier year; not tested")
                continue
            r = date_test(p, cfg, int(cfg.get("seed", 0)))
            out.append(row("dates", name, "days later per day later in its earlier year", r["slope"], *r["ci"], r["null"], "days per day", "1 own habit, 0 calendar", len(p), len(p)))
            q = row("dates_error", name, "days closer than the calendar on animals left out", r["closer"], *r["closer_ci"], [], "days", "> 0", len(p), len(p), primary=False)
            q["calendar_error_days"] = r["mae_calendar"]
            out.append(q)
    return out


# --- simulated animals -------------------------------------------------------------------------------------------------------------

def simulate(rule, n, rng, herd=0):
    """Trips of ``n`` animals in two years, 60 to 100 km over uneven ground. ``own``: each keeps its own bent way; ``corridor``: all share
    one; ``goal``: straight for the end; ``line``: back to the straight line when off it; ``wander``: persistent, ends where it ends."""
    T, la0, shared = {}, 54.0, rng.choice([-1, 1]) * rng.uniform(10, 16)
    for i in range(n):
        L = rng.uniform(60, 100)
        bend = shared if rule == "corridor" else rng.choice([-1, 1]) * rng.uniform(8, 16) if rule == "own" else 0.0
        for y in (2004, 2005):
            x, u, P = np.array([0.0, rng.normal(0, 2)]), rng.normal(0, 25), []
            for _ in range(80):
                P.append(x.copy())
                goal = np.array([L, 0.0]) - x
                if np.hypot(*goal) < 6:
                    break
                th = np.degrees(np.arctan2(goal[1], goal[0]))
                if rule in ("own", "corridor", "line"):
                    a = min(x[0] + 8, L)
                    th = np.degrees(np.arctan2(bend * np.sin(np.pi * a / L) - x[1], a - x[0] + 1e-6))
                elif rule == "wander":
                    th = 0.0
                    if x[0] >= L - 6:
                        break
                u = 0.3 * u + rng.normal(0, 25)
                r = np.radians(th + u)
                x = x + rng.gamma(4, 1.5) * np.array([np.cos(r), np.sin(r)])
            P = np.array(P) + rng.normal(0, 0.2, (len(P), 2))
            T[f"s{i:03d}", y] = (np.arange(len(P)), np.column_stack([la0 + P[:, 1] / KM, -120 + P[:, 0] / (KM * np.cos(np.radians(la0)))]))
    return T


def known(cfg):
    o, rows = cfg["known"], []
    c = {**cfg, "n_bootstrap": 300}
    c["route"] = {**cfg["route"], "min_animals": min(int(cfg["route"]["min_animals"]), int(o["n_animals"]))}
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + 1)
    for k in range(int(o["n_runs"])):
        for rule in ("own", "corridor", "goal", "line", "wander"):
            T = simulate(rule, int(o["n_animals"]), rng)
            r = route_test(T, c, k, n_other=60) if rule in ("own", "corridor", "goal") else {}
            if "est" in r:
                e, z = r["est"], r["null"][:, 0]
                rows.append(dict(test="route", rule=rule, run=k, estimate=e[0], found=found_route(e[0], e[1], np.nanmean(z), chance(e[0], z), r["mirror"])))
                q = r["null"][:, 1]
                rows.append(dict(test="route_distance", rule=rule, run=k, estimate=e[3] / np.nanmean(q), found=closer_route(e[3], np.nanmean(q), chance(e[3], q), c)))
            if rule in ("line", "goal", "wander"):
                v = over_animals(line_test(T, c, 1, k, m=60), c)
                rows.append(dict(test="line", rule=rule, run=k, estimate=np.exp(v[0]), found=v[2] < 0))
        for rule, w in (("habit", 0.7), ("calendar", 0.0)):
            n = int(o["n_animals"])
            h, e = rng.normal(0, 12, n), rng.normal(0, 12 * np.sqrt(1 / 0.7 - 1), (n, 2))
            d = 130 + (h[:, None] + e if w else rng.normal(0, 12 / np.sqrt(0.7), (n, 2)))
            p = pd.DataFrame(dict(uid=[f"s{i}" for i in range(n)], group_id="g", date=d[:, 1], before=d[:, 0]))
            r = date_test(p, c, k, n_perm=200)
            rows.append(dict(test="dates", rule=rule, run=k, estimate=r["slope"], found=bool(r["ci"][0] > 0 and chance(r["slope"], r["null"]) < 0.05)))
    t = pd.DataFrame(rows)
    s = t.groupby(["test", "rule"])["found"].mean()
    v = {}
    for test, yes, no in (("route", "own", ("corridor", "goal")), ("route_distance", "own", ("corridor", "goal")), ("line", "line", ("goal", "wander")), ("dates", "habit", ("calendar",))):
        false = max((float(s.get((test, r), np.nan)) for r in no), default=np.nan)
        power = float(s.get((test, yes), np.nan))
        v[test] = dict(found_when_true=power, found_when_absent=false, trust_found=bool(false <= float(o["max_false"])),
                       trust_absent=bool(power >= float(o["min_power"])), median_estimate=t[t["test"] == test].groupby("rule")["estimate"].median().to_dict())
    print(json.dumps(v, indent=1))
    with open(os.path.join(cfg["out_dir"], "known.json"), "w") as f:
        json.dump(v, f, indent=1)
    return rows


# --- report ----------------------------------------------------------------------------------------------------------------------

def found_route(est, low, others, p, mirror):
    """The own way counts when it bends the course, more than the ways of others, and its mirror image does less."""
    return bool(low > 0 and est > others and p < 0.05 and (mirror is None or mirror[0] < est))


def closer_route(km, others, p, cfg):
    """Clearly closer, not only reliably: routes of others never fit its own ranges exactly, so a small margin means nothing."""
    return bool(km < float(cfg["route"].get("max_ratio", 0.7)) * others and p < 0.05)


def summary(cfg):
    o = cfg["out_dir"]
    T = []
    for k in TESTS:
        p = os.path.join(o, f"{k}.csv")
        if os.path.exists(p):
            T.append(pd.read_csv(p))
        else:
            print(f"WARNING: missing {p}")
    if not T:
        raise SystemExit("STOP: no results yet")
    t = pd.concat(T, ignore_index=True)
    g = {}
    if os.path.exists(os.path.join(o, "known.json")):
        with open(os.path.join(o, "known.json")) as f:
            g = json.load(f)
    else:
        print("WARNING: no known.json; results are listed but not read")
    m = (t["primary"].astype(str) == "True") & t["p_chance"].notna()
    t["p_corrected"] = np.nan
    if m.any():
        t.loc[m, "p_corrected"] = bh(t.loc[m, "p_chance"])
    v = []
    for _, r in t[t["primary"].astype(str) == "True"].iterrows():
        k, q = r["test"], g.get(r["test"], {})
        if k == "route":
            z = t[(t["test"] == "route_mirror") & (t["travel"] == r["travel"])]
            yes = found_route(r["estimate"], r["low"], r["chance_mean"], r["p_corrected"], (z["estimate"].iloc[0],) if len(z) else None)
            says = "follows its own earlier route" if yes else "a shared corridor, not shown to be its own route" if r["low"] > 0 and r["chance_mean"] > 0.5 * r["estimate"] else ""
        elif k == "route_distance":
            yes = closer_route(r["estimate"], r["chance_mean"], r["p_corrected"], cfg)
            says = "passes closer to its own earlier route than to those of others" if yes else ""
        elif k == "line":
            yes = r["high"] < 1
            says = "keeps to a line" if yes else "stays on one side for days (terrain, a bent route or persistence)" if r["low"] > 1 else "aims at the end or wanders there: the same tracks"
        else:
            yes = r["low"] > 0 and r["p_corrected"] < 0.05
            says = "has its own dates" if yes else ""
        if not q:
            says = "not read: no known.json"
        elif yes and not q["trust_found"]:
            says = f"not read: simulated animals without the rule show it too ({q['found_when_absent']:.0%})"
        elif not says:
            says = "no sign of it" if q["trust_absent"] else f"undecided: with this many animals it is found in {q['found_when_true']:.0%} of simulations"
        v.append(dict(test=k, travel=r["travel"], reading=says, estimate=r["estimate"], ci95=[r["low"], r["high"]], others=r["chance_mean"], p_corrected=r["p_corrected"],
                      animals=int(r["animals"])))
    t.to_csv(os.path.join(o, "route_memory_results.csv"), index=False, float_format="%.5f")
    v = json.loads(pd.DataFrame(v).to_json(orient="records"))
    print(pd.DataFrame(v).round(3).to_string(index=False))
    with open(os.path.join(o, "route_memory_summary.json"), "w") as f:
        json.dump(dict(readings=v, known=g, created=now_utc(), code_versions=code_versions()), f, indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["known", *TESTS, "summary"])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    if a.step == "summary":
        return summary(cfg)
    out = os.path.join(cfg["out_dir"], f"{a.step}.csv")
    if os.path.exists(out) and not a.force:
        print(f"{out} exists")
        return None
    rows = dict(known=known, route=route, line=line, dates=dates)[a.step](cfg)
    t = pd.DataFrame(rows or [], columns=None if rows else ["test", "travel", "quantity", "estimate", "low", "high", "unit", "if_used", "chance_mean", "p_chance",
                                                          "steps", "animals", "primary"])
    if not rows:
        print(f"WARNING: {a.step}: too few animals for any test; an empty table is written")
    t.to_csv(out + ".tmp", index=False, float_format="%.6f")
    os.replace(out + ".tmp", out)
    if a.step != "known" and rows:
        print(t.round(3).to_string(index=False))
    return None


if __name__ == "__main__":
    main()
