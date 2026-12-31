"""
Do travelling animals correct their course, how precisely do they aim, and do they follow their own earlier route?

    python -m naturenet.telemetry.course_correction table   -y course_correction_nes.yaml
    python -m naturenet.telemetry.course_correction gate    -y course_correction_nes.yaml     # simulated animals with known rules
    python -m naturenet.telemetry.course_correction push    -y course_correction_nes.yaml     # also: aim, route
    python -m naturenet.telemetry.course_correction summary -y course_correction_nes.yaml

Follows telemetry.navigation (which cue?) with questions tracks answer better: what does the animal know? Days of fast, fairly straight
travel in unbroken legs; outbound and homeward separated at the farthest point.

push    Ocean currents push the animal sideways. Afterwards, does it aim at home from where it now is (slope 1), keep its heading
        (slope 0), or steer back to its old line (slope above 1)? The offset from the line is predicted from the pushes of the days
        before, so errors of position and the animal's own wandering cannot pass for a correction, and the strength of the current at
        the depth of the animal cancels. The push of the day itself is a control. Within legs, which also removes the fact that only
        animals that got home are seen. Homeward only: the goal of an outbound trip is not known.
        Also: share of the sideways push still in the track after some days (1 drift, 0 compensation), outbound and homeward. Errors
        of the current product lower this share, so it is not a test.
aim     Course error towards home against distance from home, location error taken out: a constant angle (compass) plus a constant
        distance (map). Everything else that bends a track is in it too: read both as upper limits.
route   Animals with an earlier trip: course = goal + w (own earlier route - goal). w 0: straight for the goal, 1: along the route.
        Goal: the colony on the way home, the farthest point of the earlier trip on the way out. Compared with the earlier trips of
        other animals of the same colony and trip type, so a corridor shared by all is not memory. The course is taken a day after the
        position.

Chance checks: pushes swapped between legs, currents of other years, routes of other animals. ``gate`` runs the push test on
simulated animals on the real legs with the real currents. The push result is only read when the gate passes. Near home, re-aiming
and returning to the line nearly coincide; the reading says so when they cannot be told apart.

What this cannot show: how an animal knows where it is; the difference between memory and a lasting personal preference; experience
before the first tag. A track over ground is not a heading.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from .daily_light import _km, draws, hours, solve
from .ingest import read_tracks
from .navigation import STEP, Within, bearing, chance, one_track, read, row, spread, turn
from .provenance import code_versions, now_utc
from .rhythms import bh, load_animals
from .schema import read_manifest_or_warn

R = 6371.0
TESTS = ("push", "aim", "route")
RULES = ("hold", "hold_arrived", "compensate", "reaim", "line")
KEEPS, REAIMS, LINE, PART, LEFT, OPEN = ("keeps its heading", "re-aims at home", "returns toward its old line", "corrects in part",
                                         "pushes leave no offset", "undecided")


# ---------------------------------------------------------------- table of days

def currents(cfg, x, shifts):
    """Eastward and northward push (km per 6 h) for every step, on its own date and on shifted dates (days): {shift: (n, 2)}."""
    try:
        from naturenet.environment.scene_stack import SceneStack
        st = SceneStack(cfg["scene_index_csv"], cfg["env_meta_json"], mode="past_only", max_age_days=1)
    except (OSError, KeyError, ValueError) as e:
        print(f"WARNING: no ocean scenes, the push test cannot run: {e}")
        return {}
    pair = next((p for p in cfg["currents"] if all(c in st.channels for c in p)), None)
    if pair is None:
        print(f"WARNING: none of the currents {cfg['currents']} is in the scenes; the push test cannot run")
        return {}
    out = {}
    for s in [0, *shifts]:
        t = ((x["h"].to_numpy() + 24 * s) * 3600).astype("int64").astype("datetime64[s]")
        v = st.sample(x["lat"].to_numpy(), turn(x["lon"].to_numpy()), t, channels=list(pair))
        out[s] = np.column_stack([np.asarray(v[c], float) * 3.6 * STEP for c in pair])
        print(f"currents {pair}, {s:+d} days: known for {np.isfinite(out[s]).all(1).mean():.0%} of the steps")
    return out


def line_position(la0, lo0, la1, lo1, la, lo):
    """Distance right of the great circle from point 0 to point 1 (km), and the direction of that line beside the animal."""
    d, a = _km(la0, lo0, la, lo) / R, np.radians(bearing(la0, lo0, la, lo) - bearing(la0, lo0, la1, lo1))
    x = np.arcsin(np.sin(d) * np.sin(a))
    s = np.arctan2(np.sin(d) * np.cos(a), np.cos(d))              # along the line
    f, b = np.radians(la0), np.radians(bearing(la0, lo0, la1, lo1))
    q = np.arcsin(np.clip(np.sin(f) * np.cos(s) + np.cos(f) * np.sin(s) * np.cos(b), -1, 1))
    m = np.radians(lo0) + np.arctan2(np.sin(b) * np.sin(s) * np.cos(f), np.cos(s) - np.sin(f) * np.sin(q))
    return x * R, bearing(np.degrees(q), np.degrees(m), la1, lo1)


def sideways(u, v, direction):
    """Part of a displacement to the right of a direction."""
    a = np.radians(direction)
    return u * np.cos(a) - v * np.sin(a)


def make_table(cfg, out):
    man = read_manifest_or_warn(cfg["tracks_manifest"], "course correction")
    if man is None:
        raise SystemExit("STOP: no track manifest (plan 01)")
    an = load_animals(cfg)
    tk = read_tracks(man["tracks"])
    tk = tk[tk["uid"].isin(an.index)]
    P = []
    for u, g in tk.groupby("uid"):
        t, i = np.unique(hours(g["timestamp"]), return_index=True)
        if len(t) < 50:
            continue
        la, lo = g["latitude"].to_numpy(float)[i], np.degrees(np.unwrap(np.radians(g["longitude"].to_numpy(float)[i])))
        x = one_track(u, t, la, lo, (la[0], lo[0]), cfg)
        if x is not None:
            x["home_lat"], x["home_lon"] = la[0], lo[0]
            P.append(x)
    if not P:
        raise SystemExit("STOP: no usable tracks")
    S = pd.concat(P, ignore_index=True).join(an[["group_id", "trip", "year"]], on="uid")
    S["group_id"] = S["group_id"].astype(str)
    S = S.sort_values(["group_id", "uid", "h"]).reset_index(drop=True)
    D = S[S["h"] % 24 == 0].drop(columns=["lat2", "lon2", "km", "course"])
    keep = ["group_id", "uid", "trip", "year", "h", "lat", "lon", "homeward", "home_km", "home_lat", "home_lon"]
    D[D["lat"].notna()][keep].to_parquet(os.path.join(cfg["out_dir"], "daily_tracks.parquet"), index=False, compression="zstd")
    e = S[["uid", "h", "lat", "lon"]].assign(h=S["h"] - 24).rename(columns=dict(lat="lat2", lon="lon2"))
    D = D.merge(e, on=["uid", "h"])
    D["km"], D["course"] = _km(D["lat"], D["lon"], D["lat2"], D["lon2"]), bearing(D["lat"], D["lon"], D["lat2"], D["lon2"])
    ok = D["km"].notna() & (D["straight"] >= float(cfg["min_straight"])) & (D["km_day"] >= float(cfg["min_km_day"])) & (D["km"] > 10)
    print(f"{len(D)} days of {D['uid'].nunique()} trips; {ok.mean():.1%} are travel")
    D = D[ok].sort_values(["group_id", "uid", "h"]).reset_index(drop=True)
    new = (D["uid"] != D["uid"].shift()) | (D["h"] - D["h"].shift() > 24) | (D["homeward"] != D["homeward"].shift())
    D["leg"] = new.cumsum()
    D = D[D.groupby("leg")["h"].transform("size") >= int(cfg["min_leg_days"])].reset_index(drop=True)
    if D["leg"].nunique() < 30:
        raise SystemExit("STOP: fewer than 30 travel legs; lower min_straight, min_km_day or min_leg_days")
    # line of the leg: to the colony on the way home, to the end of the leg on the way out
    g = D.groupby("leg")
    la0, lo0 = g["lat"].transform("first").to_numpy(), g["lon"].transform("first").to_numpy()
    hw = D["homeward"].to_numpy()
    la1 = np.where(hw, D["home_lat"], g["lat2"].transform("last"))
    lo1 = np.where(hw, D["home_lon"], g["lon2"].transform("last"))
    D["x"], D["line"] = line_position(la0, lo0, la1, lo1, D["lat"].to_numpy(), D["lon"].to_numpy())
    D["x2"], _ = line_position(la0, lo0, la1, lo1, D["lat2"].to_numpy(), D["lon2"].to_numpy())
    D["home_dir"] = bearing(D["lat"], D["lon"], D["home_lat"], D["home_lon"])
    # push of each day: its four 6 h steps
    q = D[["uid", "h", "line"]].loc[D.index.repeat(24 // STEP)].reset_index(names="day")
    q["h"] += np.tile(np.arange(0, 24, STEP), len(D))
    q = q.merge(S[["uid", "h", "lat", "lon"]], on=["uid", "h"], how="left")
    known = q["lat"].notna()
    shifts = [round(365.25 * y) for y in cfg.get("wrong_years", [])]
    for s, c in currents(cfg, q[known], shifts).items():
        v = np.full(len(q), np.nan)
        v[known.to_numpy()] = sideways(c[:, 0], c[:, 1], q.loc[known, "line"].to_numpy())
        D[f"push_{s}"] = pd.Series(v).groupby(q["day"].to_numpy()).sum(min_count=24 // STEP).to_numpy()
    n = D.groupby("homeward")["leg"].nunique()
    print(f"legs: {n.get(False, 0)} outbound, {n.get(True, 0)} homeward; {len(D)} days of {D['uid'].nunique()} trips, "
          f"{D['group_id'].nunique()} animals; median sideways push "
          f"{D['push_0'].abs().median() if 'push_0' in D else np.nan:.1f} km per day")
    D.to_parquet(out + ".tmp", index=False, compression="zstd")
    os.replace(out + ".tmp", out)


# ---------------------------------------------------------------- pushes

BOTH = "corrects: re-aims at home or returns toward its old line, which cannot be told apart here"


def past(push, leg):
    """Sum of the pushes of the earlier days of the leg."""
    return pd.Series(push).groupby(leg).cumsum().to_numpy() - push


def push_fit(d, W, boot=True):
    """d: columns y (course - line), h (home direction - line), push, D, leg, animal codes (sorted). Slope of y on h with the past
    pushes as instrument, the reduced form, and how much of a past push is still an offset. Optional other: past pushes of other
    years as an offset, held constant."""
    leg, D = d["leg"], d["D"]
    z = -np.degrees(np.arctan(past(d["push"], leg) / D))
    n = np.bincount(leg)

    def dm(v):
        return v - (np.bincount(leg, v) / n)[leg]

    also = [dm(d["push"])] + ([dm(d["other"])] if "other" in d else [])
    Z, X, y = np.column_stack([dm(z), *also]), np.column_stack([dm(d["h"]), *also]), dm(d["y"])
    e = np.flatnonzero(np.r_[True, d["animal"][1:] != d["animal"][:-1]])
    m = {k: np.add.reduceat(Z[:, :, None] * v[:, None, :], e, axis=0) for k, v in (("ZZ", Z), ("ZX", X))}
    b = np.add.reduceat(Z * y[:, None], e, axis=0)

    def all_(w):                                                  # w: draws x animals
        ZZ, ZX, Zy = (np.tensordot(w, v, 1) for v in (m["ZZ"], m["ZX"], b))
        f, r = solve(ZZ, ZX[..., 0])[..., 0], solve(ZZ, Zy)[..., 0]
        return np.stack([r / np.where(np.abs(f) > 1e-9, f, np.nan), r, f], -1)

    est = all_(np.ones((1, len(e))))[0]
    if not boot:
        return est, None, None
    B = all_(W)
    return est, np.nanquantile(B, .025, 0), np.nanquantile(B, .975, 0)


def label(lo, hi):
    """lo, hi: intervals of (slope, reduced form, remaining offset)."""
    if hi[2] < 0.35:
        return LEFT
    if lo[2] <= 0:
        return OPEN
    if lo[0] > 1:
        return LINE
    if lo[0] > 0:
        return REAIMS if hi[0] >= 1 else PART
    return KEEPS if hi[0] < 0.7 else OPEN


def push_days(cfg, D, col="push_0"):
    """Homeward days far enough from home, as arrays for push_fit; short legs left out."""
    d = D[D["homeward"] & (D["home_km"] >= float(cfg["min_home_km"]))].copy()
    d["push"] = d[col]
    d["y"], d["hd"] = turn(d["course"] - d["line"]), turn(d["home_dir"] - d["line"])
    part = d["push"].isna() | (d["y"].abs() >= 90) | (d["hd"].abs() >= 60)
    d.loc[d["push"].isna(), "push"] = 0.0                         # a missing day adds nothing to the past pushes
    d["bad"] = part
    d = d[d.groupby("leg")["bad"].transform("mean") < 0.2]
    d = d[d.groupby("leg")["h"].transform("size") >= int(cfg["min_leg_days"])]
    return d.reset_index(drop=True)


def arrays(d):
    return dict(y=d["y"].to_numpy(float), h=d["hd"].to_numpy(float), push=d["push"].to_numpy(float), D=d["home_km"].to_numpy(float),
                leg=pd.factorize(d["leg"])[0], animal=pd.factorize(d["group_id"])[0])


def swapped(a, rng):
    """Pushes of another leg, aligned at the end; its own order in time is kept."""
    e = np.flatnonzero(np.r_[True, a["leg"][1:] != a["leg"][:-1], True])
    n, out = np.diff(e), np.empty(len(a["push"]))
    order = np.argsort(-n)
    for j in range(len(n)):
        k = np.searchsorted(-n[order], -n[j], side="right")        # legs at least as long
        o = order[rng.integers(0, max(k, min(20, len(n))))]
        out[e[j]:e[j + 1]] = np.resize(a["push"][e[o]:e[o + 1]][::-1], n[j])[::-1]
    return out


def drift_share(cfg, D, k):
    """Sideways displacement over k days on the push of the same days, within legs."""
    out = []
    for hw, name in ((False, "outbound"), (True, "homeward")):
        d = D[(D["homeward"] == hw) & D["push_0"].notna()]
        if hw:
            d = d[d["home_km"] >= float(cfg["min_home_km"])]
        d = d[d.groupby("leg")["h"].transform("size") >= max(2 * k, int(cfg["min_leg_days"]))].reset_index(drop=True)
        if d["group_id"].nunique() < 20:
            continue
        c = d.groupby("leg")["push_0"].cumsum()
        end = d.groupby("leg")[["x2", "h"]].shift(-(k - 1))
        p = c.groupby(d["leg"]).shift(-(k - 1)) - c + d["push_0"]
        ok = (end["h"] - d["h"] == 24 * (k - 1)).to_numpy()
        q = d[ok]
        W = Within((end["x2"] - d["x"]).to_numpy()[ok], [], np.ones(ok.sum()), q["leg"].to_numpy(), q["group_id"].to_numpy(), cfg)
        est, lo, hi, _ = W.fit([p.to_numpy()[ok]])
        out.append(row("drift", name, f"share of the push still in the track after {k} days", est[0], lo[0], hi[0], [], "share",
                       "1 drift, 0 compensation", int(ok.sum()), W.animals, primary=False))
    return out


def push(cfg):
    D = read(cfg, "days.parquet")
    if "push_0" not in D:
        print("WARNING: no currents in the table; push test skipped")
        return []
    out = []
    for tag, d0 in (("", D), (f", straightness {cfg['stricter_straight']} or more", D[D["straight"] >= float(cfg["stricter_straight"])])):
        d = push_days(cfg, d0)
        if d["group_id"].nunique() < 20:
            print(f"WARNING: push{tag}: fewer than 20 animals")
            continue
        a = arrays(d)
        W = draws(a["animal"].max() + 1, cfg)
        est, lo, hi = push_fit(a, W)
        rng, null = np.random.default_rng(int(cfg.get("seed", 0))), []
        for _ in range(int(cfg["n_permutations"]) if not tag else 0):
            null.append(push_fit({**a, "push": swapped(a, rng)}, None, boot=False)[0][1])
        names = ("slope of the course on the direction of home after a push", "change of course per degree of past push",
                 "share of a past push that is still an offset")
        for j in range(3):
            r = row("push", "homeward", names[j] + tag, est[j], lo[j], hi[j], null if j == 1 else [], "degrees per degree",
                    ("1 re-aims, 0 keeps its heading", "> 0", "")[j], len(d), len(np.unique(a["animal"])), primary=j == 1 and not tag)
            r["legs"], r["reading"] = a["leg"].max() + 1, label(lo, hi) if j == 0 else ""
            out.append(r)
        if tag:
            continue
        for s in [c for c in D if c.startswith("push_") and c != "push_0"]:
            q = push_days(cfg, d0, s)
            if q["group_id"].nunique() < 20:
                print(f"WARNING: too few scenes for {s[5:]} days")
                continue
            b = arrays(q)
            e, l, h = push_fit(b, draws(b["animal"].max() + 1, cfg))
            out.append(row("push_control", "homeward", f"change of course per degree of past push, currents {int(s[5:]):+d} days", e[1], l[1],
                           h[1], [], "degrees per degree", "about 0", len(q), b["animal"].max() + 1, primary=False))
        # the usual currents of the season return every year, so other years may show a real correction too: hold them constant
        years = [c for c in d if c.startswith("push_") and c != "push_0" and d[c].notna().mean() > 0.8]
        if years:
            z = [-np.degrees(np.arctan(past(d[c].fillna(0.0).to_numpy(), a["leg"]) / a["D"])) for c in years]
            e, l, h = push_fit({**a, "other": np.mean(z, 0)}, W)
            out.append(row("push_year", "homeward", "change of course per degree of past push, other years held constant", e[1], l[1], h[1], [],
                           "degrees per degree", "> 0", len(d), len(np.unique(a["animal"])), primary=False))
        else:
            print("WARNING: no currents of other years; the push is not checked against the usual currents of the season")
        # the same line without an instrument, as in telemetry.navigation compass
        V = Within(a["y"], [], np.ones(len(d)), a["leg"], a["animal"], cfg)
        e, l, h, _ = V.fit([a["h"]])
        out.append(row("push_plain", "homeward", "slope of the course on the direction of home, whatever moved the animal", e[0], l[0], h[0], [],
                       "degrees per degree", 1, len(d), V.animals, primary=False))
    for k in cfg["drift_days"]:
        out += drift_share(cfg, D, int(k))
    return out


# ---------------------------------------------------------------- simulated animals

def simulate(rule, a, km, noise, cfg, rng):
    """Animals on the real legs (length, distance from home, speed, currents) that follow a known rule; measured with error."""
    g, sd, phi, pos = cfg["gate"], noise["sd"], noise["phi"], noise["pos_km"]
    e = np.flatnonzero(np.r_[True, a["leg"][1:] != a["leg"][:-1], True])
    n, L, m = np.diff(e), len(e) - 1, int(g["arrival_tries"]) if rule == "hold_arrived" else 1
    T = n.max()
    j = np.minimum(np.arange(T)[None], n[:, None] - 1) + e[:-1, None]
    c = a["push"][j]
    v = np.array([km[s:t].mean() for s, t in zip(e[:-1], e[1:])])[:, None]
    x, D = np.zeros((L, m, T + 1)), np.repeat(a["D"][e[:-1]][:, None, None], m, 1)[..., 0]
    along = np.zeros((L, m, T + 1))
    u = rng.normal(0, sd, (L, m))
    for t in range(T):
        th = np.zeros((L, m))
        if rule == "reaim":
            th = -np.degrees(np.arctan(x[..., t] / np.maximum(D, 50)))
        elif rule == "line":
            th = -np.degrees(np.arctan(x[..., t] / float(g["line_ahead_km"])))
        elif rule == "compensate":
            th = -np.degrees(np.arcsin(np.clip(c[:, [t]] / v, -.9, .9)))
        r = np.radians(th + u)
        x[..., t + 1] = x[..., t] + v * np.sin(r) + c[:, [t]]
        along[..., t + 1] = along[..., t] + v * np.cos(r)
        D = D - v * np.cos(r)
        u = phi * u + rng.normal(0, sd * np.sqrt(1 - phi ** 2), (L, m))
    best = np.abs(np.take_along_axis(x, np.broadcast_to(n[:, None, None], (L, m, 1)), 2)[..., 0]).argmin(1)
    x, along = x[np.arange(L), best], along[np.arange(L), best]
    x = x + rng.normal(0, pos, x.shape)
    ok = np.arange(T)[None] < n[:, None]
    left = np.maximum(a["D"][e[:-1]][:, None] - along[:, :-1], 50)
    err = swapped(a, rng)
    o = float(g["current_error"])
    return dict(y=np.degrees(np.arctan2(np.diff(x, axis=1), np.diff(along, axis=1)))[ok], h=-np.degrees(np.arctan(x[:, :-1] / left))[ok],
                push=a["push"] + o * err, D=left[ok], leg=a["leg"], animal=a["animal"])


def gate(cfg):
    D = read(cfg, "days.parquet")
    if "push_0" not in D:
        return []
    d = push_days(cfg, D)
    if d["group_id"].nunique() < 20:
        print("WARNING: gate: fewer than 20 animals")
        return []
    a, km = arrays(d), d["km"].to_numpy(float)
    r = a["y"] - (np.bincount(a["leg"], a["y"]) / np.bincount(a["leg"]))[a["leg"]]
    s = a["leg"][1:] == a["leg"][:-1]
    noise = dict(sd=float(r.std()), phi=float(np.clip((r[1:] * r[:-1])[s].mean() / r.var(), 0, .95)), pos_km=float(cfg["gate"]["position_km"]))
    print(f"day-to-day course noise {noise['sd']:.1f} degrees, carried over {noise['phi']:.2f}")
    rng, W, rows = np.random.default_rng(int(cfg.get("seed", 0)) + 1), draws(a["animal"].max() + 1, {**cfg, "n_bootstrap": 300}), []
    for rule in RULES:
        for i in range(int(cfg["gate"]["n_simulated"])):
            est, lo, hi = push_fit(simulate(rule, a, km, noise, cfg, rng), W)
            rows.append(dict(rule=rule, run=i, slope=est[0], low=lo[0], high=hi[0], reduced=est[1], offset_left=est[2], reading=label(lo, hi)))
        q = pd.DataFrame(rows).query("rule == @rule")
        print(f"{rule:13s} slope {q['slope'].median():6.2f}, offset left {q['offset_left'].median():.2f}, read as "
              + ", ".join(f"{k} {v:.0%}" for k, v in q["reading"].value_counts(normalize=True).items()))
    t = pd.DataFrame(rows)
    corrects = t["reading"].isin([REAIMS, LINE, PART])
    share = {k: float(v) for k, v in corrects.groupby(t["rule"]).mean().items()}
    is_line = t["reading"] == LINE
    v = dict(noise=noise, legs=int(a["leg"].max() + 1), read_as_correcting=share, median_slope=t.groupby("rule")["slope"].median().to_dict(),
             # a correction is believed when animals without one rarely show it; its absence when animals with one mostly do
             trust_correction=bool(max(share["hold"], share["hold_arrived"], share["compensate"]) <= float(cfg["gate"]["max_false"])),
             power_reaim=share["reaim"], trust_absence=bool(share["reaim"] >= float(cfg["gate"]["min_power"])),
             reaim_read_as_line=float(is_line[t["rule"] == "reaim"].mean()), line_read_as_line=float(is_line[t["rule"] == "line"].mean()))
    print(json.dumps(v, indent=1))
    with open(os.path.join(cfg["out_dir"], "gate.json"), "w") as f:
        json.dump(v, f, indent=1)
    return rows


# ---------------------------------------------------------------- precision

def aim(cfg):
    D = read(cfg, "days.parquet")
    d = D[D["homeward"] & (D["home_km"] >= float(cfg["aim"]["min_home_km"]))]
    k, T = int(cfg["aim"]["window_h"]), read(cfg, "daily_tracks.parquet")
    e = T[["uid", "h", "lat", "lon"]].assign(h=T["h"] - k).rename(columns=dict(lat="lat_e", lon="lon_e"))
    d = d.merge(e, on=["uid", "h"]).sort_values(["group_id", "uid", "h"]).reset_index(drop=True)
    if d["group_id"].nunique() < 20:
        print("WARNING: aim: fewer than 20 animals")
        return []
    d["err"] = turn(bearing(d["lat"], d["lon"], d["lat_e"], d["lon_e"]) - d["home_dir"])
    d = d[d["err"].abs() < float(cfg["aim"]["max_error_deg"])].reset_index(drop=True)
    sp = spread(cfg, {k: d}, (k,))[k]
    d["noise"] = np.where(np.isfinite(sp), sp, np.nanmedian(sp) if np.isfinite(sp).any() else 0.0)
    H, animal = d["home_km"].to_numpy(float), d["group_id"].to_numpy()
    y, X = d["err"].to_numpy() ** 2 - d["noise"].to_numpy() ** 2, np.column_stack([np.ones(len(d)), np.degrees(1 / H) ** 2])
    w = 1 / (15.0 ** 2 + (50 * np.degrees(1 / H)) ** 2) ** 2       # squared errors vary with their size
    edge = np.flatnonzero(np.r_[True, animal[1:] != animal[:-1]])
    M, b = (np.add.reduceat(v, edge, axis=0) for v in (X[:, :, None] * X[:, None] * w[:, None, None], X * (y * w)[:, None]))

    def fit(A, c):
        q = solve(A, c)
        one = np.stack([c[..., 0] / A[..., 0, 0], c[..., 1] / A[..., 1, 1]], -1)      # one part alone when the other is below 0
        q = np.where(q[..., [1]] < 0, np.stack([one[..., 0], 0 * one[..., 0]], -1), q)
        q = np.where(q[..., [0]] < 0, np.stack([0 * one[..., 1], one[..., 1]], -1), q)
        return np.sqrt(np.clip(q, 0, None))

    W = draws(len(edge), cfg)
    est, B = fit(M.sum(0), b.sum(0)), fit(np.tensordot(W, M, 1), W @ b)
    lo, hi = np.quantile(B, [.025, .975], axis=0)
    out = [row("aim", "homeward", q, est[i], lo[i], hi[i], [], u, "", len(d), len(edge), primary=False)
           for i, (q, u) in enumerate((("angle error that does not depend on distance", "degrees"), ("distance error of the map", "km")))]
    cut = [float(v) for v in cfg["aim"]["rings_km"]]
    for r0, r1 in zip(cut[:-1], cut[1:]):
        m = (H >= r0) & (H < r1)
        if len(np.unique(animal[m])) < 20:
            continue
        s, n = np.add.reduceat(np.where(m, y, 0), edge), np.add.reduceat(m.astype(float), edge)
        with np.errstate(invalid="ignore", divide="ignore"):
            q = np.sqrt(np.clip((W @ s) / (W @ n), 0, None))
        r = row("aim_ring", "homeward", f"course error {r0:.0f}-{r1:.0f} km from home", np.sqrt(max(s.sum() / n.sum(), 0)), *np.nanquantile(q, [.025, .975]),
                [], "degrees", "", int(m.sum()), int((n > 0).sum()), primary=False)
        r["home_km"], r["miss_km"] = float(np.median(H[m])), float(np.median(H[m]) * np.sin(np.radians(r["estimate"])))
        out.append(r)
    # do large misses get corrected and small ones not?
    d["miss"] = H * np.sin(np.radians(d["err"]))
    size = pd.qcut(d["miss"].abs(), 3, labels=["small", "middle", "large"])
    for lag in cfg["aim"]["later_days"]:
        q = d[["uid", "h", "err", "miss", "group_id", "home_km"]].assign(size=size)
        q = q.merge(d[["uid", "h", "miss"]].assign(h=d["h"] - 24 * lag).rename(columns=dict(miss="later")), on=["uid", "h"])
        for z, g in q.groupby("size", observed=True):
            g = g.assign(a=g["later"] * np.sign(g["miss"]), b=g["miss"].abs()).groupby("group_id")[["a", "b"]].sum()
            if len(g) < 20:
                continue
            w1 = draws(len(g), cfg)
            v = (w1 @ g["a"].to_numpy()) / (w1 @ g["b"].to_numpy())
            out.append(row("miss_left", "homeward", f"share of a {z} miss left {lag} days later", g["a"].sum() / g["b"].sum(), *np.quantile(v, [.025, .975]), [],
                           "share", "", len(q), len(g), primary=False))
    # later against first tagged trip of the same animal, same trip type
    q = d.assign(a=d["err"].abs()).groupby(["group_id", "trip", "uid", "year"], as_index=False).agg(a=("a", "median"), h=("h", "min")).sort_values("h")
    g = q.groupby(["group_id", "trip"])["a"].agg(["first", "last", "size"]).query("size > 1")
    v = (g["last"] - g["first"]).groupby("group_id").mean().to_numpy()
    if len(v) >= 20:
        w1 = draws(len(v), cfg)
        out.append(row("experience", "homeward", "course error, latest minus first tagged trip", v.mean(), *np.quantile(w1 @ v / len(v), [.025, .975]), [],
                       "degrees", "< 0", len(d), len(v), primary=False))
    return out


# ---------------------------------------------------------------- own earlier route

def along_route(q, r, goal, ahead):
    """Direction to the point ``ahead`` km further along route r (lat, lon) than its point nearest to each position q, direction to
    the goal, and distance to the route."""
    d = _km(q[:, [0]], q[:, [1]], r[None, :, 0], r[None, :, 1])
    i = d.argmin(1)
    s = np.r_[0, np.cumsum(_km(r[:-1, 0], r[:-1, 1], r[1:, 0], r[1:, 1]))]
    j = np.minimum(np.searchsorted(s, s[i] + ahead), len(r) - 1)
    return bearing(q[:, 0], q[:, 1], r[j, 0], r[j, 1]), bearing(q[:, 0], q[:, 1], goal[0], goal[1]), d.min(1)


def route(cfg):
    c, D, T = cfg["route"], read(cfg, "days.parquet"), read(cfg, "daily_tracks.parquet")
    trips = T.groupby("uid").agg(group_id=("group_id", "first"), trip=("trip", "first"), start=("h", "min"), hla=("home_lat", "first"),
                                 hlo=("home_lon", "first"))
    R_, end = {}, {}
    for (u, hw), g in T.groupby(["uid", "homeward"]):
        R_[u, hw] = g.sort_values("h")[["lat", "lon"]].to_numpy(float)
        if hw:
            end[u] = R_[u, hw][0]                                 # farthest point
    nxt = D[["uid", "h", "course"]].assign(h=D["h"] - 24 * int(c["gap_days"]))
    d = D.drop(columns="course").merge(nxt, on=["uid", "h"])
    rng, out = np.random.default_rng(int(cfg.get("seed", 0)) + 2), []
    for hw, name in ((False, "outbound"), (True, "homeward")):
        own, pool, parts = {}, {}, []
        for u, g in d[d["homeward"] == hw].groupby("uid", sort=False):
            t = trips.loc[u]
            before = trips[(trips["start"] < t["start"]) & (trips["trip"] == t["trip"])]
            mine = before[before["group_id"] == t["group_id"]].sort_values("start").index
            other = trips[(trips["group_id"] != t["group_id"]) & (trips["trip"] == t["trip"])
                          & ((trips["start"] - t["start"]).abs() < 24 * 365.25 * float(c["other_years"]))
                          & (_km(trips["hla"], trips["hlo"], t["hla"], t["hlo"]) < 100)].index
            use = [[v for v in x if len(R_.get((v, hw), ())) > 5 and v in end] for x in (mine, other)]
            if not use[0] or len(use[1]) < 10:
                continue
            own[u], pool[u] = use[0][-1], use[1]
            parts.append(g)
        if not parts:
            print(f"WARNING: route, {name}: no animals with an earlier trip of the same type")
            continue
        q = pd.concat(parts).sort_values(["group_id", "uid", "h"]).reset_index(drop=True)
        if q["group_id"].nunique() < 20:
            print(f"WARNING: route, {name}: only {q['group_id'].nunique()} animals")
            continue
        at, xy = q.groupby("uid", sort=False).indices, q[["lat", "lon"]].to_numpy(float)

        def measure(pick, ci):
            """Weight of the route, median course error to its goal, median distance to it. Goal errors above 90 degrees are left out."""
            A = np.empty((len(q), 3))
            for u, i in at.items():
                goal = (trips.loc[u, "hla"], trips.loc[u, "hlo"]) if hw else end[pick[u]]
                A[i] = np.column_stack(along_route(xy[i], R_[pick[u], hw], goal, float(c["ahead_km"])))
            y, x = turn(q["course"].to_numpy() - A[:, 1]), turn(A[:, 0] - A[:, 1])
            far = _km(xy[:, 0], xy[:, 1], *(q[["home_lat", "home_lon"]].to_numpy().T if hw else np.array([end[pick[u]] for u in q["uid"]]).T))
            ok = (np.abs(y) < 90) & (np.abs(x) < 90) & (A[:, 2] < float(c["max_off_km"])) & (far > float(cfg["min_home_km"]))
            if ok.sum() < 50:
                return [np.nan] * 3, None
            W = Within(y[ok], [], np.ones(ok.sum()), q["leg"].to_numpy()[ok], q["group_id"].to_numpy()[ok], cfg)
            f = W.fit([x[ok]], ci)
            v = [(f[0] if ci else f)[0], np.median(np.abs(y[ok])), np.median(A[:, 2])]
            return v, (f[1][0], f[2][0], int(ok.sum()), W.animals) if ci else None

        est, more = measure(own, True)
        if more is None:
            print(f"WARNING: route, {name}: too few days near the earlier route")
            continue
        null = np.array([measure({u: p[rng.integers(len(p))] for u, p in pool.items()}, False)[0] for _ in range(int(c["n_other"]))])
        out.append(row("route", name, "weight of the own earlier route against the goal", est[0], more[0], more[1], null[:, 0], "share",
                       "1 route, 0 goal", more[2], more[3]))
        if not hw:
            out.append(row("route_goal", name, "course error to the farthest point of the earlier trip", est[1], np.nan, np.nan, null[:, 1], "degrees",
                           "< chance", more[2], more[3]))
        out.append(row("route_distance", name, "distance to the earlier route", est[2], np.nan, np.nan, null[:, 2], "km", "< chance", more[2], more[3],
                       primary=False))
    return out


# ---------------------------------------------------------------- report

def figure(t, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("WARNING: no matplotlib; figure skipped")
        return
    f, ax = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)

    def bars(a, d, x):
        a.errorbar(x, d["estimate"], [(d["estimate"] - d["low"]).clip(lower=0), (d["high"] - d["estimate"]).clip(lower=0)], fmt="o", capsize=3)

    d = t[(t["test"] == "push") & ~t["quantity"].str.contains("straightness") & t["quantity"].str.startswith("slope")]
    e = t[t["test"].isin(["push_plain"])]
    d = pd.concat([d, e])
    if len(d):
        bars(ax[0], d, np.arange(len(d)))
        ax[0].set_xticks(np.arange(len(d)), ["after a current\npush", "whatever moved\nthe animal"][:len(d)])
        ax[0].set_xlim(-.6, len(d) - .4)
        ax[0].axhline(0, color="0.5", lw=1, ls=":"), ax[0].axhline(1, color="0.5", lw=1, ls="--")
    ax[0].set(title="Heading home: does the course follow home?", ylabel="slope (dashed: re-aims, dotted: keeps heading)")
    d = t[t["test"] == "aim_ring"]
    if len(d):
        bars(ax[1], d, d["home_km"])
        p = t[t["test"] == "aim"]["estimate"].to_numpy()
        x = np.linspace(d["home_km"].min() * .9, d["home_km"].max(), 200)
        ax[1].plot(x, np.hypot(p[0], p[1] * np.degrees(1 / x)), color="0.4", lw=1, label=f"{p[0]:.0f} degrees and {p[1]:.0f} km")
        ax[1].legend(frameon=False)
    ax[1].set(title="Precision", xlabel="km from home", ylabel="course error, degrees", ylim=(0, None))
    d = t[t["test"] == "route"]
    if len(d):
        x = np.arange(len(d))
        bars(ax[2], d, x)
        ax[2].scatter(x, d["chance_mean"], marker="_", s=600, color="0.4", label="routes of other animals")
        ax[2].set_xticks(x, d["travel"])
        ax[2].set_xlim(-.6, len(d) - .4)
        ax[2].legend(frameon=False)
    ax[2].set(title="Own earlier route against the goal", ylabel="weight of the route")
    f.savefig(path, dpi=160)
    plt.close(f)


def summary(cfg):
    o = cfg["out_dir"]
    fs = {t: os.path.join(o, f"{t}.csv") for t in TESTS}
    for f in fs.values():
        if not os.path.exists(f):
            print(f"WARNING: missing {f}")
    T = [pd.read_csv(f) for f in fs.values() if os.path.exists(f)]
    if not T:
        raise SystemExit("STOP: no results yet")
    t = pd.concat(T, ignore_index=True)
    m = (t["primary"].astype(str) == "True") & t["p_chance"].notna()
    t["p_corrected"] = np.nan
    t.loc[m, "p_corrected"] = bh(t.loc[m, "p_chance"])
    g = {}
    if os.path.exists(os.path.join(o, "gate.json")):
        with open(os.path.join(o, "gate.json")) as f:
            g = json.load(f)
    else:
        print("WARNING: no gate; the push result is not read")
    v = {}
    r = t[(t["test"] == "push") & t.get("reading", pd.Series("", t.index)).fillna("").ne("")]
    if len(r):
        s, q = r.iloc[0], t[(t["test"] == "push") & m].iloc[0]
        says = s["reading"]
        beats = bool(q["p_corrected"] < 0.05)
        year = t[t["test"] == "push_year"]
        own_year = bool(year["low"].iloc[0] > 0) if len(year) else None

        def plain(x):                                             # re-aiming and returning to the line nearly coincide near home
            near = x["reading"] == REAIMS and g and x["low"] <= g["median_slope"]["line"] <= x["high"]
            return BOTH if near else x["reading"]
        if not g:
            final = "not read: no gate"
        elif says in (REAIMS, LINE, PART):
            why = ([] if g["trust_correction"] else ["simulated animals without a correction show one too"]) + (
                [] if beats else ["swapped pushes do as well"]) + (["the currents of the actual year add nothing to those of other years"] if own_year is False else [])
            says = plain(s) + (" (not checked against other years)" if own_year is None else "")
            final = says if not why else f"not supported ({says}, but " + "; ".join(why) + ")"
        elif says == KEEPS and not g["trust_absence"]:
            final = "undecided: the test would often miss a correction"
        else:
            final = says
        v["after_a_push"] = dict(reading=final, slope=[s["low"], s["estimate"], s["high"]], beats_swapped_pushes=beats, actual_year_adds=own_year,
                                 stricter_travel=plain(r.iloc[1]) if len(r) > 1 else None)
    a = t[t["test"] == "aim"]
    if len(a):
        v["precision_upper_limits"] = {f"{q['quantity']} ({q['unit']})": [q["low"], q["estimate"], q["high"]] for _, q in a.iterrows()}
    for _, q in t[t["test"].isin(["route", "route_goal"])].iterrows():
        ok, own = q["p_corrected"] < 0.05, q["test"] == "route"
        ok = bool(ok and (q["low"] > max(q["chance_mean"], 0) if own else q["estimate"] < q["chance_mean"]))
        v[f"{'own_route' if own else 'own_destination'}, {q['travel']}"] = dict(more_than_others=ok, estimate=q["estimate"], others=q["chance_mean"])
    v = json.loads(pd.Series(v).to_json())
    t.to_csv(os.path.join(o, "course_correction_results.csv"), index=False, float_format="%.5f")
    print(t[["test", "travel", "quantity", "estimate", "low", "high", "chance_mean", "p_chance", "p_corrected"]].round(3).to_string(index=False))
    print(json.dumps(v, indent=1))
    figure(t, os.path.join(o, "course_correction.png"))
    with open(os.path.join(o, "course_correction_summary.json"), "w") as f:
        json.dump(dict(verdict=v, gate=g, created=now_utc(), code_versions=code_versions()), f, indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["table", "gate", *TESTS, "summary"])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    if a.step == "summary":
        return summary(cfg)
    out = os.path.join(cfg["out_dir"], "days.parquet" if a.step == "table" else f"{a.step}.csv")
    if os.path.exists(out) and not a.force:
        print(f"{out} exists")
        return None
    if a.step == "table":
        return make_table(cfg, out)
    rows = dict(gate=gate, push=push, aim=aim, route=route)[a.step](cfg)
    if not rows:                                                  # nothing written: the launcher lists the job as unfinished
        print(f"WARNING: {a.step}: nothing could be tested")
        return None
    t = pd.DataFrame(rows)
    t.to_csv(out + ".tmp", index=False, float_format="%.6f")
    os.replace(out + ".tmp", out)
    if a.step != "gate":
        print(t.drop(columns=["steps"]).round(3).to_string(index=False))
    return None


if __name__ == "__main__":
    main()
