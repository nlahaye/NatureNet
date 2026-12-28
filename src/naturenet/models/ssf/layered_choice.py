"""
Step selection with layers: preferences shared by all animals, a contrast between groups (e.g. trip types), and deviations
per animal and per trip.

    u = x . beta + (group * v) . gamma + v . b_animal + v . c_trip,   b ~ N(0, tau_animal^2), c ~ N(0, tau_trip^2)

    python -m naturenet.models.ssf.layered_choice fold -y layered.yaml --test animal --fold 0
    python -m naturenet.models.ssf.layered_choice full -y layered.yaml
    python -m naturenet.models.ssf.layered_choice summary -y layered.yaml

One tau per layer and feature set, fitted by maximum marginal likelihood (Laplace approximation, fixed-point updates);
the trip layer keeps one-off behaviour of a trip out of the animal layer. Two held-out tests:

  animal  trips of animals with two or more trips, each predicted with the animal's OTHER trips in training. ``own`` uses the
          animal's deviations, ``typical`` sets them to 0, ``swapped`` uses those of other animals tracked on the same trip
          type, in the same year where possible. ``own_<set>`` uses the animal's deviations for one feature set only.
          route_own / route_other: distance to the animal's own other routes, or to a route of another such animal, so that
          memory of a place is not mistaken for a preference.
  group   animals never seen in training: does the group contrast help?

Folds are independent jobs (scores_<test>_<fold>.csv); existing outputs are reused unless --force.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import yaml
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree

from naturenet.telemetry.ingest import read_tracks
from naturenet.telemetry.provenance import code_versions, now_utc
from naturenet.telemetry.schema import read_manifest_or_warn

from .choice_sets import drop_unavailable_alternatives, standardize
from .run_choice_benchmark import _design, grouped_bootstrap_gain, group_folds, read_table

FLOOR = 1e-6


# ---------------------------------------------------------------- data

def load(cfg):
    df = read_table(cfg["choices"])
    sets = cfg["layers"]["sets"]
    lin = sorted({f for s in sets.values() for f in s})
    base = cfg["base"]
    need = sorted({*base["features"], *base["context"], *cfg["shared"], *lin, cfg["group"]})
    df, _ = drop_unavailable_alternatives(df, need)
    keep = {"stratum_id", "alt_id", "chosen", "uid", "group_id", "trip_year", "latitude", "longitude", *need}
    df = df[[c for c in df.columns if c in keep]].copy()
    for c in ("uid", "group_id"):
        df[c] = df[c].astype(str)
    # one animal, trip and step after another: the fits work on contiguous blocks
    return df.sort_values(["group_id", "uid", "stratum_id", "alt_id"], kind="stable").reset_index(drop=True)


def trip_table(df):
    return df.drop_duplicates("uid").set_index("uid")[["group_id", "group", "trip_year"]]


def build(df, cfg, stats=None, contrast=False, route=None):
    """Design matrix X, layer matrix V, their names and the standardisation (from the training rows)."""
    base = cfg["base"]
    sets, sq = cfg["layers"]["sets"], list(cfg.get("squares") or [])
    lin = list(dict.fromkeys([*base["features"], *cfg["shared"], *[f for s in sets.values() for f in s]]))
    d, stats = standardize(df, lin + list(base["context"]) + ([route] if route else []), stats)
    d, cols = _design(d, base)
    cols = [c for c in cols if c not in base["context"]]          # constant within a step
    cols += [c for c in cfg["shared"] if c not in cols]
    for f in sq:
        d[f + "^2"] = d[f] ** 2
        cols.append(f + "^2")
    vary, owner = [], []
    for name, fs in sets.items():
        for f in fs:
            for c in ([f, f + "^2"] if f in sq else [f]):
                vary.append(c)
                owner.append(name)
    if route:
        cols.append(route)
    if contrast:
        for f in vary:
            if f"{f}__x__{cfg['group']}" not in cols:             # homing by trip type is part of the base model
                d["group:" + f] = d[f] * (df[cfg["group"]].to_numpy(float) - 0.5)
                cols.append("group:" + f)
    return d[cols].to_numpy(np.float64), d[vary].to_numpy(np.float64), cols, vary, owner, stats


# ---------------------------------------------------------------- fit

def _starts(x):
    return np.flatnonzero(np.r_[True, x[1:] != x[:-1]])


def _logp(u, st, seg):
    m = np.maximum.reduceat(u, st)
    return u - (m + np.log(np.add.reduceat(np.exp(u - m[seg]), st)))[seg]


def _blocks(df, X, V, layers, offset=None, weight=None):
    """Per animal: rows [shared | animal | trip 1 | trip 2 ...] and its steps."""
    offset = np.zeros(len(df)) if offset is None else np.asarray(offset, float)
    weight = np.ones(len(df)) if weight is None else np.asarray(weight, float)
    g, t, s = (df[c].to_numpy() for c in ("group_id", "uid", "stratum_id"))
    edges = np.r_[_starts(g), len(g)]
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        st = _starts(s[a:b])
        seg = np.repeat(np.arange(len(st)), np.diff(np.r_[st, b - a]))
        trips = pd.unique(t[a:b]) if layers else []
        Z = [V[a:b]] + [V[a:b] * (t[a:b] == u)[:, None] for u in trips] if layers else []
        out.append(dict(animal=g[a], M=np.hstack([X[a:b], *Z]), y=df["chosen"].to_numpy(float)[a:b], st=st, seg=seg,
                        trips=len(trips), o=offset[a:b], w=weight[a:b]))
    return out


def fit(df, X, V, owner, l2, layers=True, max_outer=400, max_newton=30, tol=1e-3, offset=None, weight=None):
    """``offset``: fixed part of the utility per row; ``weight``: per row, equal within a step (e.g. 1 / location-error copies)."""
    B = _blocks(df, X, V, layers, offset, weight)
    p, q = X.shape[1], V.shape[1]
    names = list(dict.fromkeys(owner))
    own = np.array([names.index(o) for o in owner])
    tau2 = np.full((2, len(names)), 0.05)                         # rows: animal, trip
    beta = np.zeros(p)
    z = [np.zeros(b["M"].shape[1] - p) for b in B]

    def prior(b):
        return np.concatenate([1 / tau2[0][own]] + [1 / tau2[1][own]] * b["trips"]) if layers else np.zeros(0)

    def value(beta, z):
        v = -0.5 * l2 * beta @ beta
        for b, zi in zip(B, z):
            lp = _logp(b["o"] + b["M"] @ np.r_[beta, zi], b["st"], b["seg"])
            v += lp @ (b["w"] * b["y"]) - 0.5 * (prior(b) * zi) @ zi
        return v

    def newton(beta, z):
        f = value(beta, z)
        for _ in range(max_newton):
            S, rhs, parts = l2 * np.eye(p), -l2 * beta, []
            for b, zi in zip(B, z):
                M, pr = b["M"], prior(b)
                pi, w = np.exp(_logp(b["o"] + M @ np.r_[beta, zi], b["st"], b["seg"])), b["w"]
                E = np.add.reduceat(pi[:, None] * M, b["st"], axis=0)
                H = (M * (w * pi)[:, None]).T @ M - (E * w[b["st"]][:, None]).T @ E
                gr = M.T @ (w * (b["y"] - pi))
                S += H[:p, :p]
                rhs = rhs + gr[:p]
                if layers:
                    C = cho_factor(H[p:, p:] + np.diag(pr))
                    gz = gr[p:] - pr * zi
                    CB, Cg = cho_solve(C, H[p:, :p]), cho_solve(C, gz)
                    S -= H[:p, p:] @ CB
                    rhs = rhs - H[:p, p:] @ Cg
                    parts.append((C, CB, Cg, gz))
            db = np.linalg.lstsq(S, rhs, rcond=None)[0]
            dz = [Cg - CB @ db for _, CB, Cg, _ in parts] if layers else z
            # predicted gain of the full step (Schur form of the Newton decrement)
            dec = float(rhs @ db) + sum(float(gz @ Cg) for _, _, Cg, gz in parts)
            if dec / 2 < tol:
                return beta, z, S, parts, True
            a = 1.0
            while a > 1e-6:
                b1 = beta + a * db
                z1 = [zi + a * di for zi, di in zip(z, dz)] if layers else z
                f1 = value(b1, z1)
                if np.isfinite(f1) and f1 >= f + 1e-4 * a * dec:
                    break
                a /= 2
            else:
                return beta, z, S, parts, False
            beta, z, f = b1, z1, f1
        return beta, z, S, parts, False

    ok = settled = not layers
    if not layers:
        beta, z, S, parts, ok = newton(beta, z)
    power, last = np.ones_like(tau2), np.zeros_like(tau2)
    for it in range(max_outer if layers else 0):
        beta, z, S, parts, ok = newton(beta, z)
        ss, free = np.zeros_like(tau2), np.zeros_like(tau2)
        for b, zi, (C, *_r) in zip(B, z, parts):
            var = np.diag(cho_solve(C, np.eye(len(zi))))
            for j in range(1 + b["trips"]):
                k, sl = min(j, 1), slice(j * q, (j + 1) * q)
                np.add.at(ss[k], own, zi[sl] ** 2)
                np.add.at(free[k], own, 1 - var[sl] / tau2[k][own])
        new = np.clip(ss / np.maximum(free, 1e-9), FLOOR, 25.0)
        step = np.log(new / tau2)
        move = np.abs(step)[np.maximum(new, tau2) > 1e-4]
        if not len(move) or move.max() < 0.05:
            settled = True
            break
        if it >= 40:                                              # slow cases: longer steps while a spread keeps moving
            power = np.where(step * last > 0, np.minimum(power * 1.3, 4.0), np.maximum(power * 0.5, 0.125))  # one way,
            new = np.clip(tau2 * np.exp(power * step), FLOOR, 25.0)                       # shorter ones when it swings
            if it % 20 == 0:
                print(f"round {it}: largest change {move.max():.2f}, spreads {np.sqrt(tau2).round(3).tolist()}", flush=True)
        tau2, last = new, step
    if not ok or not settled:
        print(f"WARNING: fit not converged (coefficients {'ok' if ok else 'no'}, variances {'ok' if settled else 'no'})")
    r = dict(beta=beta, se=np.sqrt(np.clip(np.diag(np.linalg.pinv(S)), 0, None)), names=names, own=own,
             converged=bool(ok and settled))
    if layers:
        r["tau2"] = tau2
        r["b"] = {b["animal"]: zi[:q] for b, zi in zip(B, z)}
        r["b_se"] = {b["animal"]: np.sqrt(np.diag(cho_solve(C, np.eye(len(zi))))[:q])
                     for b, zi, (C, *_r) in zip(B, z, parts)}
    return r


# ---------------------------------------------------------------- routes and exchange partners

def _xyz(lat, lon):
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def partners(trips, train, n, rng):
    """Per trip: training trips of OTHER animals that match the animal's nearest-in-time other training trip in type and,
    if at least three such animals exist, in year."""
    tr = trips.loc[train]
    out = {}
    for u, r in trips.iterrows():
        o = tr[(tr["group_id"] == r["group_id"]) & (tr.index != u)]
        if o.empty:
            continue
        near = (o["trip_year"] - r["trip_year"]).abs() + 0.5 * (o["group"] != r["group"])
        k = o.loc[near.idxmin()]
        c = tr[(tr["group_id"] != r["group_id"]) & (tr["group"] == k["group"])]
        y = c[c["trip_year"] == k["trip_year"]]
        c = y if y["group_id"].nunique() >= 3 else c
        c = c.iloc[rng.permutation(len(c))].drop_duplicates("group_id")
        out[u] = list(c.index[:n])
    return out


def add_routes(df, trips, train, part, tracks):
    """log(1 + km) from each end point to the nearest fix of the animal's other training trips (route_own) and of the same
    number of trips of its exchange partners (route_other); 0 for the whole step where the animal has no other trip."""
    xyz = {u: _xyz(g["latitude"], g["longitude"]) for u, g in tracks.groupby("uid")}
    df = df.copy()
    own, oth = np.zeros(len(df)), np.zeros(len(df))
    train = set(train)
    for u, i in df.groupby("uid").indices.items():
        a = trips.at[u, "group_id"]
        mine = [v for v in trips.index[trips["group_id"] == a] if v != u and v in train and v in xyz]
        theirs = [v for v in part.get(u, []) if v in xyz][:len(mine)]
        if not mine or len(theirs) < len(mine):
            continue
        q = _xyz(df["latitude"].to_numpy()[i], df["longitude"].to_numpy()[i])
        for ref, col in ((mine, own), (theirs, oth)):
            chord = cKDTree(np.vstack([xyz[v] for v in ref])).query(q)[0]
            col[i] = np.log1p(2 * 6371.0 * np.arcsin(np.clip(chord / 2, 0, 1)))
    df["route_own"], df["route_other"] = own, oth
    return df


# ---------------------------------------------------------------- held-out tests

def trip_folds(trips, n_folds, seed):
    """Folds over the trips of animals with 2+ trips; the trips of an animal fall in different folds."""
    rng = np.random.default_rng(seed)
    fold = {}
    for _, g in trips.groupby("group_id"):
        if len(g) > 1:
            for j, u in enumerate(rng.permutation(g.index.to_numpy())):
                fold[u] = (int(rng.integers(n_folds)) if j == 0 else fold[last] + 1) % n_folds
                last = u
    return pd.Series(fold, dtype=int)


def _score(df, u, model):
    st = _starts(df["stratum_id"].to_numpy())
    seg = np.repeat(np.arange(len(st)), np.diff(np.r_[st, len(df)]))
    ch = df["chosen"].to_numpy() == 1
    return pd.DataFrame(dict(stratum_id=df["stratum_id"].to_numpy()[ch], uid=df["uid"].to_numpy()[ch],
                             group=df["group_id"].to_numpy()[ch], model=model, logp=_logp(u, st, seg)[ch]))


def run_fold(cfg, test, k, force=False):
    od = cfg["out_dir"]
    os.makedirs(od, exist_ok=True)
    path = os.path.join(od, f"scores_{test}_{k}.csv")
    if os.path.exists(path) and not force:
        print(f"{path} exists")
        return
    df = load(cfg)
    df["group"] = df[cfg["group"]]
    trips, seed, l2 = trip_table(df), int(cfg.get("seed", 0)), float(cfg.get("l2", 1e-3))
    if test == "animal":
        f = trip_folds(trips, int(cfg["n_folds"]), seed)
        held = set(f.index[f == k])
    else:
        held = set(trips.index[trips["group_id"].isin(group_folds(trips["group_id"], int(cfg["n_folds"]), seed)[k])])
    train = [u for u in trips.index if u not in held]
    out, conv = [], {}
    if test == "animal":
        part = partners(trips, train, int(cfg.get("n_swaps", 20)), np.random.default_rng(seed + 1))
        man = read_manifest_or_warn(cfg.get("tracks_manifest"), "routes")
        if man is not None:
            tk = read_tracks(man["tracks"])
            tk = tk[tk["uid"].isin(trips.index)].iloc[::int(cfg.get("route_every", 2))]
            df = add_routes(df, trips, train, part, tk)
    m = df["uid"].isin(held).to_numpy()
    tr, te = df[~m].reset_index(drop=True), df[m].reset_index(drop=True)
    print(f"{test}, fold {k}: {tr['stratum_id'].nunique()} training steps, {te['stratum_id'].nunique()} test steps "
          f"of {te['uid'].nunique()} trips")

    def one(tag, contrast, layers, route=None):
        X, V, _, _, owner, st = build(tr, cfg, None, contrast, route)
        r = fit(tr, X, V, owner, l2, layers)
        conv[tag] = r["converged"]
        Xt, Vt, *_ = build(te, cfg, st, contrast, route)
        u0 = Xt @ r["beta"]
        if not layers:
            out.append(_score(te, u0, tag))
            return
        zero = np.zeros(V.shape[1])
        D = np.stack([r["b"].get(a, zero) for a in te["group_id"]])
        sfx = "" if route is None else "_" + route
        out.append(_score(te, u0, "typical" + sfx))
        out.append(_score(te, u0 + (Vt * D).sum(1), "own" + sfx))
        if route is None:
            for i, n in enumerate(r["names"]):
                out.append(_score(te, u0 + (Vt * D * (r["own"] == i)).sum(1), "own_" + n))
        parts = []
        for uid, i in te.groupby("uid").indices.items():
            donors = [trips.at[v, "group_id"] for v in part.get(uid, [])]
            s = [_score(te.iloc[i], u0[i] + Vt[i] @ r["b"][a], "swapped" + sfx) for a in donors if a in r["b"]]
            if s:
                parts.append(s[0].assign(logp=np.mean([x["logp"].to_numpy() for x in s], axis=0)))
        if parts:
            out.append(pd.concat(parts))

    one("shared", False, False)
    one("group", True, False)
    if test == "animal":
        one("layered", True, True)
        if "route_own" in df:
            one("route_other", True, False, "route_other")
            one("route_own", True, False, "route_own")
            one("layered_route_own", True, True, "route_own")
    s = pd.concat(out, ignore_index=True)
    s["fold"] = k
    s["converged"] = all(conv.values())
    if test == "animal":                                          # what the training data hold of the same animal
        tt = trips.loc[train]
        same, other = {}, {}
        for u in held:
            o = tt[tt["group_id"] == trips.at[u, "group_id"]]
            same[u] = bool((o["group"] == trips.at[u, "group"]).any())
            other[u] = bool((o["trip_year"] != trips.at[u, "trip_year"]).all())
        s["same_type"], s["other_year"] = s["uid"].map(same), s["uid"].map(other)
    s.to_csv(path + ".tmp", index=False, float_format="%.6f")
    os.replace(path + ".tmp", path)
    print(f"converged: {conv} -> {path}")


# ---------------------------------------------------------------- all data, and the report

def run_full(cfg, force=False):
    od = cfg["out_dir"]
    os.makedirs(od, exist_ok=True)
    vp = os.path.join(od, "layers.csv")
    if os.path.exists(vp) and not force:
        print(f"{vp} exists")
        return
    df = load(cfg)
    X, V, cols, vary, owner, _ = build(df, cfg, None, True)
    r = fit(df, X, V, owner, float(cfg.get("l2", 1e-3)), True)
    pd.DataFrame(dict(feature=cols, beta=r["beta"], se=r["se"])).to_csv(
        os.path.join(od, "coefficients.csv"), index=False, float_format="%.5f")
    n = df.drop_duplicates("uid").groupby("group_id").size()
    rows = [dict(animal=a, trips=int(n[a]), feature=f, set=owner[i], deviation=b[i], se=r["b_se"][a][i],
                 reliability=1 - r["b_se"][a][i] ** 2 / r["tau2"][0][r["own"][i]])
            for a, b in r["b"].items() for i, f in enumerate(vary)]
    pd.DataFrame(rows).to_csv(os.path.join(od, "animal_deviations.csv"), index=False, float_format="%.5f")
    t = pd.DataFrame(dict(set=r["names"], sd_animal=np.sqrt(r["tau2"][0]), sd_trip=np.sqrt(r["tau2"][1])))
    t["repeatable_share"] = r["tau2"][0] / r["tau2"].sum(0)
    t["negligible"] = r["tau2"].sum(0) < 1e-3
    t["converged"] = r["converged"]
    t.to_csv(vp, index=False, float_format="%.5f")
    print(t.round(3).to_string(index=False))


def run_summary(cfg, force=False):
    od, least, bs = cfg["out_dir"], float(cfg.get("min_gain", 0.001)), cfg.get("bootstrap") or {}
    rows, verdict, conv = [], {}, True
    sets = list(cfg["layers"]["sets"])
    pairs = dict(
        group=[("group", "shared")],
        animal=[("own", "typical"), ("own", "swapped"), ("own", "group"), *[("own_" + s, "typical") for s in sets],
                ("route_own", "group"), ("route_own", "route_other"), ("own_route_own", "typical_route_own"),
                ("own_route_own", "swapped_route_own")])
    for test, ps in pairs.items():
        files = sorted(glob.glob(os.path.join(od, f"scores_{test}_[0-9]*.csv")))
        if len(files) < int(cfg["n_folds"]):
            print(f"WARNING: {test}: {len(files)} of {cfg['n_folds']} folds present")
        if not files:
            continue
        s = pd.concat([pd.read_csv(f, dtype={"uid": str, "group": str}) for f in files], ignore_index=True)
        conv &= bool(s["converged"].all())
        subs = {"all": s}
        if test == "animal":
            subs["same_type_other_year"] = s[s["same_type"] & s["other_year"]]
            subs["other_type_only"] = s[~s["same_type"]]
        for sub, d in subs.items():
            have = set(d["model"])
            for m, ref in ps:
                if m in have and ref in have:
                    g = grouped_bootstrap_gain(d, m, ref, int(bs.get("n", 2000)), int(bs.get("seed", 0)))
                    rows.append(dict(test=test, trips=sub, comparison=f"{m}_vs_{ref}", gain=g["gain"], low=g["ci95"][0],
                                     high=g["ci95"][1], animals=g["n_groups"], steps=g["n_strata"]))
    if not rows:
        print("WARNING: no scores yet; nothing written")
        return
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(od, "layered_gains.csv"), index=False, float_format="%.5f")
    print(t.round(4).to_string(index=False))

    def wins(test, comparison, floor=0.0, sub="all"):
        g = t[(t["test"] == test) & (t["comparison"] == comparison) & (t["trips"] == sub)]
        return None if g.empty else bool(g["low"].iloc[0] > 0 and g["gain"].iloc[0] >= floor)

    verdict["group_differs"] = wins("group", "group_vs_shared", least)
    verdict["individual_repeatable"] = _both(wins("animal", "own_vs_typical", least), wins("animal", "own_vs_swapped"))
    verdict["individual_in_other_years"] = _both(wins("animal", "own_vs_typical", least, "same_type_other_year"),
                                                 wins("animal", "own_vs_swapped", 0, "same_type_other_year"))
    verdict["individual_across_trip_types"] = _both(wins("animal", "own_vs_typical", least, "other_type_only"),
                                                    wins("animal", "own_vs_swapped", 0, "other_type_only"))
    verdict["route_memory"] = _both(wins("animal", "route_own_vs_group", least), wins("animal", "route_own_vs_route_other"))
    verdict["individual_beyond_route"] = _both(wins("animal", "own_route_own_vs_typical_route_own", least),
                                               wins("animal", "own_route_own_vs_swapped_route_own"))
    verdict["sets"] = {s: wins("animal", f"own_{s}_vs_typical", least) for s in sets}
    verdict["all_fits_converged"] = conv
    print(json.dumps(verdict, indent=1))
    if not conv:
        print("WARNING: at least one fit did not converge; see the fold logs before using these numbers")
    with open(os.path.join(od, "layered_summary.json"), "w") as f:
        json.dump(dict(verdict=verdict, min_gain=least, created=now_utc(), code_versions=code_versions()), f, indent=1)


def _both(a, b):
    return None if a is None or b is None else a and b


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["fold", "full", "summary"])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--test", choices=["animal", "group"], default="animal")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    if a.what == "fold":
        run_fold(cfg, a.test, a.fold, a.force)
    else:
        dict(full=run_full, summary=run_summary)[a.what](cfg, a.force)


if __name__ == "__main__":
    main()
