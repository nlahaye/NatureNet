"""
Who, when and what became of them: finished map_swirl fits read against age, time on the collar, unusual years, species and fate.
Nothing is fitted again; every number comes from the fit that left the animal out.

    python -m naturenet.models.irl.animal_readings -y <config>

  traits     Does what a model sees in an animal (gain of ``view`` over ``against``, or how predictable it is) differ with a trait known
             at capture, such as age? One number per animal, others (sex, area) held fixed. The same days on the collar for all
             (``days``), so that a longer record is not mistaken for more learning.
  within     Does the gain change within an animal, with days on the collar or with how unusual this year's conditions are where it
             stands (``odd_ndvi`` = |now - average of the other years|)? Season is held fixed; p from shifting the variable in time.
  years      The same gains per calendar year. Few years: a description, not a test of warm or dry years.
  between    Is a gain larger in one species than in the other? In both study areas separately as well.
  people     What each animal does about people beyond the rest of its choices: its own weight of a variable (used minus expected under a
             model without it, shrunk towards 0), by day, by night and per mode.
  fate       Is that weight, or time spent in a mode, related to being killed by people or by predators? Hazard ratio per standard
             deviation, one variable at a time, species kept apart. Steps of the last ``drop_last_days`` before the end are not used,
             and risk is counted from ``entry_days`` on. Few deaths: read the interval, not the point.
  profiles   Do modes of the same name mean the same in two species? Each mode's profile in named variables, within animals; modes
             matched one to one; the correlation says how alike they are.

p values are corrected over each block (Holm). None of this shows cause.

Config::

    readings:
      runs: {coyotes: <map_swirl yaml>, bobcats: <map_swirl yaml>}       # after --summary
      reference_csv: "<Movebank reference data; * allowed>"
      area: {Okanogan: "^MV", Northeast: "^NE"}                        # animal name patterns
      days: [30, 240]
      traits: [{name: ..., ask: ..., view: full_k1, against: measured_k1, trait: age}]        # against: null = predictability of view
      within: [{name: ..., ask: ..., view: ..., against: ..., by: days_on_collar}]           # or odd_<channel> (needs ay_<channel>)
      between: {pair: [coyotes, bobcats], questions: [{name: ..., ask: ..., view: ..., against: ..., only: tm_has_yr}]}
      people: {model: no_human, columns: {roads: [road_dist_km_all_log, -1], built: [built_s, 1]}, modes: full_shared_k2, shrink: 20}
      fate: {people: [harvest, vehicle-collision], predators: [predation], drop_last_days: 14, entry_days: 60, min_events: 5}
      profiles: {models: [full_shared_k2], columns: [dark, home_log, ...]}
      n_boot: 1000
      n_shifts: 200
      out_dir: ...

Writes ``readings.json`` and ``readings_{traits,within,years,between,people,fate,profiles}.csv``.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
import yaml
from scipy.special import logsumexp

from naturenet.models.irl import map_swirl as ms
from naturenet.models.irl.environment_views import draws, gain
from naturenet.models.irl.lenses import held_modes, run_scores, steps_with

MIN_ANIMALS = 8


def holm(p):
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    out, q = np.full(len(p), np.nan), p[ok]
    o = np.argsort(q)
    r = np.empty(len(q))
    r[o] = np.minimum(np.maximum.accumulate(q[o] * (len(q) - np.arange(len(q)))), 1)
    out[ok] = r
    return out


def corrected(rows):
    for r, q in zip(rows, holm([r.get("p", np.nan) for r in rows])):
        r["p_corrected"] = float(q)
    return rows


# --- inputs ----------------------------------------------------------------------------------------------------------------------

def reference(path):
    """One row per animal: age at capture (years), male, start and end of the collar, how it died."""
    hits = sorted(glob.glob(path or ""))
    if not hits:
        print(f"WARNING: no reference data {path}; age, time on the collar and fate are left out")
        return None
    d = pd.read_csv(hits[0])
    t = lambda c: pd.to_datetime(d[c], utc=True, errors="coerce").dt.tz_convert(None) if c in d else pd.NaT
    out = pd.DataFrame(dict(uid=d["animal-id"].astype(str), age=pd.to_numeric(d["animal-life-stage"].astype(str).str.extract(r"([\d.]+)")[0], errors="coerce"),
                            male=d["animal-sex"].map({"m": 1.0, "f": 0.0}), on=t("deploy-on-date"), off=t("deploy-off-date"),
                            death=d["animal-mortality-type"].fillna("").astype(str) if "animal-mortality-type" in d else ""))
    return out.sort_values("on").drop_duplicates("uid").set_index("uid")


class Run:
    def __init__(self, name, path, ref, area):
        with open(path) as f:
            self.rc = yaml.safe_load(f)
        self.name = name
        self.ch, tab = run_scores(self.rc)
        if self.ch is None:
            return
        ch = self.ch
        self.tab, self.uid, self.first = tab["total"], ch.uid.astype(str), ch.first
        self.t = pd.DatetimeIndex(pd.to_datetime(ch.first["time_start"], utc=True)).tz_convert(None)
        self.area = np.full(ch.n, "", object)
        for a, pat in (area or {}).items():
            self.area[[bool(re.search(pat, u)) for u in self.uid]] = a
        self.day = np.full(ch.n, np.nan)
        if ref is not None:
            self.day = np.asarray((self.t - pd.DatetimeIndex(ref["on"].reindex(self.uid))).total_seconds(), float) / 86400
        self.here = ch.tab.iloc[ch.stay_rows].reset_index(drop=True)

    def diff(self, a, b):
        if a not in self.tab or (b and b not in self.tab):
            print(f"WARNING: {self.name}: no scores of {a} or {b}; not read")
            return None
        return (self.tab[a] - (self.tab[b] if b else 0)).to_numpy()


def ols(y, X):
    return np.linalg.lstsq(np.c_[np.ones(len(y)), X], y, rcond=None)[0][1:]


# --- one number per animal against a trait ------------------------------------------------------------------------------------------------

def per_animal(uid, y, ok):
    d = pd.DataFrame(dict(uid=uid[ok], y=y[ok])).groupby("uid")["y"].agg(["mean", "size"])
    return d.loc[d["size"] >= 50, "mean"]


def trait_effect(y, x, Z, nb, seed):
    """Slope of y per standard deviation of x with Z fixed; interval by drawing animals, p by permuting x given Z."""
    Z = Z[:, Z.std(0) > 0]
    r = x - np.c_[np.ones(len(x)), Z] @ np.linalg.lstsq(np.c_[np.ones(len(x)), Z], x, rcond=None)[0]
    if r.std() < 1e-9:
        return None
    sd = x.std()
    e = y - np.c_[np.ones(len(y)), Z] @ np.linalg.lstsq(np.c_[np.ones(len(y)), Z], y, rcond=None)[0]
    b = lambda e, r: float(r @ e / (r @ r)) * sd
    rng, est = np.random.default_rng(seed), b(e, r)
    bs = [ols(y[i], np.c_[x[i] / sd, Z[i]])[0] for i in (rng.integers(0, len(y), len(y)) for _ in range(nb)) if x[i].std() > 0]
    null = np.array([b(e, rng.permutation(r)) for _ in range(nb)])
    return dict(effect=est, low=float(np.quantile(bs, .025)), high=float(np.quantile(bs, .975)), p=float((1 + (np.abs(null) >= abs(est)).sum()) / (nb + 1)))


def traits(R, ref, L, nb, seed):
    rows = []
    for q in L.get("traits") or []:
        for r in R.values():
            d = r.diff(q["view"], q.get("against"))
            if d is None or ref is None:
                continue
            lo, hi = q.get("days") or L.get("days") or [0, 1e9]
            y = per_animal(r.uid, d, np.isfinite(d) & (r.day >= lo) & (r.day < hi))
            base = dict(name=q["name"], ask=q.get("ask", ""), animals_of=r.name, trait=q["trait"], view=q["view"], against=q.get("against") or "")
            if not len(y):
                print(f"WARNING: {r.name}: no animal with 50 steps in days {lo}-{hi} on the collar; {q['name']} not read")
                rows.append(dict(base, n_animals=0, read=False))
                continue
            f = ref.reindex(y.index)
            first = pd.Series(r.area, r.uid).groupby(level=0).first().reindex(y.index)
            area = (first == sorted(set(first))[0]).to_numpy(float)
            other = f["male" if q["trait"] == "age" else "age"].to_numpy(float)
            x = f[q["trait"]].to_numpy(float)
            other = np.where(np.isfinite(other), other, np.nanmean(other) if np.isfinite(other).any() else 0)
            ok = np.isfinite(x)
            base["n_animals"] = int(ok.sum())
            e = trait_effect(y.to_numpy()[ok], x[ok], np.c_[area, other][ok], nb, seed) if ok.sum() >= MIN_ANIMALS else None
            rows.append(dict(base, **(e or {}), read=e is not None))
    return corrected(rows)


# --- within an animal ----------------------------------------------------------------------------------------------------------------

def covariate(r, by):
    if by == "days_on_collar":
        return r.day / 365.25
    if by.startswith("odd_"):
        c = by[4:]
        if c not in r.here or f"ay_{c}" not in r.here:
            print(f"WARNING: {r.name}: no {c} / ay_{c}; {by} not read")
            return None
        return np.abs(r.here[c].to_numpy(float) - r.here[f"ay_{c}"].to_numpy(float))
    return r.here[by].to_numpy(float) if by in r.here else None


def slope(d, x, season, uid, idx):
    """Common slope within animals, season fixed: sums per animal, so that animals can be redrawn."""
    Q = []
    for i in idx:
        Z = np.c_[np.ones(len(i)), season[i]]
        P = np.linalg.pinv(Z)
        xr, dr = x[i] - Z @ (P @ x[i]), d[i] - Z @ (P @ d[i])
        Q.append((xr @ dr, xr @ xr))
    return np.array(Q)


def within(R, L, nb, seed):
    rows, ns = [], int(L.get("n_shifts", 200))
    for q in L.get("within") or []:
        for r in R.values():
            d, x = r.diff(q["view"], q.get("against")), covariate(r, q["by"])
            if d is None or x is None:
                continue
            ok = np.isfinite(d) & np.isfinite(x)
            idx = [i for i in (np.flatnonzero(ok & (r.uid == u)) for u in np.unique(r.uid)) if len(i) >= 100 and x[i].std() > 0]
            base = dict(name=q["name"], ask=q.get("ask", ""), animals_of=r.name, by=q["by"], view=q["view"], against=q.get("against") or "", n_animals=len(idx))
            if len(idx) < MIN_ANIMALS:
                rows.append(dict(base, read=False))
                continue
            sd = np.concatenate([x[i] - x[i].mean() for i in idx]).std()
            z = x / sd
            a = 2 * np.pi * r.t.dayofyear.to_numpy() / 365.25
            S = np.c_[np.sin(a), np.cos(a)]
            Q = slope(d, z, S, r.uid, idx)
            w = draws(np.arange(len(Q)), nb, seed) @ Q
            b, rng, null = float(Q[:, 0].sum() / Q[:, 1].sum()), np.random.default_rng(seed), []
            for _ in range(ns):
                y = z.copy()
                for i in idx:
                    y[i] = np.roll(z[i], int(rng.integers(len(i) // 10, len(i) - len(i) // 10)))
                T = slope(d, y, S, r.uid, idx).sum(0)
                null.append(T[0] / T[1])
            lo, hi = np.quantile(w[:, 0] / w[:, 1], [.025, .975])
            rows.append(dict(base, effect=b, low=float(lo), high=float(hi), p=float((1 + (np.abs(null) >= abs(b)).sum()) / (ns + 1)), unit=float(sd), read=True))
    return corrected(rows)


def years(R, L, nb, seed):
    rows, done = [], set()
    for q in L.get("within") or []:
        if not q["by"].startswith("odd_") or (q["view"], q.get("against")) in done:
            continue
        done.add((q["view"], q.get("against")))
        for r in R.values():
            d = r.diff(q["view"], q.get("against"))
            odd = {c: covariate(r, c) for c in dict.fromkeys(p["by"] for p in L["within"] if p["by"].startswith("odd_"))}
            for y in np.unique(r.t.year) if d is not None else []:
                k = np.isfinite(d) & (r.t.year == y)
                if k.sum() < 100 or len(set(r.uid[k])) < 4:
                    continue
                g, ci = gain(d[k], r.uid[k], draws(r.uid[k], nb, seed))
                rows.append(dict(animals_of=r.name, year=int(y), view=q["view"], against=q.get("against") or "", gain=g, low=ci[0], high=ci[1], n_steps=int(k.sum()),
                                 n_animals=len(set(r.uid[k])), **{f"mean_{c}": float(np.nanmean(v[k])) for c, v in odd.items() if v is not None and np.isfinite(v[k]).any()}))
    return rows


# --- species ---------------------------------------------------------------------------------------------------------------------------

def between(R, L, nb, seed):
    o, rows, held = L.get("between") or {}, [], {}
    pair = o.get("pair") or []
    if len(pair) != 2 or any(p not in R for p in pair):
        return rows, held
    a, b = (R[p] for p in pair)
    for q in o.get("questions") or []:
        da, db = a.diff(q["view"], q.get("against")), b.diff(q["view"], q.get("against"))
        if da is None or db is None:
            continue
        got = {}
        for place in ["both areas"] + sorted(set(a.area) & set(b.area) - {""}):
            e = []
            for j, (r, d) in enumerate(((a, da), (b, db))):
                k = np.isfinite(d) & ((r.area == place) | (place == "both areas"))
                if q.get("only"):
                    s = steps_with(r.ch, q["only"])
                    k &= s if s is not None else False
                n = len(set(r.uid[k]))
                if n < 6 or k.sum() < 100:
                    e = None
                    break
                s = pd.DataFrame(dict(u=r.uid[k], d=d[k])).groupby("u")["d"].agg(["sum", "size"]).to_numpy(float)
                w = draws(np.arange(len(s)), nb, seed + j) @ s
                e.append((d[k].mean(), w[:, 0] / np.maximum(w[:, 1], 1), n))
            if e is None:
                rows.append(dict(name=q["name"], ask=q.get("ask", ""), place=place, read=False))
                continue
            lo, hi = np.quantile(e[0][1] - e[1][1], [.025, .975])
            rows.append(dict(name=q["name"], ask=q.get("ask", ""), place=place, **{f"gain_{pair[0]}": e[0][0], f"gain_{pair[1]}": e[1][0]}, difference=e[0][0] - e[1][0],
                             low=float(lo), high=float(hi), **{f"n_{pair[0]}": e[0][2], f"n_{pair[1]}": e[1][2]}, read=True))
            got[place] = int(lo > 0) - int(hi < 0)
        s = set(got.values())
        held[q["name"]] = dict(ask=q.get("ask", ""), larger_in=None if got.get("both areas", 0) == 0 else pair[0] if got["both areas"] > 0 else pair[1],
                               same_in_both_areas=bool(len(got) == 3 and len(s) == 1 and 0 not in s))
    return rows, held


# --- people and fate --------------------------------------------------------------------------------------------------------------------

def predicted(ch, rc, name):
    """(n, cells) probability of every drawn cell under the one-mode model ``name`` that left the animal out, or None."""
    spec, folds = rc["models"][name], ms.folds_of(ch, rc)
    if ms.plan_of(spec) or spec.get("actions") or spec.get("net") or spec.get("classes"):
        raise ValueError(f"{name}: only models with measured variables and one step")
    cols, P = ch.features(rc.get("groups") or {}, spec.get("reward")), np.zeros(ch.mask.shape)
    M = np.concatenate([ch.move[t] for t in spec["move"]], 2)
    cnt = np.maximum(ch.mask.reshape(ch.n, ch.B, ch.m).sum(2), 1)
    for f, test in enumerate(folds):
        r = ms._read(os.path.join(rc["out_dir"], "fits", f"{name}_k1_f{f}.npz"), ms._key(ch, spec, rc, 1))
        if r is None:
            print(f"WARNING: no fit of {name}, fold {f}; people and fate not read")
            return None
        p = ms._parts(r["theta"], (1, M.shape[2], len(cols), (), 0))[0]
        u = np.repeat(M[test] @ p["move"][0] - np.log(cnt[test]), ch.m, 1)
        if cols:
            u = u + ch.reward_array(cols, ~test)[0][test][:, 1:] @ p["w"][0]
        u = np.where(ch.mask[test], u, -np.inf)
        P[test] = np.exp(u - logsumexp(u, axis=1, keepdims=True))
    return P


def own_weight(s, v, shrink):
    return float(s.sum() / (v.sum() + shrink))


def people(R, L):
    """Per animal: its own weight of each variable, all steps, by day and night and per mode; plus parts reused for fate."""
    o, rows, parts = L.get("people") or {}, [], {}
    for r in R.values() if o else []:
        ch, name = r.ch, o["model"]
        P = predicted(ch, r.rc, name) if name in r.rc["models"] else None
        if P is None:
            continue
        hm = held_modes(ch, r.rc, o["modes"]) if o.get("modes") in r.tab else None
        sets = {"all": np.ones(ch.n, bool)}
        if "dark" in r.first:
            sets.update(night=r.first["dark"].to_numpy(float) > 0.5, day=r.first["dark"].to_numpy(float) <= 0.5)
        if hm is not None:
            sets.update({f"mode_{k}": hm == k for k in np.unique(hm)})
        S = {}
        for c, (col, sign) in o["columns"].items():
            if col not in ch.tab:
                print(f"WARNING: {r.name}: no {col}; left out of people")
                continue
            v = ch.tab[col].to_numpy(float) * float(sign)
            v = (v - np.nanmean(v)) / max(np.nanstd(v), 1e-9)
            x = np.nan_to_num(np.where(ch.row >= 0, v[ch.row], 0))
            e = (P * x[:, 1:]).sum(1)
            S[c] = (x[:, 0] - e, (P * x[:, 1:] ** 2).sum(1) - e ** 2)
        parts[r.name] = (S, sets, hm)
        for u in np.unique(r.uid):
            for c, (s, v) in S.items():
                w = {k: own_weight(s[g], v[g], float(o.get("shrink", 20))) for k, m in sets.items() for g in [m & (r.uid == u)] if g.sum() >= 30}
                rows.append(dict(animals_of=r.name, uid=u, area=r.area[r.uid == u][0], variable=c, n_steps=int((r.uid == u).sum()), **w))
    return rows, parts


def cox(time, event, x, strata):
    """(log hazard ratio, standard error) of one variable; ties after Breslow; each stratum has its own baseline."""
    b, info = 0.0, np.nan
    for _ in range(50):
        g = info = 0.0
        for s in np.unique(strata):
            k = strata == s
            t, d, z = time[k], event[k], x[k]
            for i in np.flatnonzero(d):
                a = t >= t[i]
                w = np.exp(b * z[a])
                m = (w @ z[a]) / w.sum()
                g += z[i] - m
                info += (w @ z[a] ** 2) / w.sum() - m ** 2
        g, info = g - 0.05 * b, info + 0.05                                # a weak pull to 0 keeps small samples finite
        step = np.clip(g / info, -1, 1)
        b += step
        if abs(step) < 1e-7:
            break
    return float(b), float(1 / np.sqrt(info))


def fate(R, ref, parts, L, nb, seed):
    o, rows = L.get("fate") or {}, []
    if not o or ref is None or not parts:
        return rows
    late, D = float(o.get("drop_last_days", 14)), []
    for name, (S, sets, hm) in parts.items():
        r = R[name]
        for u in np.unique(r.uid):
            if u not in ref.index or pd.isna(ref.loc[u, "on"]) or pd.isna(ref.loc[u, "off"]):
                continue
            a = ref.loc[u]
            span = (a["off"] - a["on"]).total_seconds() / 86400
            k = (r.uid == u) & (r.day < span - late)
            if k.sum() < 50:
                continue
            e = dict(uid=u, kind=f"{name}", time=span, death=a["death"])
            for c, (s, v) in S.items():
                e[f"weight_{c}"] = own_weight(s[k], v[k], float(L["people"].get("shrink", 20)))
                for part in ("night", "day"):
                    g = k & sets.get(part, np.zeros(len(k), bool))
                    e[f"weight_{c}_{part}"] = own_weight(s[g], v[g], float(L["people"].get("shrink", 20))) if g.sum() >= 30 else np.nan
            if hm is not None:
                e["share_moving_mode"] = float((hm[k] == hm.max()).mean())
            D.append(e)
    D = pd.DataFrame(D)
    if D.empty:
        return rows
    ent = float(o.get("entry_days", 60))
    D = D[D["time"] > ent].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    for cause in ("people", "predators"):
        ev = D["death"].isin([str(x) for x in o.get(cause) or []]).to_numpy()
        for c in [x for x in D if x.startswith(("weight_", "share_"))]:
            x, k = D[c].to_numpy(float), D[c].notna().to_numpy()
            base = dict(cause=cause, variable=c, n_animals=int(k.sum()), n_deaths=int((ev & k).sum()))
            if (ev & k).sum() < int(o.get("min_events", 5)) or x[k].std() == 0:
                rows.append(dict(base, read=False))
                continue
            z, st, t, e = x[k].copy(), D["kind"].to_numpy()[k], D["time"].to_numpy(float)[k], ev[k]
            for s in np.unique(st):                                       # compared within a species
                z[st == s] = (z[st == s] - z[st == s].mean()) / max(z[st == s].std(), 1e-9)
            b, se = cox(t, e, z, st)
            null = []
            for _ in range(min(nb, 500)):
                y = z.copy()
                for s in np.unique(st):
                    y[st == s] = rng.permutation(y[st == s])
                null.append(cox(t, e, y, st)[0])
            rows.append(dict(base, hazard_ratio=float(np.exp(b)), low=float(np.exp(b - 1.96 * se)), high=float(np.exp(b + 1.96 * se)),
                             p=float((1 + (np.abs(null) >= abs(b)).sum()) / (len(null) + 1)), read=True))
    return corrected(rows)


# --- modes across species --------------------------------------------------------------------------------------------------------------------

def profile(r, model, cols):
    """(modes x variables) mean of each variable in each mode minus the animal's own mean, in standard deviations."""
    hm = held_modes(r.ch, r.rc, model)
    if hm is None:
        return None, []
    f, go = r.first, r.ch.bin > 0
    X = {"moves": go.astype(float), "km": np.where(go, np.log(np.clip(np.hypot(*_km(r)), 0.05, None)), np.nan)}
    X.update({c: (f if c in ("dark", "season_sin", "season_cos") else r.here)[c].to_numpy(float) for c in cols if c in f})
    K, out = int(model.rsplit("_k", 1)[1]), {}
    for c, v in X.items():
        s = pd.Series(v)
        z = (s - s.groupby(r.uid).transform("mean")).to_numpy()
        sd = np.nanstd(z)
        if sd > 0:
            out[c] = [float(np.nanmean(z[hm == k]) / sd) if np.isfinite(z[hm == k]).any() else np.nan for k in range(K)]
    return pd.DataFrame(out), [float((hm == k).mean()) for k in range(K)]


def _km(r):
    f, k = r.first, np.cos(np.deg2rad(r.first["lat_start"].to_numpy(float)))
    return (f["latitude"] - f["lat_start"]).to_numpy(float) * 111.195, (f["longitude"] - f["lon_start"]).to_numpy(float) * 111.195 * k


def profiles(R, L):
    from scipy.optimize import linear_sum_assignment
    o, rows, out = L.get("profiles") or {}, [], {}
    names = list(R)
    for m in o.get("models") or []:
        got = {}
        for n, r in R.items():
            if m not in r.tab:
                print(f"WARNING: {n}: no scores of {m}; no profile")
                continue
            p, share = profile(r, m, o.get("columns") or [])
            if p is not None:
                got[n] = p
                rows += [dict(animals_of=n, model=m, mode=k, share=share[k], **p.iloc[k].to_dict()) for k in range(len(p))]
        if len(names) == 2 and len(got) == 2:
            a, b = (got[n] for n in names)
            c = [x for x in a if x in b and np.isfinite(a[x]).all() and np.isfinite(b[x]).all()]
            if len(c) < 4:
                continue
            C = np.nan_to_num(np.corrcoef(a[c].to_numpy(), b[c].to_numpy())[:len(a), len(a):])
            i, j = linear_sum_assignment(-C)
            opp = [x for x in c if all(a[x][p] * b[x][q] < 0 and min(abs(a[x][p]), abs(b[x][q])) > 0.1 for p, q in zip(i, j))]
            out[m] = dict(pairs=[f"{names[0]} {p} = {names[1]} {q}" for p, q in zip(i, j)], correlation=[float(C[p, q]) for p, q in zip(i, j)], opposite_in=opp)
    return rows, out


# --- all -----------------------------------------------------------------------------------------------------------------------------------

def read(cfg):
    L = cfg["readings"]
    nb, seed, ref, R = int(L.get("n_boot", 1000)), int(L.get("seed", 0)), reference(L.get("reference_csv")), {}
    for n, p in L["runs"].items():
        if not os.path.exists(p):
            print(f"WARNING: no config {p}; {n} left out")
            continue
        r = Run(n, p, ref, L.get("area"))
        if r.ch is not None:
            R[n] = r
    if not R:
        print("STOP: no run with scores")
        return None
    out = dict(traits=traits(R, ref, L, nb, seed), within=within(R, L, nb, seed), years=years(R, L, nb, seed))
    out["between"], held = between(R, L, nb, seed)
    out["people"], parts = people(R, L)
    out["fate"] = fate(R, ref, parts, L, nb, seed)
    out["profiles"], match = profiles(R, L)
    od = L["out_dir"]
    os.makedirs(od, exist_ok=True)
    for k, v in out.items():
        p = os.path.join(od, f"readings_{k}.csv")
        if v:
            pd.DataFrame(v).to_csv(p, index=False, float_format="%.4f")
        elif os.path.exists(p):
            os.remove(p)                                                  # not from an earlier, fuller run
    s = dict(between=held, modes_across_species=match, animals={n: len(set(r.uid)) for n, r in R.items()},
             clear={k: [f"{r.get('name') or r.get('cause')}: {r.get('animals_of') or r.get('variable')}" for r in out[k] if r.get("p_corrected", 1) < 0.05]
                    for k in ("traits", "within", "fate")},
             not_read={k: sum(not r.get("read", True) for r in out[k]) for k in ("traits", "within", "between", "fate")},
             reading="held-out fits read against age, time, species and fate; few animals, no causes; clear = corrected p below 0.05")
    p = os.path.join(od, "readings.json")
    with open(p + ".tmp", "w") as f:
        json.dump(s, f, indent=1, default=float)
    os.replace(p + ".tmp", p)
    print(json.dumps(s, indent=1, default=float))
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    with open(ap.parse_args(argv).yaml) as f:
        if read(yaml.safe_load(f)) is None:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
