"""
Which parts of a movement model stop working in an unusual run of years?

    python -m naturenet.models.irl.year_shift folds|read|body -y config/irl/nes_heatwave.yaml

folds   Every model is trained on trips before the run only. The usual years are cut into blocks of neighbouring years; a fold leaves one
        block out and is tested on that block, on the run (``event``) and on the years after it (``after``). So all three groups are new
        animals in new years for the same model, with the same amount of training. Animals of the left-out block leave the training;
        trips of the run and after it are used only when the animal has no trip before the run.
read    A part of the model = the gain of one model over the same model without that part, per trip (``parts``). Plain scores are not
        compared between years, since some years are simply easier to predict.
body    What the animals did (``facts``): length, distance, date, time per movement state, fat and weight, in the same three groups. Also
        two corrections of plans 09e and 09f: total gain instead of a rate per day, and births as a control for the movement states.

Reading, set before the run (``reads``), for every part and trip type:
  broke in these years   smaller gain than in usual years and than in later years, both intervals below 0, and years drawn at random
                         rarely show as much (q < ``max_q``)
  changed and stayed     smaller than in usual years, interval below 0, and later years are smaller too, interval below 0
  not clearly different  everything else. With few animals this is not evidence of no change: see the intervals.
  stronger ...           the same with the other sign
A part holds only when every number of states reads the same. chance: as many years drawn from all years, every possible draw; runs_as_far:
how many of the other runs of neighbouring years are as far from the rest, a stricter look, as neighbouring years are alike. Three years
are one event: nothing here shows that heat was the cause. "Stayed" has no guard for the number of questions; the other
readings do.

Config (``year_shift`` in the destination yaml): event, after, block_years, parts, facts, max_q, windows, body. Writes to
<out_dir>: year_shift_parts.csv, _windows.csv, _course.csv, _simulated.csv, _facts.csv, _body.csv and year_shift_summary.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd

from . import destination_reward as dr
from . import run_cell_reward as rc
from ...telemetry.provenance import code_versions, now_utc
from ...telemetry.rhythms import bh

PERIODS = ("usual", "event", "after")


def years(v):
    """[2014, 2016] or 'first-last' -> set of years."""
    return set(range(int(v[0]), int(v[-1]) + 1))


def period(y, o):
    y, e, a = np.asarray(y, int), years(o["event"]), years(o["after"])
    return np.where(y < min(e), "usual", np.where(np.isin(y, list(e)), "event", np.where(np.isin(y, list(a)), "after", "")))


# ---------------------------------------------------------------- folds

def folds(cfg):
    o = cfg["destination"]["year_shift"]
    split = cfg["destination"]["splits"][0]
    sp = cfg["splits"][split]
    p, n = sp["folds_csv"], int(sp["folds"])
    s = pd.read_parquet(rc.steps_path(cfg))
    s = s[s["rep"] == 0]
    if "trip_year" not in s:
        s["trip_year"] = (pd.to_datetime(s["time_start"]) - pd.to_timedelta(s["trip_day"], unit="D")).dt.year
    t = s.sort_values(["uid", "time_start"]).groupby("uid").first()[["group_id", "trip_year", "pm"]]
    t["group_id"], t["period"] = t["group_id"].astype(str), period(t["trip_year"], o)
    u = t["period"] == "usual"
    ys = sorted(t.loc[u, "trip_year"].unique())
    if len(ys) < n:
        raise SystemExit(f"STOP: {len(ys)} usual years for {n} folds")
    block = {y: k for k, b in enumerate(np.array_split(ys, n)) for y in b}
    t["block"] = t["trip_year"].map(block).where(u)
    new = t["period"].isin(["event", "after"]) & ~t["group_id"].isin(set(t.loc[u, "group_id"]))
    for k in range(n):
        te = u & (t["block"] == k)
        tr = u & ~te & ~t["group_id"].isin(set(t.loc[te, "group_id"]))
        t[sp["columns"].format(fold=k)] = np.where(tr, 0.0, np.where(te | new, 1.0, np.nan))
        print(f"fold {k}: years {[int(y) for y in ys if block[y] == k]} left out; {int(tr.sum())} training trips, tested on {int(te.sum())} of usual years, "
              f"{int((new & (t['period'] == 'event')).sum())} of {min(years(o['event']))}-{max(years(o['event']))}, {int((new & (t['period'] == 'after')).sum())} after")
    text = t.rename_axis("uid").reset_index().to_csv(index=False)
    if os.path.exists(p):
        with open(p) as f:
            if f.read() == text:
                print(f"exists: {p}")
                return
        raise SystemExit(f"STOP: {p} was made from other trips or settings; fits may depend on it. Move {os.path.dirname(p)} away to start again")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as f:
        f.write(text)
    os.replace(p + ".tmp", p)
    print(f"-> {p}")


# ---------------------------------------------------------------- the comparison

def contrast(d, o, n=2000, controls=()):
    """Mean of ``v`` per trip in the event less usual and less later years. d: uid, group, trip_year, v (and controls). None when too few."""
    d = d.dropna(subset=["v", *controls]).copy()
    d["p"] = period(d["trip_year"], o)
    d = d[d["p"] != ""]
    least = int(o.get("min_trips", 8))
    N = {p: int((d["p"] == p).sum()) for p in PERIODS}
    if min(N["usual"], N["event"]) < least:
        return None
    v = d["v"].to_numpy(float)
    if controls:
        X = np.column_stack([np.ones(len(d)), *(d[c].to_numpy(float) for c in controls)])
        v = v - X @ np.linalg.lstsq(X, v, rcond=None)[0] + v.mean()
    out = {f"{p}_mean": v[(d["p"] == p).to_numpy()].mean() if N[p] else np.nan for p in PERIODS}
    out.update({f"{p}_trips": N[p] for p in PERIODS})
    g, rng = pd.factorize(d["group"])[0], np.random.default_rng(0)
    W = rng.multinomial(g.max() + 1, np.ones(g.max() + 1) / (g.max() + 1), n)[:, g].astype(float)
    B = {}
    for p in PERIODS:
        m = (d["p"] == p).to_numpy()
        B[p] = (W[:, m] @ v[m]) / np.where(W[:, m].sum(1) > 0, W[:, m].sum(1), np.nan) if N[p] else np.full(n, np.nan)
    for name, a, b in (("event_less_usual", "event", "usual"), ("event_less_after", "event", "after"), ("after_less_usual", "after", "usual")):
        ok = min(N[a], N[b]) >= least
        out[name] = out[f"{a}_mean"] - out[f"{b}_mean"] if ok else np.nan
        out[name + "_low"], out[name + "_high"] = np.nanquantile(B[a] - B[b], [.025, .975]) if ok else (np.nan, np.nan)
    # years are the unit here: every other choice of as many years, against the rest
    q = d.assign(v=v).groupby("trip_year")["v"].agg(["sum", "size"])
    ev = [y for y in q.index if y in years(o["event"])]
    S, C = q["sum"].to_numpy(), q["size"].to_numpy()

    def far(ix):
        a, c = S[list(ix)].sum(), C[list(ix)].sum()
        return a / c - (S.sum() - a) / (C.sum() - c)
    seen = far([q.index.get_loc(y) for y in ev])
    null = np.array([far(ix) for ix in itertools.combinations(range(len(q)), len(ev))])
    out["event_less_rest"], out["p_chance"] = seen, float(np.mean(np.abs(null) >= abs(seen) - 1e-12))
    runs = [far(range(a, a + len(ev))) for a in range(len(q) - len(ev) + 1) if set(q.index[a:a + len(ev)]) != set(ev)]
    out["runs_as_far"], out["runs"] = int(np.sum(np.abs(runs) >= abs(seen) - 1e-12)), len(runs)
    return out


def reads(r, max_q):
    for sign, a, b in ((1, "broke in these years", "changed and stayed"), (-1, "stronger in these years", "stronger and stayed")):
        def below(c):
            return sign * r[c] < 0 and sign * (r[c + "_high"] if sign > 0 else r[c + "_low"]) < 0
        if below("event_less_usual") and below("event_less_after") and r["q"] < max_q:
            return a
        if below("event_less_usual") and below("after_less_usual"):
            return b
    return "not clearly different"


# ---------------------------------------------------------------- reading

def scores(cfg, k, split, names, ending=".parquet"):
    """All folds of the models that are finished in every fold."""
    n, out = int(cfg["splits"][split]["folds"]), {}
    for m in names:
        p = [os.path.join(dr.model_dir(cfg, k, split, f), m + ending) for f in range(n)]
        if all(os.path.exists(q) for q in p):
            d = pd.concat([pd.read_parquet(q).assign(fold=f) for f, q in enumerate(p)], ignore_index=True)
            d["uid"], d["pm"] = d["uid"].astype(str), (d["pm"].astype(float) > 0.5).astype(int)
            if "converged" in d and not d["converged"].all():
                print(f"WARNING: {k} states, {m}: not converged in folds {sorted(d.loc[~d['converged'].astype(bool), 'fold'].unique().tolist())}")
            out[m] = d
        else:
            print(f"WARNING: {k} states: {m} is not finished in every fold; left out")
    return out


def per_trip(d, col):
    """Mean per trip: over the steps of a fold first, then over folds (usual trips have one fold, the others all)."""
    i = ["uid", "group", "trip_year", "pm"]
    return d.groupby([*i, "fold"])[col].mean().groupby(i).mean().rename("v").reset_index()


def tidy(rows, o, primary=None):
    """q over the questions asked (per number of states), and the reading of every row."""
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["primary"] = True if primary is None else t[primary]
    t["q"] = np.nan
    for _, i in t[t["primary"]].groupby("states", dropna=False).groups.items():
        t.loc[i, "q"] = bh(t.loc[i, "p_chance"])
    t["reads"] = [reads(r, float(o.get("max_q", 0.05))) if r["primary"] else "" for _, r in t.iterrows()]
    return t


def read(cfg):
    c = cfg["destination"]
    o, split, types = c["year_shift"], c["splits"][0], {0: "short", 1: "long"}
    parts, out = o["parts"], c["out_dir"]
    use = sorted({m for v in parts.values() for m in v[:2]})
    edges = [float(x) for x in o.get("windows", [0, 12, 30, 60, 120])] + [np.inf]
    P, win, course, sim = [], [], [], []
    for k in c["states"]:
        D = scores(cfg, k, split, use)
        for name, (m, ref, *more) in parts.items():
            if m not in D or ref not in D:
                continue
            j = D[m].merge(D[ref][["stratum_id", "fold", "logp"]], on=["stratum_id", "fold"], suffixes=("", "_ref"))
            if len(j) < len(D[m]):
                print(f"WARNING: {k} states, {name}: {len(D[m]) - len(j)} steps without a partner")
            j["gain"] = j["logp"] - j["logp_ref"]
            for pm, x in j.groupby("pm"):
                r = contrast(per_trip(x, "gain"), o)
                if r:
                    P.append(dict(part=name, trips=types[pm], states=k, model=m, reference=ref, asked="check" not in more, **r))
                x = x.assign(window=pd.cut(x["trip_day"], edges, right=False))
                for w, y in x.groupby("window", observed=True):
                    r = contrast(per_trip(y, "gain"), o)
                    if r:
                        win.append(dict(part=name, trips=types[pm], states=k, from_day=w.left, to_day=w.right, **r))
        for m in o.get("course_models", []):                      # where the move expected from the model misses, by direction
            if m not in D:
                continue
            d = D[m].assign(window=pd.cut(D[m]["trip_day"], edges, right=False))
            for side in ("north", "east"):
                d["miss"] = d[f"{side}_seen"] - d[f"{side}_km"]
                for (pm, w), y in d.groupby(["pm", "window"], observed=True):
                    r = contrast(per_trip(y, "miss"), o)
                    if r:
                        course.append(dict(model=m, trips=types[pm], states=k, side=side, from_day=w.left, to_day=w.right, **r))
        got = {}
        for m in o.get("simulated", []):
            if "_aim_" in m:
                got.update(scores(cfg, k, split, [m], ".sim.parquet"))
            else:
                x = scores(cfg, k, split, ["simulated"]).get("simulated")
                if x is not None and m in set(x["model"]):
                    got[m] = x[x["model"] == m]
        for m, d in got.items():
            for (pm, day), y in d[d["day"] > 0].groupby(["pm", "day"]):
                for what in ("energy_km", "lat_error", "lon_error", "home_error_km"):
                    r = contrast(per_trip(y, what), o)
                    if r:
                        sim.append(dict(model=m, trips=types[pm], states=k, day=day, quantity=what, **r))
    if not P:
        raise SystemExit("STOP: no part has all its folds")
    P = tidy(P, o, "asked")
    P["kept_share"] = (P["event_mean"] / P["usual_mean"]).where(P["usual_mean"] > 0)
    P.to_csv(os.path.join(out, "year_shift_parts.csv"), index=False, float_format="%.5f")
    for n, v in (("windows", win), ("course", course), ("simulated", sim)):
        if v:
            pd.DataFrame(v).to_csv(os.path.join(out, f"year_shift_{n}.csv"), index=False, float_format="%.5f")
    res = {}
    for (name, tr), x in P[P["primary"]].groupby(["part", "trips"], sort=False):
        said = {int(r["states"]): r["reads"] for _, r in x.iterrows()}
        res[f"{name}, {tr}"] = dict(by_states=said, holds=next(iter(said.values())) if len(said) == len(c["states"]) and len(set(said.values())) == 1 else "depends on the number of states or is unfinished")
    with open(os.path.join(out, "year_shift_summary.json.tmp"), "w") as f:
        json.dump(dict(parts=res, settings=o, created=now_utc(), code_versions=code_versions()), f, indent=1)
    os.replace(os.path.join(out, "year_shift_summary.json.tmp"), os.path.join(out, "year_shift_summary.json"))
    show(P, ["part", "trips", "states"])


def show(t, first):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print(t[[*first, "usual_mean", "event_mean", "after_mean", "event_less_usual", "event_less_usual_low", "event_less_usual_high", "event_less_after",
             "p_chance", "q", "runs_as_far", "runs", "event_trips", "reads"]].round(4).to_string(index=False))


# ---------------------------------------------------------------- what the animals did

def body(cfg):
    from ...telemetry.body_condition import related
    c = cfg["destination"]
    o, split, n = c["year_shift"], c["splits"][0], int(cfg["splits"][c["splits"][0]]["folds"])
    b, rows, tests = o["body"], [], []
    t = pd.read_csv(b["trips_csv"], dtype={"uid": str, "group": str}).set_index("uid")
    w = None
    if b.get("weighed_csv") and os.path.exists(b["weighed_csv"]):
        w = pd.read_csv(b["weighed_csv"], dtype={"uid": str, "group": str}).set_index("uid")
        t = t.join(w[["leave_kg", "own_gain", "has_pup", "wean_kg", "kg_day"]])
    else:
        print(f"WARNING: no weighed trips ({b.get('weighed_csv')}); weight left out")
    for k in c["states"]:                                         # modes fitted on usual years, read in all trips
        p = [os.path.join(dr.model_dir(cfg, k, split, f), "phases.parquet") for f in range(n)]
        if not all(os.path.exists(q) for q in p):
            print(f"WARNING: {k} states: phases of some folds missing; left out")
            continue
        d = pd.concat([pd.read_parquet(q) for q in p], ignore_index=True)
        d["uid"] = d["uid"].astype(str)
        d = d[d["model"] == "hmm"]
        t[f"slow_share_{k}"] = d.groupby(["uid", "fold"])["p0"].mean().groupby("uid").mean()
    for f in o["facts"]:
        x, ctl = f["column"], f.get("controls", [])
        if x not in t or not set(ctl) <= set(t):
            print(f"WARNING: fact {x} left out: not in the tables")
            continue
        q = t[t["returned"].astype(bool)] if f.get("returned", True) else t
        for pm, y in q.groupby("pm"):
            r = contrast(y.assign(v=y[x]).reset_index(), o, controls=ctl)
            if r:
                rows.append(dict(fact=f.get("name", x), trips="long" if pm else "short", states=np.nan, controls=", ".join(ctl), asked=bool(f.get("asked", True)), **r))
    F = tidy(rows, o, "asked")
    F["reads"] = F["reads"].replace({"broke in these years": "lower in these years", "changed and stayed": "lower and stayed",
                                     "stronger in these years": "higher in these years", "stronger and stayed": "higher and stayed"})
    F.drop(columns="states").to_csv(os.path.join(c["out_dir"], "year_shift_facts.csv"), index=False, float_format="%.5f")
    show(F, ["fact", "trips"])
    # corrections of 09e and 09f: chosen after those results were seen, so descriptions, not new tests
    ret, c2 = t[t["returned"].astype(bool)], dict(n_permutations=int(b.get("n_permutations", 1000)), min_trips=int(b.get("min_trips", 25)))
    long = ret[ret["pm"] == 1]

    def add(*a, **k):
        if all(x in ret for x in (a[1], a[2], *a[3])):
            tests.append(related(*a, c2, "correction", False, k["what"]))
    add(long, "rate", "pup", ["start"], what="drift rate per day, gave birth (as in 09e)")
    add(long, "gain", "pup", ["start"], what="drift rate over the whole trip, gave birth")
    add(long, "length", "pup", [], what="trip length, gave birth")
    add(long, "own_gain", "has_pup", ["leave_kg"], what="own weight gained over the whole trip, gave birth")
    add(ret, "loyalty", "gain", ["start", "off_others"], what="keeps to its own route, fattens more over the whole trip")
    for k in (3, 4):
        p = [os.path.join(b["phases_dir"], f"k{k}", "animal", f"fold{f}", "phases.parquet") for f in range(5)]
        if w is None or not all(os.path.exists(q) for q in p):
            print(f"WARNING: {k} states: no phases of plan 09e or no weights; its correction left out")
            continue
        d = pd.concat([pd.read_parquet(q) for q in p], ignore_index=True)
        for m, x in d.groupby("model"):
            u = ret.join(x.assign(uid=x["uid"].astype(str)).groupby("uid")["p0"].mean().rename("slow"))
            u = u[u["has_pup"].notna()]                           # the same trips with and without the control
            for ctl, say in ((["leave_kg", "length"], "births ignored"), (["leave_kg", "length", "has_pup"], "births taken out")):
                tests.append(related(u, "slow", "kg_day", ctl, c2, "correction", False, f"{k} states, {m}: time in the slow state, own weight gain; {say}"))
    tests = pd.DataFrame([x for x in tests if x])
    if len(tests):
        tests.drop(columns="primary").to_csv(os.path.join(c["out_dir"], "year_shift_body.csv"), index=False, float_format="%.5f")
        print(tests[["quantity", "estimate", "low", "high", "p_chance", "trips", "animals"]].round(3).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["folds", "read", "body"])
    ap.add_argument("-y", "--yaml", required=True)
    a = ap.parse_args(argv)
    cfg = dr.load(a.yaml)
    os.makedirs(cfg["destination"]["out_dir"], exist_ok=True)
    {"folds": folds, "read": read, "body": body}[a.stage](cfg)


if __name__ == "__main__":
    main()
