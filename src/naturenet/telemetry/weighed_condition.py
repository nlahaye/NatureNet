"""
Body condition from weighed animals beside the one from drift rates: links a published table of weights to tracked trips and repeats the
trip tests of telemetry.body_condition with kilograms.

    python -m naturenet.telemetry.weighed_condition link|tests|models -y config/telemetry/weighed_condition_nes.yaml

link    The table (Dryad 10.7291/D1K099) names animals by database number, the tracks by tag code, and some codes look like numbers of
        other animals: never join on the name. Both list a breeding season in the order of deployment, so the two lists are aligned in
        order, each pair weighed by trip length, age and whether there was a pup. A pair is kept with probability >= ``min_p`` over all
        alignments, trip length within ``max_days`` of the usual difference of that season, and no other age. Checked with what the
        alignment never sees: one animal keeps one number over its trips, and ``known_csv`` (numbers found from birth records).
tests   Long trips. Does drift rate measure condition (valid)? Then start, route, pup and warm as in body_condition.
models  After plan 09e: do animals that spend more of the trip in a movement state, or in places of high reward, gain more weight?

Own gain = weight gained less the birth weight of the pup (the season's mean where a pup was not weighed), per day of the track. Weights
at departure and arrival were themselves worked back from weights some days apart. Associations only.

Config: see config/telemetry/weighed_condition_nes.yaml. Writes weighed_links.csv, weighed_links.json, weighed_condition.csv,
weighed_condition_trips.csv, weighed_condition_summary.json, weighed_models.csv.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from .body_condition import load, loyalty, related, warm
from .provenance import code_versions, now_utc
from .rhythms import bh


def write_json(path, d):
    with open(path + ".tmp", "w") as f:
        json.dump(dict(d, created=now_utc(), code_versions=code_versions()), f, indent=1)
    os.replace(path + ".tmp", path)


# ---------------------------------------------------------------- link

def align(S, skip_trip=-2.0, skip_row=-2.5):
    """Probability that trip i and row j are a pair, over all alignments that keep both orders. S: log evidence of every pair."""
    n, m = S.shape

    def forward(S):
        F = np.full((n + 1, m + 1), -np.inf)
        F[0, 0] = 0.0
        for i in range(n + 1):
            for j in range(m + 1):
                v = [F[i, j]]
                if i:
                    v.append(F[i - 1, j] + skip_trip)
                if j:
                    v.append(F[i, j - 1] + skip_row)
                if i and j:
                    v.append(F[i - 1, j - 1] + S[i - 1, j - 1])
                F[i, j] = np.logaddexp.reduce(v)
        return F
    F, B = forward(S), forward(S[::-1, ::-1])[::-1, ::-1]
    return np.exp(F[:-1, :-1] + S + B[1:, 1:] - F[-1, -1])


def evidence(u, v, off):
    """Log odds of trips u and rows v: length (days, usual difference off), birth year, pup. Missing values say nothing."""
    d = u["days"].to_numpy(float)[:, None] - v["TripLength"].to_numpy(float)[None] - off
    usual = np.nanmean(np.abs(d) < 2) / 4 if np.isfinite(d).any() else 0.1
    S = np.nan_to_num(np.log(0.9 * np.exp(-0.5 * (d / 0.8) ** 2) / 2.0 + 0.1 * np.exp(-np.abs(d) / 6) / 12 + 1e-4) - np.log(max(usual, 1e-3)))
    b = u["born"].to_numpy(float)[:, None] - (v["BreedYear"] - v["Age"]).to_numpy(float)[None]
    S += np.where(np.isfinite(b), np.where(b == 0, np.log(0.96 / 0.13), np.log(0.04 / 0.87)), 0)
    p = u["had_pup"].to_numpy(float)[:, None] - v["HasPup"].to_numpy(float)[None]
    return S + np.where(np.isfinite(p), np.where(p == 0, np.log(0.97 / 0.7), np.log(0.03 / 0.3)), 0), d, b


def trips(c):
    m = pd.read_csv(c["metadata_csv"], encoding="latin1").drop_duplicates("Deployment_ID")
    m = m[m["Deployment_Trip"] == "PM"].sort_values("Deployment_ID")
    a, e = (pd.to_datetime(m[f"Deployment_{k}_Datetime"], errors="coerce") for k in ("Departure", "Arrival"))
    year = a.dt.year.fillna(pd.to_numeric(m["Deployment_ID"].astype(str).str[:4], errors="coerce"))
    return pd.DataFrame(dict(deployment=m["Deployment_ID"].astype(str), animal=m["Animal_ID"].astype(str).str.split().str.join(" "), season=year.astype(int) + 1,
                             days=(e - a).dt.total_seconds() / 86400, born=pd.to_numeric(m["Animal_BirthYear"], errors="coerce"),
                             had_pup=m["Animal_HadPup"].astype(str).str.strip().str.upper().str[:1].map({"Y": 1.0, "N": 0.0}))).reset_index(drop=True)


def link(c):
    t, w = trips(c), pd.read_csv(c["weights_csv"])
    w["row"] = np.arange(len(w))
    min_p, far, rows = float(c.get("min_p", 0.95)), float(c.get("max_days", 2)), []
    for y, v in w.groupby("BreedYear", sort=True):
        u, off = t[t["season"] == y], 0.0
        if u.empty:
            continue
        for _ in range(3):                                                  # usual difference of the season, from the pairs found with it
            S, d, b = evidence(u, v, off)
            if _ == 0:                                                      # first pass: order, age and pup only
                S = evidence(u.assign(days=np.nan), v, 0)[0]
            p = align(S)
            i, j = np.nonzero((p > 0.5) & np.isfinite(d))
            if len(i) < 3:
                break
            off += np.median(d[i, j])
        S, d, b = evidence(u, v, off)
        p = align(S)
        for i, j in zip(*np.nonzero(p > 0.5)):
            rows.append(dict(u.iloc[i][["deployment", "animal", "season", "days", "had_pup"]], number=int(v["AnimalID"].iloc[j]), row=int(v["row"].iloc[j]), p=p[i, j],
                             days_off=d[i, j], season_off=off, age_known=bool(np.isfinite(b[i, j])), age_same=bool(b[i, j] == 0)))
    r = pd.DataFrame(rows)
    r["kept"] = (r["p"] >= min_p) & (r["days_off"].abs() <= far) & (r["age_same"] | ~r["age_known"])
    k = r[r["kept"]]
    bad = k.groupby("animal")["number"].transform("nunique") > 1            # two codes for one number is a new tag, not an error
    many = k.groupby("animal")["number"].agg(["size", "nunique"]).query("size > 1")
    out = dict(trips=len(t[t["season"].isin(w["BreedYear"])]), rows=len(w), rows_with_gain=int(w["MassGain"].notna().sum()), kept=int(len(k)),
               animals_with_several_trips=len(many), of_these_one_number=int((many["nunique"] == 1).sum()), dropped_for_two_numbers=int(bad.sum()),
               numbers_with_two_codes=int((k.groupby("number")["animal"].nunique() > 1).sum()))
    if c.get("known_csv") and os.path.exists(c["known_csv"]):
        g = pd.read_csv(c["known_csv"])
        g = g[g["accepted"]].assign(animal=lambda q: q["animal"].astype(str).str.split().str.join(" ")).set_index("animal")["archive_id"]
        q = k[["animal", "number"]].drop_duplicates().assign(g=lambda q: q["animal"].map(g)).dropna()
        out.update(known_animals=len(q), known_same=int((q["number"] == q["g"]).sum()))
    r.loc[bad[bad].index, "kept"] = False
    r = r.merge(w.drop(columns=["AnimalID", "BreedYear", "Recovered"]), on="row")
    q = c.get("pups_csv")
    if q and os.path.exists(q):
        q = pd.read_csv(q).dropna(subset=["AnimalID"]).drop_duplicates(["AnimalID", "BreedYear"])
        r = r.merge(q[["AnimalID", "BreedYear", "PupBirthMass", "PupSex", "WeanMass"]].rename(columns=dict(AnimalID="number", BreedYear="season")), on=["number", "season"], how="left")
    else:
        print(f"WARNING: no pup weights ({q}); own gain uses {c.get('pup_kg', 36)} kg for every pup")
        r = r.assign(PupBirthMass=np.nan, PupSex=None, WeanMass=np.nan)
    k = r[r["kept"]]
    out.update(kept_with_gain=int(k["MassGain"].notna().sum()), kept_with_weaned_pup=int(k["WeanMass"].notna().sum()), pup_same=int((k["had_pup"] == k["HasPup"]).sum()),
               pup_known=int((k["had_pup"].notna() & k["HasPup"].notna()).sum()))
    os.makedirs(c["out_dir"], exist_ok=True)
    r.sort_values("deployment").to_csv(os.path.join(c["out_dir"], "weighed_links.csv"), index=False, float_format="%.4f")
    write_json(os.path.join(c["out_dir"], "weighed_links.json"), out)
    print(json.dumps(out, indent=1))
    n = out.get("known_animals", 0)
    if (len(many) and out["of_these_one_number"] < 0.95 * len(many)) or (n and out["known_same"] < 0.95 * n):
        raise SystemExit("STOP: the links do not agree with the checks; do not use them")


# ---------------------------------------------------------------- tests

def weighed(c):
    """Steps and trips of body_condition with the weights of the linked long trips."""
    s, t, step = load(c)
    r = pd.read_csv(os.path.join(c["out_dir"], "weighed_links.csv"), dtype=dict(deployment=str))
    r = r[r["kept"]].set_index("deployment")
    pup = r["PupBirthMass"].fillna(r.groupby("season")["PupBirthMass"].transform("mean")).fillna(float(c.get("pup_kg", 36))).where(r["HasPup"] == 1, 0.0)
    r["own_gain"] = (r["MassGain"] - pup).where(r["HasPup"].notna())
    dep = t.index.str.extract(r"(\d{7})")[0]
    q = r.reindex(dep)
    for a, b in (("leave_kg", "DepartWt"), ("arrive_kg", "ArriveWt"), ("own_gain", "own_gain"), ("gain_kg", "MassGain"), ("has_pup", "HasPup"), ("pup_birth_kg", "PupBirthMass"),
                 ("wean_kg", "WeanMass"), ("days", "days")):
        t[a] = q[b].to_numpy(float)
    t["pup_male"] = q["PupSex"].map({"M": 1.0, "F": 0.0}).to_numpy(float)
    t["kg_day"], t["all_kg_day"] = t["own_gain"] / t["days"], t["gain_kg"] / t["days"]
    t.loc[t["pm"] != 1, ["leave_kg", "arrive_kg", "kg_day", "all_kg_day", "wean_kg"]] = np.nan
    print(f"{int(t['kg_day'].notna().sum())} tracked long trips with a weighed gain, {int((t['kg_day'].notna() & t['rate'].notna()).sum())} of them with a drift rate gain, "
          f"{int(t['wean_kg'].notna().sum())} with a pup weighed at weaning", flush=True)
    if not t["kg_day"].notna().any():
        raise SystemExit("STOP: no linked trip among the steps (uid must hold the 7-digit deployment number)")
    return s, t, step


def finish(rows, c, name):
    rows = pd.DataFrame([r for r in rows if r])
    if rows.empty:
        raise SystemExit("STOP: no test had enough trips")
    rows["q"] = np.nan
    rows.loc[rows["primary"], "q"] = bh(rows.loc[rows["primary"], "p_chance"])
    rows["holds"] = rows["primary"] & (rows["q"] < 0.05) & (rows["low"] * rows["high"] > 0)
    rows.to_csv(os.path.join(c["out_dir"], name), index=False, float_format="%.5f")
    pd.set_option("display.width", 230)
    pd.set_option("display.max_colwidth", 70)
    print(rows[["test", "quantity", "estimate", "low", "high", "chance_mean", "p_chance", "q", "holds", "trips", "animals"]].round(3).to_string(index=False))
    return rows


def tests(c):
    s, t, step = weighed(c)
    t = loyalty(s, t, step, c)
    ret = t[t["returned"]]
    rows = [related(ret, "rate", "kg_day", ["start"], c, "valid", what="drift rate rises faster, own weight gained faster"),
            related(ret, "rate", "all_kg_day", ["start"], c, "valid", False, "the same with the pup's weight left in"),
            related(t, "start", "leave_kg", [], c, "valid", False, "drift rate early in the trip, weight at departure"),
            related(ret, "end", "arrive_kg", ["length"], c, "valid", False, "drift rate late in the trip, weight at arrival"),
            related(ret, "leave_kg", "length", ["leave_day"], c, "start", what="leaves heavier, stays out longer"),
            related(ret, "leave_kg", "far_km", ["leave_day"], c, "start", what="leaves heavier, goes farther"),
            related(ret, "leave_kg", "kg_day", ["leave_day"], c, "start", False, "leaves heavier, gains faster (partly true of any noisy weight)"),
            related(ret, "loyalty", "kg_day", ["leave_kg", "off_others"], c, "route", what="keeps to its own earlier route, gains faster"),
            related(ret, "off_others", "kg_day", ["leave_kg"], c, "route", False, "far from the routes of others, gains faster"),
            related(ret, "far_km", "kg_day", ["leave_kg", "length"], c, "route", False, "goes farther, gains faster"),
            related(ret, "kg_day", "has_pup", ["leave_kg"], c, "pup", False, "own weight gained faster, gave birth"),
            related(ret, "kg_day", "pup_birth_kg", ["leave_kg", "pup_male"], c, "pup", False, "own weight gained faster, heavier pup at birth"),
            related(ret, "kg_day", "wean_kg", ["leave_kg", "pup_male"], c, "pup", what="own weight gained faster, heavier pup at weaning")]
    w = ret.drop(columns=["rate", "start"]).rename(columns=dict(kg_day="rate", leave_kg="start"))
    rows += [dict(r, quantity=r["quantity"].replace("gain rate", "own weight gain"), controls="weight at departure, departure date", unit=r["unit"].replace("m/s per 100 days", "kg per day"))
             for r in warm(w, dict(c, warm_years={k: v for k, v in (c.get("warm_years") or {}).items() if int(k) == 1}))]
    rows = finish(rows, c, "weighed_condition.csv")
    t[t["kg_day"].notna()].drop(columns="leave").reset_index().to_csv(os.path.join(c["out_dir"], "weighed_condition_trips.csv"), index=False, float_format="%.5f")
    write_json(os.path.join(c["out_dir"], "weighed_condition_summary.json"), dict(results={
        f"{r.test}: {r.quantity}": dict(estimate=round(r.estimate, 4), p_chance=round(r.p_chance, 4), primary=bool(r.primary), holds=bool(r.holds)) for r in rows.itertuples()}))


def models(c):
    """Share of the trip in every movement state (0 = shortest steps) and mean reward of the places reached, against own weight gain."""
    _, t, _ = weighed(c)
    o, rows = c.get("models") or {}, []
    for k in o.get("states", [3, 4]):
        od = [os.path.join(o["dir"], f"k{k}", "animal", f"fold{f}") for f in range(int(o.get("folds", 5)))]
        for file in ("phases.parquet", "phase_rewards.parquet"):
            if not all(os.path.exists(os.path.join(p, file)) for p in od):
                print(f"WARNING: {k} states: {file} of some folds missing; left out")
                continue
            d = pd.concat([pd.read_parquet(os.path.join(p, file)) for p in od], ignore_index=True)
            d["uid"] = d["uid"].astype(str)
            for name in o.get("names", ["hmm"]):
                x = d[d["model"] == name]
                if x.empty:
                    continue
                if file == "phases.parquet":
                    v, kind = x.groupby("uid")[[f"p{i}" for i in range(k)]].mean(), "state"
                else:
                    v = x.assign(r=x[[a for a in ("r_destination", "r_seafloor") if a in x]].sum(axis=1)).groupby("uid")[["r"]].mean()
                    kind = "reward"
                u = t[t["returned"]].join(v)
                for a in v.columns:
                    what = f"{k} states, {name}: " + ("places of higher reward, gains faster" if kind == "reward" else f"more time in state {a[1:]}, gains faster")
                    # one question per model: the slowest state, and the reward; the other states are shares of the same whole
                    r = related(u, a, "kg_day", ["leave_kg", "length"], c, kind, a in ("p0", "r"), what)
                    rows.append(r and dict(r, states=k, model=name))
    if not rows:
        raise SystemExit("STOP: no finished phases of plan 09e; run it first, then this stage again")
    finish(rows, c, "weighed_models.csv")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["link", "tests", "models"])
    ap.add_argument("-y", "--yaml", required=True)
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        c = yaml.safe_load(f)
    for k in dict(link=("metadata_csv", "weights_csv"), tests=("steps", "drift", "cells"), models=("steps", "drift", "cells"))[a.stage]:
        if not os.path.exists(c[k]):
            raise SystemExit(f"STOP: {c[k]} not found")
    {"link": link, "tests": tests, "models": models}[a.stage](c)


if __name__ == "__main__":
    main()
