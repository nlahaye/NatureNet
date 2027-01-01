"""
Model types as lenses on the same steps (plan 21): what each kind of model can see, not which one wins.

    python -m naturenet.models.irl.map_swirl -y <fitted.yaml> ...     # the fits (5 folds of whole animals)
    python -m naturenet.models.irl.map_swirl -y <new.yaml> ...        # the same models on animals never fitted
    python -m naturenet.models.irl.lenses    -y <lenses.yaml>

All lenses share the steps, the drawn cells, the movement terms and the folds; they differ in what they assume:

  step selection     habitat and movement, one behaviour                          (measured, k = 1)
  HMM step selection habitat per mode, switching at fixed rates                   (constant_switching)
  SWIRL, one step    habitat per mode, switching with time, place and the last step (discount 0)
  SWIRL, planning    the same, plus the value of the next moves among the drawn cells (plan: discount 0.5 / 0.9). An
                     approximation: the next moves are the drawn cells near each cell, not a full map
  HIQL-style         no map at all: a value for each direction (and staying) in each place and season (actions)
  flexible reward    the measured variables plus a small network on them (net)
  class-state SWIRL  as published: the state is the class of the current cell

Each question is stated before reading: it names a lens and the simpler lens it is read against. A question "holds" only
when the lens passes the same rule (interval over animals above 0, gain at least MIN_GAIN per step) on the fitted animals
and on the new ones. ``where`` shows the settings (known before the step) in which a lens sees more, and ``modes`` whether
lenses with two modes group the same steps (adjusted: 0 = as after shifting the modes in time, 1 = the same steps).
A lens that does not hold is not shown to be wrong: these steps, in this form, do not show what it adds.

Config::

    lenses:
      runs: {fitted: .../plan21/<ds>_fitted.yaml, new: .../plan21/<ds>_new.yaml}   # map_swirl configs (after --summary); a list
                                       # is read as one run (new: [south_to_north, north_to_south]: every animal scored once)
      reference: stay_rate_k1
      views:
        step_selection: {model: measured_k1, what: "habitat and movement, one behaviour"}
        published: {model: published_swirl_k2, part: bin, what: "..."}            # part: score to compare (total or bin)
      questions:
        - {name: habitat, ask: "does habitat add to movement?", view: step_selection, against: movement}
        - {name: last_year, ask: "...", view: a, against: b, only: tm_has_yr}      # only steps where this column of the step is above 0
      n_boot: 1000
      n_shifts: 50
      out_dir: .../plan21/<ds>

Writes ``lenses.json``, ``lens_{questions,where,modes}.csv``.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from naturenet.models.irl import map_swirl as ms
from naturenet.models.irl import mode_levels as ml
from naturenet.models.irl.environment_views import draws, gain, settings


def run_scores(rc):
    """(choices, steps x model table of held-out scores per part) of one map_swirl run, or (None, None)."""
    p = os.path.join(rc["out_dir"], "scores.parquet")
    if not os.path.exists(p):
        print(f"WARNING: no {p}; run map_swirl --summary first")
        return None, None
    ch, sc = ms.load(rc), pd.read_parquet(p)
    sid = ch.sid if ch.new is None else ch.sid[ch.new]
    return ch, {part: sc.pivot_table(index="stratum_id", columns="model", values=part, aggfunc="first").reindex(sid) for part in ("total", "bin")}


MIN_ANIMALS = 6                                                          # fewer cannot carry an interval over animals


def steps_with(ch, col):
    """Steps (all of the run) where a column that is the same for every cell of a step is above 0, or None."""
    return np.nan_to_num(ch.first[col].to_numpy(float)) > 0 if col in ch.first else None


class Scored:
    """The scored steps of one or more runs, one below the other: scores per model, animals, and columns known before the step."""

    def __init__(self, got):
        self.chs, tabs = [c for c, _ in got], [t for _, t in got]
        self.tab = {p: pd.concat([t[p] for t in tabs], ignore_index=True) for p in tabs[0]}
        self.on = [np.ones(c.n, bool) if c.new is None else c.new for c in self.chs]
        self.uid = np.concatenate([c.uid[o] for c, o in zip(self.chs, self.on)])

    def settings(self):
        S = [{k: x[o] for k, x in settings(c).items()} for c, o in zip(self.chs, self.on)]
        out = {k: np.concatenate([s.get(k, np.zeros(o.sum(), bool)) for s, o in zip(S, self.on)]) for k in dict.fromkeys(sum(map(list, S), []))}
        return {k: v for k, v in out.items() if v.sum() >= 100}

    def steps_with(self, col):
        k = [steps_with(c, col) for c in self.chs]
        return None if any(x is None for x in k) else np.concatenate([x[o] for x, o in zip(k, self.on)])


def compare(tab, uid, a, b, part, nb, seed, keep=None):
    """Gain of model a over b per step and its interval over animals, on the steps both scored (and in ``keep``)."""
    t = tab[part]
    if a not in t or b not in t:
        return None
    d = (t[a] - t[b]).to_numpy()
    ok = np.isfinite(d) if keep is None else np.isfinite(d) & keep
    if ok.sum() < 20:
        return None
    g, ci = gain(d[ok], uid[ok], draws(uid[ok], nb, seed))
    n = len(np.unique(uid[ok]))
    return dict(gain=g, ci95=ci, passes=bool(ci[0] > 0 and g >= ms.MIN_GAIN and (keep is None or n >= MIN_ANIMALS)), n_steps=int(ok.sum()), n_animals=n)


def held_modes(ch, rc, model):
    """Held-out mode of every step (largest filtered probability), or None."""
    name, K = model.rsplit("_k", 1)
    if int(K) < 2 or name not in rc.get("models", {}):
        return None
    rs = ml.fits(ch, rc, name, int(K))
    if rs is None:
        return None
    out = np.zeros(ch.n, int)
    for r, t in zip(rs, ms.folds_of(ch, rc)):
        out[t] = r["modes"].argmax(1)[t]
    return out


def read(cfg):
    L = cfg["lenses"]
    nb, ns, seed = int(L.get("n_boot", 1000)), int(L.get("n_shifts", 50)), int(L.get("seed", 0))
    ref, views, od = L.get("reference", "stay_rate_k1"), L["views"], L["out_dir"]
    model_of = lambda v: views[v]["model"] if v in views else v if "_k" in v else f"{v}_k1"
    part_of = lambda *vs: "bin" if any((views.get(v) or {}).get("part") == "bin" for v in vs) else "total"
    out, qrows, where, modes = {v: dict(what=o.get("what", ""), model=o["model"]) for v, o in views.items()}, [], [], []
    seen = 0
    for run, paths in L["runs"].items():
        got = []
        for path in [paths] if isinstance(paths, str) else paths:
            if not os.path.exists(path):
                print(f"WARNING: no config {path}; {run} left out")
                break
            with open(path) as f:
                rc = yaml.safe_load(f)
            got.append(run_scores(rc))
        if not got or got[-1][0] is None or len(got) < (1 if isinstance(paths, str) else len(paths)):
            continue
        seen += 1
        R, ch = Scored(got), got[0][0]
        tab, uid = R.tab, R.uid
        have = set(tab["total"].columns)
        for v, o in views.items():
            if o["model"] not in have:
                print(f"WARNING: {run}: no scores of {o['model']} ({v}); left out")
                continue
            out[v][run] = compare(tab, uid, o["model"], ref, part_of(v), nb, seed)
        S = R.settings()
        for q in L.get("questions") or []:
            a, b = model_of(q["view"]), model_of(q["against"])
            keep = None
            if q.get("only"):
                keep = R.steps_with(q["only"])
                if keep is None:
                    print(f"WARNING: {run}: {q['name']}: no column {q['only']}; not answered")
                    keep = np.zeros(len(uid), bool)
            c = compare(tab, uid, a, b, part_of(q["view"], q["against"]), nb, seed, keep)
            qrows.append(dict(name=q["name"], ask=q.get("ask", ""), view=q["view"], against=q["against"], animals=run, only=q.get("only", ""),
                              **({} if c is None else dict(c, ci_low=c["ci95"][0], ci_high=c["ci95"][1])), missing=c is None))
            if c is None:
                continue
            for s, k in S.items():                                     # intervals widened for the number of settings
                t = tab[part_of(q["view"], q["against"])]
                d = (t[a] - t[b]).to_numpy()
                ok = k & np.isfinite(d) & (True if keep is None else keep)
                if ok.sum() < 50:
                    continue
                g, ci = gain(d[ok], uid[ok], draws(uid[ok], nb, seed), 0.025 / len(S))
                where.append(dict(name=q["name"], view=q["view"], against=q["against"], animals=run, setting=s, gain=g, low=ci[0], high=ci[1],
                                  clear=bool(ci[0] > 0 or ci[1] < 0), n_steps=int(ok.sum()), n_animals=len(np.unique(uid[ok]))))
        if ch.new is None and len(got) == 1:                           # do lenses with modes group the same steps? (fitted animals)
            hm = {v: held_modes(ch, rc, o["model"]) for v, o in views.items() if o["model"] in have}
            hm = {v: m for v, m in hm.items() if m is not None}
            idx, rng = sum([[np.flatnonzero(t & (ch.uid == u)) for u in np.unique(ch.uid[t])] for t in ms.folds_of(ch, rc)], []), np.random.default_rng(seed)
            vs = list(hm)
            for i, a in enumerate(vs):
                for b in vs[i + 1:]:
                    Ka, Kb = int(views[a]["model"].rsplit("_k", 1)[1]), int(views[b]["model"].rsplit("_k", 1)[1])
                    same = lambda x, y: float(ml.table(x, y, Ka, Kb).max(1).sum() / len(x))
                    o, c = same(hm[a], hm[b]), float(np.mean([same(hm[a], ml.shift(hm[b], idx, rng)) for _ in range(ns)]))
                    modes.append(dict(a=a, b=b, k_a=Ka, k_b=Kb, same_steps=o, by_chance=c, same_steps_adjusted=(o - c) / max(1 - c, 1e-9)))
    if not seen:
        print("STOP: no run with scores")
        return None
    q = pd.DataFrame(qrows)
    holds = {}
    if len(q):
        for n, g in q.groupby("name", sort=False):
            p = dict(zip(g["animals"], g.get("passes", pd.Series([None] * len(g))).tolist()))
            holds[n] = dict(ask=g["ask"].iloc[0], view=g["view"].iloc[0], against=g["against"].iloc[0], fitted=p.get("fitted"), new=p.get("new"),
                            holds=bool(p.get("fitted") is True and p.get("new") is True))
    os.makedirs(od, exist_ok=True)
    for k, v in dict(questions=qrows, where=where, modes=modes).items():
        if v:
            pd.DataFrame(v).drop(columns=["ci95"], errors="ignore").to_csv(os.path.join(od, f"lens_{k}.csv"), index=False, float_format="%.4f")
    s = dict(reference=ref, views=out, questions=holds, rule=f"holds = interval above 0 and gain of at least {ms.MIN_GAIN} per step on fitted and on new animals",
             reading="lenses are views of the same steps; a lens that does not hold adds nothing these steps can show, it is not shown wrong")
    with open(os.path.join(od, "lenses.json.tmp"), "w") as f:
        json.dump(s, f, indent=1, default=float)
    os.replace(os.path.join(od, "lenses.json.tmp"), os.path.join(od, "lenses.json"))
    print(json.dumps({n: (h["fitted"], h["new"], h["holds"]) for n, h in holds.items()}, indent=1))
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    with open(ap.parse_args(argv).yaml) as f:
        if read(yaml.safe_load(f)) is None:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
