"""
Which added groups of variables stay in the reward: one at a time, each against what has been kept so far.

    python -m naturenet.models.irl.added_layers -y <config>

Reads ``scores.parquet`` of two ``map_swirl`` runs: ``fitted`` (whole animals left out in turn) and ``new`` (other animals).
Starting from ``base``, each round compares every group that is still out with the set kept so far, on the same steps. The one
with the largest gain among those that pass (interval over animals above 0, gain at least 0.001 per step) is added, until none
passes. The choice is made on ``fitted`` alone. The result is then checked on ``new`` with the same rule, step by step.
``placebo`` is the same maps read at another place: if it passes, smooth maps gain by chance and no result should be trusted.

Config::

    dirs: {fitted: .../map_swirl/<ds>_layers, new: .../map_swirl/<ds>_layers_new}
    groups: [forest, seismic, snow]                   # model of a set = its groups in this order joined by "_", then suffix
    base: base_shared_k2
    suffix: _shared_k2
    prefix: ""                                        # put before the group names (e.g. forest_ when forest is in the base)
    placebo: elsewhere_shared_k2
    extra: [[base_shared_k2, measured_familiar_k2]]   # other comparisons to report
    bootstrap: {n: 1000, seed: 0}
    out: .../map_swirl/<ds>_layers/added_layers.json
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd
import yaml

from naturenet.models.irl.map_swirl import MIN_GAIN
from naturenet.models.ssf.run_choice_benchmark import grouped_bootstrap_gain


def name_of(cfg, groups):
    return cfg.get("prefix", "") + "_".join(g for g in cfg["groups"] if g in groups) + cfg["suffix"] if groups else cfg["base"]


def compare(sc, a, b, bt):
    have = set() if sc is None else set(sc["model"])
    if not {a, b} <= have:
        return None
    g = grouped_bootstrap_gain(sc.rename(columns={"total": "logp"}), a, b, int(bt.get("n", 1000)), int(bt.get("seed", 0)))
    return dict(gain_total=g["gain"], ci95_total=g["ci95"], passes=bool(g["ci95"][0] > 0 and g["gain"] >= MIN_GAIN), n_animals=g["n_groups"],
                n_steps=g["n_strata"])


def decide(cfg):
    bt, sc, rows = cfg.get("bootstrap") or {}, {}, {}
    for k, d in cfg["dirs"].items():
        p = os.path.join(d, "scores.parquet")
        sc[k] = pd.read_parquet(p) if os.path.exists(p) else None
        if sc[k] is None:
            print(f"WARNING: no {p}")
    if sc.get("fitted") is None:
        return None

    def add(label, a, b, **kw):
        for k in sc:
            c = compare(sc[k], a, b, bt)
            if c:
                rows[f"{label} ({k})"] = dict(c, model=a, against=b, animals=k, **kw)
        return (rows.get(f"{label} (fitted)"), rows.get(f"{label} (new)"))
    missing = [g for g in cfg["groups"] if name_of(cfg, [g]) not in set(sc["fitted"]["model"])]
    if missing:
        print(f"WARNING: no scores for {missing}; decided without them")
    kept, n, confirmed = [], 0, {}
    while True:
        n, best = n + 1, None
        for g in cfg["groups"]:
            if g in kept or g in missing:
                continue
            f, new = add(f"round {n}: add {g}", name_of(cfg, kept + [g]), name_of(cfg, kept), round=n)
            if f and f["passes"] and (best is None or f["gain_total"] > best[1]["gain_total"]):
                best = (g, f, new)
        if best is None:
            break
        kept.append(best[0])
        confirmed[best[0]] = None if best[2] is None else best[2]["passes"]
    if kept:
        add("all kept groups", name_of(cfg, kept), cfg["base"])
    placebo = add("placebo", cfg["placebo"], cfg["base"]) if cfg.get("placebo") else (None, None)
    for a, b in cfg.get("extra") or []:
        add(f"{a} vs {b}", a, b)
    out = dict(kept=kept, confirmed_on_new_animals=confirmed, not_kept=[g for g in cfg["groups"] if g not in kept + missing], not_available=missing,
               reward_from_here_on=name_of(cfg, [g for g in kept if confirmed[g]]),
               placebo_passes=bool(any(p and p["passes"] for p in placebo)) if any(placebo) else None,
               rule=f"interval above 0 and gain of at least {MIN_GAIN} per step; chosen on the fitted animals, checked on the new ones", comparisons=rows)
    if out["placebo_passes"]:
        print("WARNING: the placebo maps pass the rule; do not trust the added groups")
    os.makedirs(os.path.dirname(cfg["out"]), exist_ok=True)
    with open(cfg["out"] + ".tmp", "w") as f:
        json.dump(out, f, indent=1, default=float)
    os.replace(cfg["out"] + ".tmp", cfg["out"])
    print(json.dumps({k: v for k, v in out.items() if k != "comparisons"}, indent=1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    with open(ap.parse_args(argv).yaml) as f:
        if decide(yaml.safe_load(f)) is None:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
