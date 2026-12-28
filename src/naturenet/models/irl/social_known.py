"""
Known-answer tests for the pair and residency models of plan 15, on simulated animals fitted with the same code as real tracks.

    python -m naturenet.models.irl.social_known -y naturenet-terrestrial-studies/config/swirl/social_known.yaml --case attract
    python -m naturenet.models.irl.social_known -y ... --gate          # reads all cases; exit status 1 when one failed

============ =============================================================================================================
``attract``  two animals share a home that drifts with the season and move towards where the partner is. The partner term must
             pass over home and beat every placebo (partner on another day)
``shared``   the same home, no attraction. The partner term must not beat the placebos
``ranging``  animals that are resident for weeks (pulled home) and then range freely for weeks. The two slow modes must pass
             over one, with the right mode found per step
``steady``   residents only. A second slow mode must not pass
``faint``    as ``ranging`` with half the difference in step lengths. Not pass / fail: ``known_mode_gain`` is what fits made with the
             true modes gain, so it shows how large a difference has to be before the comparison can see it
============ =============================================================================================================
"""
from __future__ import annotations

import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

from naturenet.models.irl import map_swirl as ms
from naturenet.models.ssf import social_features as sf
from naturenet.models.ssf.ring_candidates import RingGeometry, build
from naturenet.models.ssf.run_choice_benchmark import grouped_bootstrap_gain

CASES = ("attract", "shared", "ranging", "steady", "faint")
BOOST = dict(ranging=1.8, faint=0.9)      # extra log weight of leaving the cell while ranging
DEFAULT = dict(size=500, n_pairs=2, pair_steps=900, n_animals=10, n_steps=1100, ring_edges_km=[0, 0.5, 1, 2, 4], n_per_bin=4, n_folds=5,
               seed=0, l2_grid=[1, 10, 100], n_starts=3, max_iter=200, slow_days=10)
MOVE = np.array([-0.2, -0.6, -1.1, -2.0])


class World:
    def __init__(self, o):
        n = int(o["size"])
        self.grid = SimpleNamespace(res=0.0025, lat_max=49.0, lon_min=-120.0, ny=n, nx=n)
        self.geo = RingGeometry(self.grid, o["ring_edges_km"])
        lat = self.geo.centre(n // 2, 0)[0]
        self.b, self.hr, self.hc, cells = self.geo.table(lat)
        size = np.array([max(len(c), 1) for c in cells])
        ring = np.r_[0, 1 + np.repeat(np.arange(self.geo.n_rings), (len(cells) - 1) // self.geo.n_rings)]
        self.ring, self.size = ring[np.clip(self.b, 0, None)], np.log(size[np.clip(self.b, 0, None)])
        self.dy, self.dx = self.grid.res * sf.KM_PER_DEG, self.grid.res * sf.KM_PER_DEG * np.cos(np.deg2rad(lat))
        self.r, self.c = np.mgrid[-self.hr:self.hr + 1, -self.hc:self.hc + 1]

    def step(self, rc, move, pulls, rng):
        """pulls: (row, col, weight on log distance, offset km)"""
        r, c = rc[0] + self.r, rc[1] + self.c
        g = np.r_[0.0, move][self.ring] - self.size
        for pr, pc, w, d0 in pulls:
            g = g - w * np.log(np.hypot((r - pr) * self.dy, (c - pc) * self.dx) + d0)
        g = np.where((self.b >= 0) & (r > 2) & (c > 2) & (r < self.grid.ny - 3) & (c < self.grid.nx - 3), g, -np.inf)
        p = np.exp(g - g.max()).ravel()
        j = rng.choice(p.size, p=p / p.sum())
        return r.ravel()[j], c.ravel()[j]


def simulate(case, o, rng):
    W, n = World(o), int(o["size"])
    tr, modes, pairs = [], [], []
    start = pd.Timestamp("2019-07-01")

    def keep(uid, path):
        la, lo = W.geo.centre(np.array(path)[:, 0], np.array(path)[:, 1])
        tr.append(pd.DataFrame(dict(uid=uid, timestamp=pd.date_range(start, periods=len(path), freq="4h"), latitude=la, longitude=lo)))

    if case in ("attract", "shared"):
        for i in range(int(o["n_pairs"])):
            a = b = (n // 2, n // 2)
            pa, pb = [a], [b]
            home = np.array([n / 2, n / 2]) + rng.normal(0, 20, 2)
            drift = np.cumsum(rng.normal(0, .25, (int(o["pair_steps"]), 2)), 0)       # a few km over the study
            w = 1.0 if case == "attract" else 0.0
            for t in range(int(o["pair_steps"])):
                h = home + drift[t]
                a, b = (W.step(me, MOVE, [(*h, 1.2, 1.0), (*other, w, 0.1)], rng) for me, other in ((a, b), (b, a)))
                pa.append(a), pb.append(b)
            keep(f"P{i}A", pa), keep(f"P{i}B", pb)
            pairs.append([f"P{i}A", f"P{i}B"])
    else:
        for i in range(int(o["n_animals"])):
            p = home = tuple(rng.integers(n // 3, 2 * n // 3, 2))
            path, z, left = [p], 0, int(rng.integers(240, 480))
            for t in range(int(o["n_steps"])):
                if left == 0 and case in BOOST:
                    z, left = 1 - z, int(rng.integers(240, 480))                      # 40 to 80 days
                    home = p
                left -= 1
                p = W.step(p, MOVE + (BOOST[case] if z else 0), [] if z else [(*home, 1.5, 0.5)], rng)
                path.append(p)
                modes.append((f"a{i:02d}", start + pd.Timedelta(hours=4 * t), z))
            keep(f"a{i:02d}", path)
    return pd.concat(tr, ignore_index=True), pairs, pd.DataFrame(modes, columns=["uid", "time_start", "mode"]), W.grid


def run_case(case, cfg, out_dir=None):
    o = {**DEFAULT, **(cfg or {})}
    rng = np.random.default_rng(int(o["seed"]) + 100 + CASES.index(case))
    tr, pairs, modes, grid = simulate(case, o, rng)
    sub = None if pairs else dict(n_animals=99, min_steps=100, n_blocks=8, block_steps=100)
    tab, _ = build(tr, grid, o["ring_edges_km"], 4.8, int(o["n_per_bin"]), sub, int(o["seed"]))
    tab = sf.add_home(sf.add_clock(tab), tr)
    if pairs:
        tab = sf.add_partner(tab, tr, pairs)
        n_pl = sum(c.startswith("placebo") and c.endswith("_log") for c in tab)
        req = ["home_log", "partner_log"] + [f"placebo{i + 1}_log" for i in range(n_pl)]
        groups = dict(home=["home_log"], partner=["partner_log", "partner_near"],
                      **{f"placebo{i + 1}": [f"placebo{i + 1}_log", f"placebo{i + 1}_near"] for i in range(n_pl)})
        models = dict(home=dict(move=["ring"], reward=["home"]),
                      **{m: dict(move=["ring"], reward=["home", m]) for m in groups if m != "home"})
        ks = {m: [1] for m in models}
    else:
        req, groups = ["home_log"], dict(home=["home_log"])
        models = dict(home_slow=dict(move=["ring"], reward=["home"], slow_days=o["slow_days"], order_by="home_log", switching=[]))
        ks = dict(home_slow=[1, 2])
    tab = tab[tab["home_log"].notna()]
    ch = ms.Choices(tab, o["ring_edges_km"], req)
    if pairs:
        ch.fold = ch.first["block"].astype(str).to_numpy()
    mcfg = dict(groups=groups, models=models, switching=[], **{k: o[k] for k in ("n_folds", "seed", "l2_grid", "n_starts", "max_iter")})
    sc, folds = [], ms.folds_of(ch, mcfg)
    own, w = None, {}
    for m, kk in ks.items():
        one = {}
        for K in kk:
            tot, q = np.zeros(ch.n), np.zeros((ch.n, K))
            for f, test in enumerate(folds):
                r = ms.fit_fold(ch, models[m], mcfg, test, K, one.get(f))
                if K == 1:
                    one[f] = r
                tot[test], q[test] = r["logp_total"][test], r["modes"][test]
            sc.append(pd.DataFrame(dict(stratum_id=ch.sid, group=ch.fold, model=f"{m}_k{K}", logp=tot)))
            own = q
    sc = pd.concat(sc, ignore_index=True)
    gain = lambda a, b: grouped_bootstrap_gain(sc, a, b, 1000, 0)
    ok = lambda g: bool(g["ci95"][0] > 0 and g["gain"] >= ms.MIN_GAIN)
    s = dict(case=case, n_steps=ch.n, gains={}, checks={})
    if pairs:
        s["gains"]["partner_vs_home"] = gain("partner_k1", "home_k1")
        pl = [m for m in models if m.startswith("placebo")]
        for m in pl:
            s["gains"][f"partner_vs_{m}"], s["gains"][f"{m}_vs_home"] = gain("partner_k1", f"{m}_k1"), gain(f"{m}_k1", "home_k1")
        beats = ok(s["gains"]["partner_vs_home"]) and all(ok(s["gains"][f"partner_vs_{m}"]) for m in pl)
        s["checks"] = dict(partner_found=beats) if case == "attract" else dict(partner_not_found=not beats)
    else:
        g = s["gains"]["second_slow_mode"] = gain("home_slow_k2", "home_slow_k1")
        if case in BOOST:
            z = modes.set_index(["uid", "time_start"])["mode"].loc[list(zip(ch.uid, pd.DatetimeIndex(ch.first["time_start"])))].to_numpy()
            h = own.argmax(1)
            s["balanced_accuracy"] = float(((h[z == 0] == 0).mean() + (h[z == 1] == 1).mean()) / 2)
            tot = np.zeros(ch.n)
            for test in folds:
                for m in (0, 1):
                    r = ms.fit_fold(ch, models["home_slow"], mcfg, test | (z != m), 1)
                    tot[test & (z == m)] = r["logp_total"][test & (z == m)]
            sc = pd.concat([sc, pd.DataFrame(dict(stratum_id=ch.sid, group=ch.fold, model="known", logp=tot))], ignore_index=True)
            s["gains"]["known_mode_gain"] = gain("known", "home_slow_k1")
            s["checks"] = {} if case == "faint" else dict(second_mode_kept=ok(g), modes_found=s["balanced_accuracy"] > 0.7)
        else:
            s["checks"] = dict(second_mode_not_kept=not ok(g))
    s["passed"] = all(s["checks"].values())
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        p = os.path.join(out_dir, f"{case}.json")
        with open(p + ".tmp", "w") as f:
            json.dump(s, f, indent=1, default=float)
        os.replace(p + ".tmp", p)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--case", choices=CASES)
    ap.add_argument("--gate", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    od = cfg.pop("out_dir")
    if a.case:
        print(json.dumps(run_case(a.case, cfg, od), indent=1, default=float))
    if a.gate:
        bad, res = [], {}
        for c in CASES:
            p = os.path.join(od, f"{c}.json")
            res[c] = json.load(open(p)) if os.path.exists(p) else dict(passed=False, checks={"finished": False})
            bad += [f"{c}: {k}" for k, v in res[c]["checks"].items() if not v]
        with open(os.path.join(od, "social_known_summary.json"), "w") as f:
            json.dump(dict(all_passed=not bad, failed=bad, cases=res), f, indent=1)
        if bad:
            raise SystemExit("known-answer tests failed: " + "; ".join(bad))
        with open(os.path.join(od, "PASSED"), "w") as f:
            f.write("all known-answer tests passed\n")
        print("all known-answer tests passed")


if __name__ == "__main__":
    main()
