"""
Known-reward tests for ``map_swirl``: simulated animals whose reward is known, fitted with the same code as the real tracks.

    python -m naturenet.models.irl.map_swirl_known -y naturenet-terrestrial-studies/config/swirl/known_reward.yaml --case measured
    python -m naturenet.models.irl.map_swirl_known -y ... --gate         # reads all cases; exit status 1 when one failed

=========== ==============================================================================================================
``null``     movement only. Neither measured variables nor classes may pass the keep rule.
``measured`` one reward from two measured variables. It must be recovered, and a second mode must not pass.
``classes``  the reward is one value per class. The class model must recover it.
``modes``    two modes with opposite rewards and different movement. Two modes must beat one and be found at the right steps.
``planning`` the animal plans ahead (soft value iteration on the map). The one-step model is fitted all the same; reported
             is the share of the achievable gain it reaches, i.e. what a multi-step model could add. Not a pass / fail case.
=========== ==============================================================================================================

The achievable gain is that of the true policy over the fitted movement model. Everything is seeded.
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
from naturenet.models.ssf.ring_candidates import N_SECTORS, RingGeometry, build
from naturenet.models.ssf.run_choice_benchmark import grouped_bootstrap_gain

CASES = ("null", "measured", "classes", "modes", "planning")
DEFAULT = dict(size=140, n_animals=12, n_steps=300, n_classes=30, ring_edges_km=[0, 0.5, 1, 2, 4], n_per_bin=4, n_folds=4, seed=0,
               l2_grid=[1, 10, 100], n_starts=3, max_iter=200, discount=0.9)


def landscape(n, n_classes, rng):
    """Two standardised fields (broad hills, patchy forest) and classes that mix them with something irrelevant."""
    from scipy.cluster.vq import kmeans2
    from scipy.ndimage import gaussian_filter
    z = lambda s: (lambda a: (a - a.mean()) / a.std())(gaussian_filter(rng.normal(size=(n, n)), s, mode="wrap"))
    hill, forest, other = z(7), z(2.5), z(4)
    X = np.c_[hill.ravel(), forest.ravel(), other.ravel()]
    lab = kmeans2(X, n_classes, seed=int(rng.integers(1 << 30)), minit="++")[1]
    return dict(hill=hill, forest=forest, other=other, state=lab.reshape(n, n).astype(float))


class Walker:
    """Exact policy over all cells: p(cell) ~ exp(movement of its bin) / cells in the bin x exp(reward + discount x value)."""

    def __init__(self, geo, grid, ring, reward, discount=0.0):
        self.geo, self.n = geo, grid.ny
        lat = geo.centre(grid.ny // 2, 0)[0]
        b, self.hr, self.hc, cells = geo.table(lat)                       # one table for the whole (small) map
        phi = np.r_[0.0, np.repeat(ring, N_SECTORS)]
        size = np.array([max(len(c), 1) for c in cells])
        self.b, self.kern = b, np.where(b >= 0, np.exp(phi - np.log(size))[np.clip(b, 0, None)], 0)
        self.phi = phi
        self.r = np.asarray(reward, float)
        self.goal = self.r + discount * self._value(discount) if discount else self.r

    def _pad(self, a, v):
        return np.pad(a, ((self.hr, self.hr), (self.hc, self.hc)), constant_values=v)

    def _value(self, g, tol=1e-6):
        from scipy.signal import fftconvolve
        V = np.zeros_like(self.r)
        for _ in range(500):
            q = self.r + g * V
            top = q.max()
            new = np.log(np.clip(fftconvolve(self._pad(np.exp(q - top), 0), self.kern[::-1, ::-1], mode="valid"), 1e-300, None)) + top
            if np.abs(new - V).max() < tol:
                return new
            V = new
        return V

    def policy(self, row, col):
        """Bin number and probability of every cell in reach."""
        g = self._pad(self.goal, -np.inf)[row:row + 2 * self.hr + 1, col:col + 2 * self.hc + 1]
        with np.errstate(invalid="ignore"):
            p = np.where(np.isfinite(g), self.kern * np.exp(g - g[np.isfinite(g)].max()), 0)
        return p / p.sum()


def simulate(case, o, rng):
    """(tracks, layers, true reward per mode, true mode per step, grid, walkers)"""
    n = int(o["size"])
    grid = SimpleNamespace(res=0.0025, lat_max=52.2, lon_min=-116.0, ny=n, nx=n)
    geo = RingGeometry(grid, o["ring_edges_km"])
    lay = landscape(n, int(o["n_classes"]), rng)
    base = np.array([-0.3, -0.6, -1.0, -1.9])[:geo.n_rings]
    measured = 0.8 * lay["forest"] - 0.6 * lay["hill"]
    if case == "null":
        rewards, rings = [0 * measured], [base]
    elif case == "classes":
        rewards, rings = [rng.normal(0, 0.9, int(o["n_classes"]))[lay["state"].astype(int)]], [base]
    elif case == "modes":                          # rest / forage in low forest; travel far through open high ground
        rewards, rings = [1.0 * lay["forest"] - 0.5 * lay["hill"], -0.9 * lay["forest"] + 0.7 * lay["hill"]], [base - 1.2, base + 1.2]
    elif case == "planning":
        rewards, rings = [0.6 * measured], [base]
    elif case == "one_reward":                     # two ways of moving, one habitat reward (mode_count_known)
        rewards, rings = [measured, measured], [base - 2.0, base + 2.0]
    elif case == "three":
        rewards, rings = [1.2 * lay["forest"], -1.2 * lay["forest"], 1.2 * lay["hill"]], [base - 1.8, base + 0.2, base + np.linspace(0, 4, len(base))]
    else:
        rewards, rings = [measured], [base]
    walk = [Walker(geo, grid, g, r, float(o["discount"]) if case == "planning" else 0.0) for g, r in zip(rings, rewards)]
    P = np.array([[0.93, 0.07], [0.12, 0.88]]) if len(walk) == 2 else 0.88 * np.eye(3) + 0.04 if len(walk) == 3 else np.ones((1, 1))
    tr, modes = [], []
    lo = n // 4
    for a in range(int(o["n_animals"])):
        r, c = rng.integers(lo, n - lo, 2)
        z = 0
        lat, lon = geo.centre(r, c)
        rows = [(lat, lon)]
        for _ in range(int(o["n_steps"])):
            z = rng.choice(len(walk), p=P[z])
            w = walk[z]
            p = w.policy(r, c)
            j = rng.choice(p.size, p=p.ravel())
            r, c = r + j // p.shape[1] - w.hr, c + j % p.shape[1] - w.hc
            rows.append(geo.centre(r, c))
            modes.append((f"a{a:02d}", len(rows) - 2, z))
        t = pd.date_range("2015-03-01", periods=len(rows), freq="2h") + pd.Timedelta(days=30 * (a % 6))
        tr.append(pd.DataFrame(dict(uid=f"a{a:02d}", timestamp=t, latitude=[x[0] for x in rows], longitude=[x[1] for x in rows])))
    return pd.concat(tr, ignore_index=True), lay, rewards, pd.DataFrame(modes, columns=["uid", "k", "mode"]), grid, walk


def choices(tr, lay, grid, o):
    tab, _ = build(tr, grid, o["ring_edges_km"], 2.5, int(o["n_per_bin"]), None, int(o["seed"]))
    r, c = tab["cell"].to_numpy() // grid.nx, tab["cell"].to_numpy() % grid.nx
    for k, v in lay.items():
        tab[k] = v[r, c]
    return ms.Choices(tab, o["ring_edges_km"], ["state"])


def true_bin_score(ch, walk, modes, grid):
    """log p(bin) of the policy that made the tracks (with the true mode, when there are two)."""
    out = np.zeros(ch.n)
    cell = ch.tab["cell"].to_numpy()[ch.stay_rows]
    for i in range(ch.n):
        w = walk[modes[i]]
        p = w.policy(cell[i] // grid.nx, cell[i] % grid.nx)
        out[i] = np.log(p[w.b == ch.bin[i]].sum())
    return out


def corr(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0


def reward_map(ch, spec, cfg, res, lay, K):
    """Fitted reward of every map cell per mode (up to a constant)."""
    pr = res["problem"]
    p, _ = ms._parts(res["theta"], pr.sh)
    out = []
    for k in range(K):
        r = np.zeros(lay["state"].shape)
        for j, (f, _) in enumerate(pr.cols):
            mu, sd, _ = pr.stats[j]
            r += p["w"][k, j] * (lay[f] - mu) / sd
        for j, v in enumerate(pr.vals):
            t = dict(zip(v, p[f"c{j}"][k]))
            r += np.vectorize(lambda s: t.get(s, 0.0))(lay["state"])
        out.append(r)
    return out


def run_case(case, cfg, out_dir=None):
    o = {**DEFAULT, **(cfg or {})}
    rng = np.random.default_rng(int(o["seed"]) + CASES.index(case))
    tr, lay, rewards, modes, grid, walk = simulate(case, o, rng)
    ch = choices(tr, lay, grid, o)
    mv = ["ring"]
    mcfg = dict(groups=dict(env=["hill", "forest"]), n_folds=o["n_folds"], seed=o["seed"], l2_grid=o["l2_grid"], n_starts=o["n_starts"],
                max_iter=o["max_iter"], switching=[],
                models=dict(stay_rate=dict(move=mv), measured=dict(move=mv, reward=["env"]), classes=dict(move=mv, classes=["state"])))
    # the strata of `build` skip each track's first step
    key = pd.MultiIndex.from_frame(modes[["uid", "k"]])
    k = ch.first.groupby("uid").cumcount().to_numpy() + 1
    z = modes.set_index(key)["mode"].loc[list(zip(ch.uid, k))].to_numpy()
    folds = ms.folds_of(ch, mcfg)
    ks = {"stay_rate": [1, 2], "measured": [1, 2], "classes": [1]}
    if case == "classes":
        ks = {"stay_rate": [1], "measured": [1], "classes": [1]}
    sc, fits = [], {}
    for name, kk in ks.items():
        one = {}
        for K in kk:
            b, q = np.zeros(ch.n), np.zeros((ch.n, K))
            t = np.zeros(ch.n)
            for f, test in enumerate(folds):
                r = ms.fit_fold(ch, mcfg["models"][name], mcfg, test, K, one.get(f))
                if K == 1:
                    one[f] = r
                b[test], t[test], q[test] = r["logp_bin"][test], r["logp_total"][test], r["modes"][test]
                if f == 0:
                    fits[name, K] = r
            sc.append(pd.DataFrame(dict(stratum_id=ch.sid, group=ch.uid, model=f"{name}_k{K}", bin=b, logp=t)))
            fits[name, K]["held_modes"] = q
    sc.append(pd.DataFrame(dict(stratum_id=ch.sid, group=ch.uid, model="truth", bin=true_bin_score(ch, walk, z, grid), logp=0.0)))
    sc = pd.concat(sc, ignore_index=True)
    gt = lambda a, b: grouped_bootstrap_gain(sc, a, b, 1000, 0)
    gb = lambda a, b: grouped_bootstrap_gain(sc.assign(logp=sc["bin"]), a, b, 1000, 0)
    passes = lambda g: g["ci95"][0] > 0 and g["gain"] >= ms.MIN_GAIN
    base = "stay_rate_k1"
    s = dict(case=case, n_steps=ch.n, n_animals=int(o["n_animals"]), stay_share=float((ch.bin == 0).mean()), gains={}, checks={})
    for m in [x for x in sc["model"].unique() if x not in (base, "truth")]:
        s["gains"][f"{m}_vs_{base}"] = dict(total=gt(m, base), bin=gb(m, base))
    top = gb("truth", base)["gain"]
    s["achievable_gain_bin"] = top
    share = lambda m: gb(m, base)["gain"] / top if abs(top) > 1e-6 else np.nan
    c = s["checks"]
    if case == "null":
        c["measured_not_kept"] = not passes(gt("measured_k1", base))
        c["classes_not_kept"] = not passes(gt("classes_k1", base))
        c["second_mode_not_kept"] = not passes(gt("stay_rate_k2", base))
    elif case == "classes":
        s["reward_correlation"] = dict(classes=corr(reward_map(ch, None, mcfg, fits["classes", 1], lay, 1)[0], rewards[0]))
        s["share_of_achievable"] = dict(classes=share("classes_k1"), measured=share("measured_k1"))
        c.update(classes_kept=passes(gt("classes_k1", base)), reward_recovered=s["reward_correlation"]["classes"] > 0.9,
                 gain_recovered=s["share_of_achievable"]["classes"] > 0.7)
    elif case == "modes":
        rm = reward_map(ch, None, mcfg, fits["measured", 2], lay, 2)
        s["reward_correlation"] = {f"mode_{i}": corr(rm[i], rewards[i]) for i in range(2)}
        s["modes_right"] = float((fits["measured", 2]["held_modes"].argmax(1) == z).mean())
        s["largest_mode_share"] = float(max((z == i).mean() for i in range(2)))
        s["second_mode"] = dict(total=gt("measured_k2", "measured_k1"), bin=gb("measured_k2", "measured_k1"))
        c.update(second_mode_kept=passes(gt("measured_k2", "measured_k1")), reward_beyond_movement=passes(gt("measured_k2", "stay_rate_k2")),
                 rewards_recovered=min(s["reward_correlation"].values()) > 0.9, modes_found=s["modes_right"] > s["largest_mode_share"] + 0.1)
    else:
        rm = reward_map(ch, None, mcfg, fits["measured", 1], lay, 1)[0]
        s["reward_correlation"] = dict(measured=corr(rm, rewards[0]))
        s["share_of_achievable"] = dict(measured=share("measured_k1"), classes=share("classes_k1"))
        if case == "measured":
            s["second_mode"] = gt("measured_k2", "measured_k1")
            c.update(measured_kept=passes(gt("measured_k1", base)), reward_recovered=s["reward_correlation"]["measured"] > 0.95,
                     gain_recovered=s["share_of_achievable"]["measured"] > 0.8, second_mode_not_kept=not passes(s["second_mode"]))
        else:
            s["correlation_with_goal"] = corr(rm, walk[0].goal)          # reward plus discounted value of what lies beyond
            s["missing_gain_bin"] = -gb("measured_k1", "truth")["gain"]
    c.update({a: bool(b) for a, b in c.items()})
    s["passed"] = all(c.values())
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
        s = run_case(a.case, cfg, od)
        print(json.dumps(s, indent=1, default=float))
    if a.gate:
        bad, res = [], {}
        for c in CASES:
            p = os.path.join(od, f"{c}.json")
            res[c] = json.load(open(p)) if os.path.exists(p) else dict(passed=False, checks={"finished": False})
            bad += [f"{c}: {k}" for k, v in res[c]["checks"].items() if not v]
        with open(os.path.join(od, "known_reward_summary.json"), "w") as f:
            json.dump(dict(all_passed=not bad, failed=bad, cases=res), f, indent=1)
        if bad:
            raise SystemExit("known-reward tests failed: " + "; ".join(bad))
        with open(os.path.join(od, "PASSED"), "w") as f:
            f.write("all known-reward tests passed\n")
        print("all known-reward tests passed")


if __name__ == "__main__":
    main()
