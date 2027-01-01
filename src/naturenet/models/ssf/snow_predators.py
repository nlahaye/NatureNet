"""
Snow, wolves and cougars in published step tables without coordinates (Ganz et al., doi:10.5061/dryad.0vt4b8hg9): what coyotes and
bobcats take from 15 random places per step, with one way of choosing or several.

    python -m naturenet.models.ssf.snow_predators -y <config>

The tables are read as published and never matched to tracks: their locations were withheld on purpose. Nothing that identifies an
animal is written.

Models (conditional choice, one reward unless said otherwise; b = step length, elevation, canopy, slope direction)::

    base            b
    depth           b + snow depth (plain, square, beyond 0.25 m)
    snow            depth + density + deep soft snow (depth beyond 0.25 m x density below 250 kg/m3)
    wolf, cougar    snow + the use index of that predator
    predators       snow + both
    snow_wolf, snow_cougar    predators + every snow term x that predator
    full            predators + snow x both
    full_m2, _m3    two or three ways of choosing: each step comes from one of them, which one is not known (a mixture)

Scoring: animals left out whole when the step names carry an animal (their part before the last number); otherwise runs of
``block_steps`` steps, and then the intervals are over such runs and too narrow for statements about new animals (``left_out`` says
which). A comparison passes when its interval is above 0 and the gain is at least 0.001 per step.

``surface``: log preference of deep soft over equally deep firm snow, and of deep over shallow firm snow, where predators are rarely and often: the fitted
form of the published question. Index values are mapped use, not the predator being there at the time.

Config::

    snow_predators:
      tables: {coyotes: .../Ganz_et_al_coyote_SSF.csv, bobcats: .../Ganz_et_al_bobcat_SSF.csv}
      n_folds: 5
      block_steps: 50
      l2_grid: [1, 10, 100]
      modes: [2, 3]
      n_starts: 4
      n_boot: 1000
      out_dir: ...

A missing table is left out with a warning. Writes ``snow_predators.json``, ``snow_{gains,terms,surface}.csv``.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize
from scipy.special import logsumexp

MIN_GAIN = 0.001
NEED = ["indiv_step_n", "case_", "sl_m", "aspect_deg", "canopy", "canopy_focal", "elev.z", "snod", "sden", "wolf_index", "coug_index"]
BASE = ["step_km", "step_log", "elev", "elev_sq", "canopy", "canopy_focal", "north"]
DEPTH = ["snod", "snod_sq", "deep"]
SNOW = DEPTH + ["sden", "deep_soft"]
WOLF, COUG = ["wolf"], ["cougar"]
BY = lambda p: [f"{s}_x_{p}" for s in SNOW]
MODELS = {"base": BASE, "depth": BASE + DEPTH, "snow": BASE + SNOW, "wolf": BASE + SNOW + WOLF, "cougar": BASE + SNOW + COUG,
          "predators": BASE + SNOW + WOLF + COUG, "snow_wolf": BASE + SNOW + WOLF + COUG + BY("wolf"),
          "snow_cougar": BASE + SNOW + WOLF + COUG + BY("cougar"), "full": BASE + SNOW + WOLF + COUG + BY("wolf") + BY("cougar")}
QUESTIONS = [("depth", "base", "does snow depth matter beyond terrain and canopy?"), ("snow", "depth", "does density, soft deep snow, matter beyond depth?"),
             ("wolf", "snow", "does wolf use of a place matter beyond snow?"), ("cougar", "snow", "does cougar use matter beyond snow?"),
             ("snow_wolf", "predators", "is snow chosen differently where wolves are more?"),
             ("snow_cougar", "predators", "is snow chosen differently where cougars are more?")]


def raw_terms(d):
    a = np.deg2rad(d["aspect_deg"].to_numpy(float))
    dep, den = d["snod"].to_numpy(float), d["sden"].to_numpy(float)
    deep = np.clip(dep - 0.25, 0, None)
    return dict(step_km=d["sl_m"].to_numpy(float) / 1000, step_log=np.log(np.clip(d["sl_m"].to_numpy(float), 15, None)), elev=d["elev.z"].to_numpy(float),
                elev_sq=d["elev.z"].to_numpy(float) ** 2, canopy=d["canopy"].to_numpy(float), canopy_focal=d["canopy_focal"].to_numpy(float), north=np.cos(a),
                snod=dep, snod_sq=dep ** 2, deep=deep, sden=den, deep_soft=deep * np.clip(250 - den, 0, None) / 100,
                wolf=d["wolf_index"].to_numpy(float), cougar=d["coug_index"].to_numpy(float))


class Table:
    """Steps x alternatives (the used one first). Values are scaled over all rows of the table; products use the scaled parts."""

    def __init__(self, d, block):
        lost = [c for c in NEED if c not in d]
        if lost:
            raise ValueError(f"the table lacks {lost}")
        d = d.assign(_o=np.arange(len(d)))
        key = d["indiv_step_n"].astype(str)
        code, names = pd.factorize(key)
        d = d.assign(_s=code).sort_values(["_s", "case_", "_o"], ascending=[True, False, True], kind="stable")
        n = np.bincount(d["_s"])
        one = d.groupby("_s")["case_"].sum().to_numpy() == 1
        self.dropped = int((~(one & (n > 1))).sum())
        ok = (one & (n > 1))[d["_s"]]
        d = d[ok]
        s, pos = np.unique(d["_s"], return_inverse=True)
        first = np.r_[True, pos[1:] != pos[:-1]]
        slot = np.arange(len(d)) - np.maximum.accumulate(np.where(first, np.arange(len(d)), 0))
        self.n, self.C = len(s), int(slot.max()) + 1
        self.mask = np.zeros((self.n, self.C), bool)
        self.mask[pos, slot] = True
        self.scale, self.x = {}, {}
        for k, v in raw_terms(d).items():
            m, sd = np.nanmean(v), np.nanstd(v)
            self.scale[k] = (float(m), float(sd) if sd > 1e-9 else 1.0)
            a = np.zeros((self.n, self.C))
            a[pos, slot] = np.nan_to_num((v - m) / self.scale[k][1])
            self.x[k] = a
        who = pd.Series(names[s]).str.extract(r"^(.*?)[\W_]*\d+$")[0].fillna("")
        k = who.nunique()
        self.by_animal = bool(5 <= k <= 200 and who.value_counts().min() >= 5)
        self.group = pd.factorize(who)[0] if self.by_animal else np.arange(self.n) // block

    def design(self, cols):
        return np.stack([self.x[c] if "_x_" not in c else self.x[c.split("_x_")[0]] * self.x[c.split("_x_")[1]] for c in cols], 2)


def loglik(theta, X, mask, K, want=True):
    """(per step log probability of the used place, gradient of their sum)."""
    n, C, F = X.shape
    w, a = theta[:K * F].reshape(K, F), np.r_[0.0, theta[K * F:]]
    lpi = a - logsumexp(a)
    u = np.where(mask[None], np.einsum("ncf,kf->knc", X, w), -np.inf)
    z = logsumexp(u, axis=2)
    lk = u[:, :, 0] - z
    j = lpi[:, None] + lk
    ll = logsumexp(j, axis=0)
    if not want:
        return ll, None
    q = np.exp(j - ll)                                                   # how likely each way of choosing is, given the step
    g = np.stack([(q[k][:, None] * (X[:, 0] - np.einsum("nc,ncf->nf", np.exp(u[k] - z[k][:, None]), X))).sum(0) for k in range(K)])
    return ll, np.r_[g.ravel(), (q - np.exp(lpi)[:, None]).sum(1)[1:]]


def fit(X, mask, l2, K=1, start=None, n_starts=4, seed=0):
    F = X.shape[2]

    def f(t):
        ll, g = loglik(t, X, mask, K)
        r = np.r_[l2 * t[:K * F], 0.1 * t[K * F:]]
        return -ll.sum() + 0.5 * (r * t).sum(), -g + r
    rng, best = np.random.default_rng(seed), None
    for _ in range(n_starts if K > 1 else 1):
        x0 = np.zeros(F) if K == 1 else np.r_[(start[None] + rng.normal(0, 0.5, (K, F))).ravel(), np.zeros(K - 1)]
        r = minimize(f, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=500))
        best = r if best is None or r.fun < best.fun else best
    return best.x


def cross(T, cols, folds, grid, K=1, n_starts=4, seed=0):
    """(held-out log probability per step, fits, penalties); the penalty is chosen inside the training steps."""
    X, ll, th, pens = T.design(cols), np.full(T.n, np.nan), [], []
    for f in np.unique(folds):
        tr = folds != f
        g = np.unique(T.group[tr])
        hold = np.isin(T.group, np.random.default_rng(seed + 1).permutation(g)[:max(1, len(g) // 4)]) & tr
        inner = {}
        for l2 in grid if len(grid) > 1 else []:
            i = tr & ~hold
            inner[l2] = loglik(fit(X[i], T.mask[i], l2), X[hold], T.mask[hold], 1, False)[0].mean()
        l2 = max(inner, key=inner.get) if inner else grid[0]
        t = fit(X[tr], T.mask[tr], l2)
        if K > 1:
            t = fit(X[tr], T.mask[tr], l2, K, t, n_starts, seed)
        ll[~tr] = loglik(t, X[~tr], T.mask[~tr], K, False)[0]
        th.append(t)
        pens.append(l2)
    return ll, th, pens


def interval(d, group, nb, seed=0):
    _, g = np.unique(group, return_inverse=True)
    s, c, m = np.bincount(g, d), np.bincount(g), g.max() + 1
    w = np.random.default_rng(seed).multinomial(m, np.full(m, 1 / m), size=nb)
    return float(d.mean()), [float(x) for x in np.quantile((w @ s) / np.maximum(w @ c, 1), [.025, .975])]


def surface(T, ths):
    """Log preference of deep soft over deep firm snow, and deep firm over shallow firm, at low and high use of each predator."""
    z = lambda k, v: (v - T.scale[k][0]) / T.scale[k][1]

    def snow(dep, den):
        deep = max(dep - 0.25, 0)
        return dict(snod=z("snod", dep), snod_sq=z("snod_sq", dep ** 2), deep=z("deep", deep), sden=z("sden", den),
                    deep_soft=z("deep_soft", deep * max(250 - den, 0) / 100))
    cols, out = MODELS["full"], []
    pq = {p: np.quantile(T.x[p][T.mask], [.1, .9]) for p in ("wolf", "cougar")}
    mid = {p: float(np.median(T.x[p][T.mask])) for p in pq}
    for name, a, b in (("deep soft (0.9 m, 180) against deep firm (0.9 m, 350)", (0.9, 180), (0.9, 350)),
                       ("deep firm (0.9 m, 350) against shallow firm (0.2 m, 350)", (0.9, 350), (0.2, 350))):
        for p in pq:
            for lev, v in zip(("rare", "often"), pq[p]):
                pr = dict(mid, **{p: v})
                da, db = snow(*a), snow(*b)
                x = np.array([(da[c] - db[c]) if c in da else (da[c.split("_x_")[0]] - db[c.split("_x_")[0]]) * pr[c.split("_x_")[1]] if "_x_" in c else 0.0
                              for c in cols])
                e = [float(t @ x) for t in ths]
                out.append(dict(comparison=name, predator=p, use=lev, log_preference=float(np.mean(e)), low=min(e), high=max(e)))
    return out


def run(cfg):
    o = cfg["snow_predators"]
    nb, seed, grid, gains, terms, surf, res = int(o.get("n_boot", 1000)), int(o.get("seed", 0)), [float(x) for x in o.get("l2_grid", [1, 10, 100])], [], [], [], {}
    for sp, p in o["tables"].items():
        if not os.path.exists(p):
            print(f"WARNING: no table {p}; {sp} left out. It can be downloaded from https://doi.org/10.5061/dryad.0vt4b8hg9 after signing in")
            continue
        T = Table(pd.read_csv(p), int(o.get("block_steps", 50)))
        left = "animals" if T.by_animal else f"runs of {o.get('block_steps', 50)} steps, not animals"
        gs = np.random.default_rng(seed).permutation(np.unique(T.group))
        fold = np.zeros(len(gs), int)
        fold[gs] = np.arange(len(gs)) % int(o.get("n_folds", 5))
        folds = fold[T.group]
        print(f"{sp}: {T.n} steps, {T.C - 1} alternatives, left out: {left}; {T.dropped} steps dropped", flush=True)
        ll, share = {}, {}
        for m, cols in MODELS.items():
            ll[m], th, pens = cross(T, cols, folds, grid, seed=seed)
            w = np.stack(th)
            terms += [dict(species=sp, model=m, way=0, term=c, mean=w[:, j].mean(), low=w[:, j].min(), high=w[:, j].max()) for j, c in enumerate(cols)]
            if m == "full":
                surf += [dict(species=sp, **r) for r in surface(T, th)]
        for K in o.get("modes") or []:
            m = f"full_m{K}"
            ll[m], th, _ = cross(T, MODELS["full"], folds, grid, K, int(o.get("n_starts", 4)), seed)
            F = len(MODELS["full"])
            order = [np.argsort(t[:K * F].reshape(K, F)[:, 0]) for t in th]                        # first = the shortest moves
            w = np.stack([t[:K * F].reshape(K, F)[q] for t, q in zip(th, order)])
            pi = np.stack([np.exp(np.r_[0, t[K * F:]] - logsumexp(np.r_[0, t[K * F:]]))[q] for t, q in zip(th, order)])
            share[m] = pi.mean(0).tolist()
            terms += [dict(species=sp, model=m, way=k, term=c, mean=w[:, k, j].mean(), low=w[:, k, j].min(), high=w[:, k, j].max())
                      for k in range(K) for j, c in enumerate(MODELS["full"])]
        qs = QUESTIONS + [(f"full_m{K}", "full" if K == min(o["modes"]) else f"full_m{K - 1}", f"do {K} ways of choosing say more than fewer?")
                          for K in o.get("modes") or []]
        ans = {}
        for a, b, ask in qs:
            if b not in ll:
                continue
            g, ci = interval(ll[a] - ll[b], T.group, nb, seed)
            ans[f"{a}_vs_{b}"] = dict(ask=ask, gain=g, ci95=ci, passes=bool(ci[0] > 0 and g >= MIN_GAIN))
            gains.append(dict(species=sp, question=ask, model=a, against=b, gain=g, low=ci[0], high=ci[1], passes=ans[f"{a}_vs_{b}"]["passes"]))
        res[sp] = dict(n_steps=T.n, n_groups=int(len(gs)), left_out=left, chance=float(-np.log(T.mask.sum(1)).mean()),
                       logp={m: float(v.mean()) for m, v in ll.items()}, share_of_each_way=share, answers=ans)
    if not res:
        print("STOP: no table; nothing written")
        return None
    od = o["out_dir"]
    os.makedirs(od, exist_ok=True)
    for k, v in dict(gains=gains, terms=terms, surface=surf).items():
        pd.DataFrame(v).to_csv(os.path.join(od, f"snow_{k}.csv"), index=False, float_format="%.4f")
    s = dict(species=res, rule=f"passes = interval above 0 and gain of at least {MIN_GAIN} per step",
             reading="winters 2018-2021 only; predator use is mapped from collars, not timed; published tables, never matched to tracks")
    p = os.path.join(od, "snow_predators.json")
    with open(p + ".tmp", "w") as f:
        json.dump(s, f, indent=1, default=float)
    os.replace(p + ".tmp", p)
    print(json.dumps({sp: {k: v["passes"] for k, v in r["answers"].items()} for sp, r in res.items()}, indent=1))
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    with open(ap.parse_args(argv).yaml) as f:
        if run(yaml.safe_load(f)) is None:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
