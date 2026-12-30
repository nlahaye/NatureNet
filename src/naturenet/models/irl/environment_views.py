"""
Read rewards built on different descriptions of the same environment together: as views, not as rivals for one best score.

    python -m naturenet.models.irl.environment_views classes -y views.yaml      # k-means classes and the placebo, before the fits
    python -m naturenet.models.irl.map_swirl                 -y views.yaml ...  # the fits: same steps, choices, movement terms and folds
    python -m naturenet.models.irl.environment_views read    -y views.yaml

A description is a set of variables (measured, sensor inputs, encoder output) or of classes (SIT-FUSE, k-means). ``read`` asks:

  stands     Does a reward on it predict animals left out better than movement alone? Only then are its preferences read. A placebo
             (classes given to the wrong cells) goes through the same fit and must not stand.
  prefers    What does it like, in named variables? Correlation, within each choice, between its reward and every variable in ``named``, on
             animals left out. ``explained_by_named`` = how much of its reward the named variables account for in animals left out;
             a low value means it sees something they do not name (which may also be noise: read it with ``adds``). It stays below
             1 even for the named variables themselves, because every fold has its own reward: compare it with that of ``measured``.
  agree      Do two descriptions prefer the same cells of the same choice?
  adds       Does it add to the measured variables, and do they add to it? Neither = these steps cannot separate them;
             both = they complement each other.
  where      At what time and in what kind of place does it do better than movement and than the measured variables? Intervals are
             widened for the number of settings looked at. Settings are known before the step.
  modes      With two modes, are the same steps grouped together whatever the description? 0 = as after shifting in time, 1 = always.
  classes    How do classifications of different detail relate (does a finer class lie in one coarser class), and how much of each
             named variable do they carry? Chance = the same after shuffling the finer classes over the cells.

A description that does not stand is not shown to be wrong: it adds nothing to these steps in this form of reward.

Config (added to the yaml of the fits)::

    views:
      classes:
        cube: .../cube.parquet               # space-time sample of the area: k-means never sees the animals' choices
        cube_features: .../encoder/cube.parquet
        features: .../<ds>.parquet           # export_point_features for the choice table
        kmeans: {km_inputs: {block: "raww_*", k: 400}, km_measured: {block: [elevation, slope], k: 400}}
        placebo: state                       # class column handed to the wrong cells
        out: .../<ds>_classes.parquet
      movement: movement
      measured: measured
      placebo: placebo
      models: {sensor_inputs: "what it stands for", ...}       # names under ``models``
      adds: {sensor_inputs: measured_inputs}                   # its model together with the measured variables
      labels: [state, child, km_inputs]
      named: [elevation, slope, ...]
      n_boot: 1000
      n_shifts: 50
      out_dir: ...                             # optional; default the out_dir of the fits

Writes ``environment_views.json``, ``environment_view_{prefers,agree,where,classes}.csv`` and ``figures/environment_views.png``.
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
from naturenet.models.ssf.cluster_levels import KEY, Labeller, _load, resolve_block


# --- classes ---------------------------------------------------------------------------------------------------------------------

def make_classes(cfg, force=False):
    c = cfg["views"]["classes"]
    if os.path.exists(c["out"]) and not force:
        print(f"exists: {c['out']}")
        return c["out"]
    man = json.load(open(cfg["manifest"]))
    cube, tab = _load(c["cube"], c.get("cube_features"), "space-time sample"), _load(man["choices"], c.get("features"), "choices")
    if cube is None or tab is None:
        return None
    tab = tab[(tab["t"] >= 0) & (tab["row"] >= 0)].drop_duplicates(KEY)
    out, seed = tab[KEY].copy(), int(cfg.get("seed", 0))
    for name, s in (c.get("kmeans") or {}).items():
        cols = resolve_block(s["block"], cube.columns, [])
        if set(cols) - set(tab):
            print(f"WARNING: {name}: not in the choice table, left out: {sorted(set(cols) - set(tab))}")
        cols = [x for x in cols if x in tab]
        if not cols:
            print(f"WARNING: {name} skipped: no column of {s['block']}")
            continue
        fit = cube[np.isfinite(cube[cols]).all(axis=1)]
        fit = fit.sample(min(len(fit), int(c.get("max_fit", 300000))), random_state=seed)
        L, ok = Labeller(cols, int(s["k"]), seed).fit(fit), np.isfinite(tab[cols]).all(axis=1).to_numpy()
        v = np.full(len(tab), np.nan)
        v[ok] = L.predict(tab[ok])
        out[name] = v
        print(f"{name}: {L.n} classes from {len(cols)} columns, {ok.mean():.1%} of {len(tab)} cells labelled")
    if c.get("placebo") in tab:
        v, ok = tab[c["placebo"]].to_numpy(float).copy(), tab[c["placebo"]].notna().to_numpy()
        v[ok] = np.random.default_rng(seed).permutation(v[ok])
        out["placebo"] = v
    if len(out.columns) == len(KEY):
        return None
    os.makedirs(os.path.dirname(c["out"]) or ".", exist_ok=True)
    out.to_parquet(c["out"] + ".tmp", index=False, compression="zstd")
    os.replace(c["out"] + ".tmp", c["out"])
    return c["out"]


# --- rewards ---------------------------------------------------------------------------------------------------------------------

def center(v, mask):
    """Values minus the mean of the choice; 0 outside the mask."""
    v = np.where(mask, v, 0.0)
    return np.where(mask, v - v.sum(1, keepdims=True) / np.maximum(mask.sum(1, keepdims=True), 1), 0.0)


def held_out_reward(ch, cfg, spec, rs, folds):
    """(n, cells) reward of every drawn cell, from the one-mode fit that left the animal out, centred within the choice."""
    cols = ch.features(cfg.get("groups") or {}, spec.get("reward"))
    cls, vals = ch.class_array(spec.get("classes"))
    mv = sum(len(ch.move_names[t]) for t in spec["move"])
    U = np.zeros(ch.mask.shape)
    for r, test in zip(rs, folds):
        p = ms._parts(r["theta"], (1, mv, len(cols), tuple(len(v) for v in vals), 0))[0]
        u = np.zeros((int(test.sum()), ch.mask.shape[1]))
        if cols:
            u += np.einsum("ncf,f->nc", ch.reward_array(cols, ~test)[0][test][:, 1:], np.asarray(p["w"])[0])
        for j, c in enumerate(cls):
            u += np.r_[0.0, np.asarray(p[f"c{j}"])[0]][c[test][:, 1:]]
        U[test] = u
    return center(U, ch.mask)


def by_animal(uid, *v):
    u, a = np.unique(uid, return_inverse=True)
    return np.stack([np.bincount(a, x, len(u)) for x in v], 1)


def draws(uid, n_boot, seed):
    m = len(np.unique(uid))
    return np.random.default_rng(seed).multinomial(m, np.full(m, 1 / m), size=n_boot).astype(float)


def correlation(a, b, uid, w):
    """Correlation within choices, and its interval over animals."""
    s = by_animal(uid, (a * b).sum(1), (a * a).sum(1), (b * b).sum(1))

    def f(x):
        with np.errstate(invalid="ignore", divide="ignore"):
            return x[..., 0] / np.sqrt(x[..., 1] * x[..., 2])
    q = f(w @ s)
    q = q[np.isfinite(q)]
    return float(f(s.sum(0))), [float(x) for x in np.quantile(q, [.025, .975])] if len(q) else [np.nan, np.nan]


def gain(d, uid, w, tail=.025):
    """Mean of a difference per step, and its interval over animals."""
    s = by_animal(uid, d, np.ones(len(d)))
    b = w @ s
    return float(d.mean()), [float(x) for x in np.quantile(b[:, 0] / np.maximum(b[:, 1], 1e-12), [tail, 1 - tail])]


def explained_by(U, V, mask, folds):
    """Share of a reward that a linear mix of the variables reproduces in animals left out; the mix is fitted on the others."""
    ok, err = mask, 0.0
    for test in folds:
        A, B = V[~test][ok[~test]], V[test][ok[test]]
        G = A.T @ A
        w = np.linalg.solve(G + 1e-3 * np.trace(G) / len(G) * np.eye(len(G)), A.T @ U[~test][ok[~test]])
        err += ((U[test][ok[test]] - B @ w) ** 2).sum()
    t = (U ** 2).sum()
    return float(1 - err / t) if t > 0 else np.nan


def settings(ch):
    """{name: steps}: when and where, known before the step (the current cell, not the one gone to)."""
    f, here, out = ch.first, ch.tab.iloc[ch.stay_rows].reset_index(drop=True), {}
    if "dark" in f:
        out["dark"], out["light"] = f["dark"].to_numpy(float) > 0.5, f["dark"].to_numpy(float) <= 0.5
    m = pd.DatetimeIndex(f["time_start"]).month
    out["November-April"], out["May-October"] = np.asarray((m >= 11) | (m <= 4)), np.asarray((m >= 5) & (m <= 10))
    ps = f["prev_stay"].to_numpy(float)
    out["stayed before"], out["moved before"] = ps > 0.5, ps <= 0.5
    if "lc_forest" in here:
        v = here["lc_forest"].to_numpy(float)
        out["in forest"], out["in the open"] = v > 0.5, v <= 0.5
    for c, hi, lo in (("elevation", "higher ground", "lower ground"), ("road_dist_km_all_log", "far from roads", "near roads"),
                      ("fam_log_n", "familiar place", "unfamiliar place")):
        if c in here:                                         # compared with the animal's own usual place
            v = here[c].to_numpy(float)
            d = v - pd.Series(v).groupby(ch.uid).transform("median").to_numpy()
            out[hi], out[lo] = d > 0, d <= 0
    return {k: v for k, v in out.items() if v.sum() >= 100}


# --- classifications -------------------------------------------------------------------------------------------------------------

def compare_classes(d, labels, named, seed=0, max_n=40000):
    """Pairs of classifications on the cells of the choices, and the named variables each one carries."""
    from sklearn.metrics import adjusted_mutual_info_score
    d = d[[*KEY, *labels, *named]].drop_duplicates(KEY)
    d = d[d[labels].notna().all(axis=1)]
    d = d.sample(min(len(d), max_n), random_state=seed)
    rng, L = np.random.default_rng(seed), {c: np.unique(d[c], return_inverse=True)[1] for c in labels}
    z = d[named].to_numpy(float)
    z = (z - np.nanmean(z, 0)) / np.where(np.nanstd(z, 0) > 1e-9, np.nanstd(z, 0), np.nan)
    rows, carry = [], []
    for c, v in L.items():
        K = v.max() + 1
        e, by = ml.explained(z, v, K), ml.explained(z, rng.permutation(v), K)
        carry += [dict(labels=c, n_classes=int(K), variable=x, carried=a, by_chance=b, beyond_chance=(a - b) / max(1 - b, 1e-9)) for x, a, b in zip(named, e, by)]
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            f, c = (a, b) if L[a].max() >= L[b].max() else (b, a)
            Kf, Kc = L[f].max() + 1, L[c].max() + 1
            inside = lambda x: float(ml.table(x, L[c], Kf, Kc).max(1).sum() / len(x))
            o, r = inside(L[f]), np.mean([inside(rng.permutation(L[f])) for _ in range(5)])
            rows.append(dict(finer=f, n_finer=int(Kf), coarser=c, n_coarser=int(Kc), inside=o, by_chance=float(r), inside_adjusted=float((o - r) / max(1 - r, 1e-9)),
                             shared_information=float(adjusted_mutual_info_score(L[f], L[c])), n_cells=len(d)))
    return rows, carry


# --- all together --------------------------------------------------------------------------------------------------------------

def picture(names, named, P, A, stands, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("NOTE: no matplotlib; figure skipped")
        return
    fig, ax = plt.subplots(1, 2, figsize=(5 + 0.42 * len(named) + 0.75 * len(names), 2.6 + 0.42 * len(names)), constrained_layout=True,
                           gridspec_kw=dict(width_ratios=[max(len(named), 4), max(len(names), 3) * 1.4]))
    lab = [n if stands[n] else f"{n} (does not stand)" for n in names]
    m = max(float(np.nanmax(np.abs(P))), 1e-6)
    h = ax[0].imshow(P, cmap="RdBu_r", vmin=-m, vmax=m, aspect="auto")
    ax[0].set_xticks(range(len(named)), named, rotation=90, fontsize=8)
    ax[0].set_yticks(range(len(names)), lab, fontsize=8)
    ax[0].set_title("What each description prefers\n(correlation with named variables within a choice)", fontsize=9)
    fig.colorbar(h, ax=ax[0], shrink=0.8)
    h = ax[1].imshow(A, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    for i in range(len(names)):
        for j in range(len(names)):
            ax[1].text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=7, color="black" if A[i, j] > 0.6 else "white")
    ax[1].set_xticks(range(len(names)), names, rotation=90, fontsize=8)
    ax[1].set_yticks([])
    ax[1].set_title("Do they prefer the same cells?\n(correlation of rewards within a choice)", fontsize=9)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def read(cfg):
    vc, ch = cfg["views"], ms.load(cfg)
    nb, ns, seed, od = int(vc.get("n_boot", 1000)), int(vc.get("n_shifts", 50)), int(cfg.get("seed", 0)), vc.get("out_dir") or cfg["out_dir"]
    folds, uid, w = ms.folds_of(ch, cfg), ch.uid, draws(ch.uid, nb, seed)
    base, meas = vc.get("movement", "movement"), vc.get("measured", "measured")

    def fits(name, K):
        r = ml.fits(ch, cfg, name, K) if name in cfg["models"] else None
        if r is None:
            print(f"WARNING: {name} k={K}: fits missing; left out")
        return r
    held = lambda rs: np.sum([np.where(t, r["logp_total"], 0) for r, t in zip(rs, folds)], 0)
    one = {n: fits(n, 1) for n in dict.fromkeys([base, *vc["models"], *(vc.get("adds") or {}).values()])}
    one = {n: r for n, r in one.items() if r is not None}
    if base not in one or not set(vc["models"]) & set(one):
        print("STOP: the movement model and at least one description are needed")
        return None
    lp, names = {n: held(r) for n, r in one.items()}, [n for n in vc["models"] if n in one]
    passes = lambda g, ci: bool(ci[0] > 0 and g >= ms.MIN_GAIN)
    out = {n: dict(stands_for=vc["models"][n], logp_total=float(lp[n].mean())) for n in names}
    for n in names:
        g, ci = gain(lp[n] - lp[base], uid, w)
        out[n].update(gain_over_movement=g, gain_ci95=ci, stands=passes(g, ci))
    placebo = vc.get("placebo")
    if out.get(placebo, {}).get("stands"):
        print("WARNING: the placebo stands: classes on the wrong cells predict better than movement; do not trust the other class rewards")
    # preferences
    U = {n: held_out_reward(ch, cfg, cfg["models"][n], one[n], folds) for n in names}
    named = [c for c in vc["named"] if c in ch.tab and ch.tab[c].notna().any()]
    if set(vc["named"]) - set(named):
        print(f"WARNING: no such variables, left out: {sorted(set(vc['named']) - set(named))}")
    V = np.empty(ch.mask.shape + (len(named),), np.float32)
    for j, c in enumerate(named):
        v = ch.tab[c].to_numpy(float)
        v = np.nan_to_num((v - np.nanmean(v)) / (np.nanstd(v) or 1))
        V[..., j] = center(np.where(ch.mask, v[ch.row[:, 1:]], 0), ch.mask)
    pref, P = [], np.zeros((len(names), len(named)))
    for i, n in enumerate(names):
        out[n]["explained_by_named"] = explained_by(U[n], V, ch.mask, folds)
        for j, c in enumerate(named):
            r, ci = correlation(U[n], V[..., j], uid, w)
            P[i, j] = r
            pref.append(dict(model=n, variable=c, correlation=r, low=ci[0], high=ci[1], clear=bool(ci[0] > 0 or ci[1] < 0), stands=out[n]["stands"]))
    # where two descriptions want the same
    agree, A = [], np.eye(len(names))
    for i, a in enumerate(names):
        for j in range(i + 1, len(names)):
            r, ci = correlation(U[a], U[names[j]], uid, w)
            A[i, j] = A[j, i] = r
            agree.append(dict(a=a, b=names[j], same_cells=r, low=ci[0], high=ci[1], both_stand=out[a]["stands"] and out[names[j]]["stands"]))
    # what is held in common
    good = [n for n in names if out[n]["stands"] and n != placebo]
    d, common = pd.DataFrame(pref), {}
    x = d[d["model"].isin(good)]
    for c, g in x.groupby("variable", sort=False):
        s = np.sign(g["correlation"]) * g["clear"]
        up, down = g["model"][s > 0].tolist(), g["model"][s < 0].tolist()
        kind = "none" if not up and not down else "opposed" if up and down else "all" if len(up or down) == len(good) else "some"
        common.setdefault(kind, {})[c] = (("+" if up else "-") if kind == "all" else dict(more=up, less=down) if kind != "none" else "")
    short = dict(all=", ".join(f"{c} {v}" for c, v in common.get("all", {}).items()),
                 **{k: "; ".join(f"{c} (+ {', '.join(v['more']) or 'none'} / - {', '.join(v['less']) or 'none'})" for c, v in common.get(k, {}).items()) for k in ("opposed", "some")})
    # does it add?
    for n, both in (vc.get("adds") or {}).items():
        if n in out and both in lp and meas in lp:
            g, ci = gain(lp[both] - lp[meas], uid, w)
            h, cj = gain(lp[both] - lp[n], uid, w)
            a, b = passes(g, ci), passes(h, cj)
            out[n].update(adds_to_measured=g, adds_to_measured_ci95=ci, measured_adds_to_it=h, measured_adds_to_it_ci95=cj,
                          relation="complement" if a and b else "covers the measured variables" if a else "covered by the measured variables" if b else "not separated by these data")
    # where it helps
    S, where = settings(ch), []
    for n in names:
        for ref in (base, meas):
            if ref in lp and ref != n:
                for s, k in S.items():
                    g, ci = gain((lp[n] - lp[ref])[k], uid[k], draws(uid[k], nb, seed), .025 / len(S))
                    where.append(dict(model=n, against=ref, setting=s, gain=g, low=ci[0], high=ci[1], clear=bool(ci[0] > 0 or ci[1] < 0), n_steps=int(k.sum()),
                                      n_animals=len(np.unique(uid[k]))))
    # two modes
    two, rng, modes = {n: fits(n, 2) for n in dict.fromkeys([base, *names])}, np.random.default_rng(seed), []
    two = {n: np.sum([np.where(t, r["modes"].argmax(1), 0) for r, t in zip(rs, folds)], 0) for n, rs in two.items() if rs is not None}
    idx = [[np.flatnonzero(t & (uid == u)) for u in np.unique(uid[t])] for t in folds]
    for i, a in enumerate(two):
        for b in list(two)[i + 1:]:
            same = lambda y: float(np.sum([max((two[a][t] == y[t]).sum(), (two[a][t] != y[t]).sum()) for t in folds]) / ch.n)
            o, c = same(two[b]), np.mean([same(ml.shift(two[b], sum(idx, []), rng)) for _ in range(ns)])
            modes.append(dict(a=a, b=b, same_steps=o, by_chance=float(c), same_steps_adjusted=float((o - c) / max(1 - c, 1e-9))))
    labels = [c for c in vc.get("labels") or [] if c in ch.tab and ch.tab[c].notna().any()]
    pairs, carry = compare_classes(ch.tab, labels, named, seed) if labels else ([], [])
    os.makedirs(od, exist_ok=True)
    for k, v in dict(prefers=pref, agree=agree, where=where, modes=modes, classes=pairs, classes_carry=carry).items():
        if v:
            pd.DataFrame(v).to_csv(os.path.join(od, f"environment_view_{k}.csv"), index=False, float_format="%.4f")
    picture(names, named, P, A, {n: out[n]["stands"] for n in names}, os.path.join(od, "figures", "environment_views.png"))
    s = dict(views=out, preferences_held_by=common, in_short=short, placebo_stands=out.get(placebo, {}).get("stands"), n_steps=int(ch.n), n_animals=len(np.unique(uid)),
             reading="descriptions are views of the same choices, not candidates for one best score; preferences count only where a description stands")
    p = os.path.join(od, "environment_views.json")
    with open(p + ".tmp", "w") as f:
        json.dump(s, f, indent=1, default=float)
    os.replace(p + ".tmp", p)
    print(json.dumps({n: {k: v.get(k) for k in ("stands", "gain_over_movement", "explained_by_named", "relation")} for n, v in out.items()}, indent=1))
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["classes", "read"])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    if (make_classes(cfg, a.force) if a.what == "classes" else read(cfg)) is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
