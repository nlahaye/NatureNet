"""
Read the fits with different numbers of modes together: as levels of detail of the same movement, not as rivals for one best number.

    python -m naturenet.models.irl.mode_levels -y <the yaml used for the fits, with a ``levels`` block>

Nothing is fitted here and no level is chosen. For each model in ``levels: {models: [...]}`` it asks:

  links       Does each mode of a finer level sit inside one mode of the coarser level (a hierarchy), or do the steps regroup
              (another view)? ``nesting`` = share of steps whose fine mode lies in its main coarse mode, both from the fit that left the
              animal out. Large coarse modes give high values by chance: ``nesting_adjusted`` is 0 at the value found when each animal's
              coarse modes are shifted in time, and 1 when every fine mode lies in one coarse mode.
  modes       What is each mode, and may it be interpreted? Four checks, none of them against another level:
              returns     the same steps are grouped again when other animals are left out (mean Jaccard overlap between folds)
              in_new      it occurs in most new animals and differs from the other modes there in the same way (needs ``new_dir``)
              nameable    it differs from the other modes in at least one variable, within animals, interval over animals clear of 0
              not_tiny    it holds more than a sliver of the steps
              A mode is inferred from the step itself, so modes always differ somewhat in movement; ``named_by_setting`` lists the
              differences in time and habitat only. Folds share most of their animals, so ``returns`` is on the generous side.
  describes   What does each level bring out? Share of the within-animal variation of each variable that its modes explain, minus the
              share explained after shifting the modes in time.
  responses   Which habitat responses hold at every level (same sign in every fold), and in every model?
  starts      Is the hierarchy made by the fitting? One start of each fit is the fit with one mode fewer. ``independent_dir`` holds fits
              without that start: their nesting, and how far they group the steps in the same way.

The limits below are conventions for reading, not tests. Passing them does not prove that a mode is a behaviour.

Config (added to the yaml of the fits)::

    levels:
      models: [base_shared, measured_familiar, movement]
      new_animals: <manifest>          # and the folder of the fits scored on them
      new_dir: .../<ds>_modes10_new
      independent_dir: .../<ds>_modes10_free
      limits: {returns: 0.5, share: 0.05, difference: 0.3, in_animals: 0.5, same_profile: 0.5}
      n_shifts: 50
      n_boot: 500

The states of the marine HMM (``layered_reward hmm --states K``) are read in the same way, from the layered_reward yaml::

    levels:
      source: hmm
      split: animal
      variables: [trip_day, lat]       # columns of steps.parquet that describe the setting; distance and turning are always used
      tables: [.../more.parquet]       # optional: more columns, joined on ctx

There ``new_dir``, ``independent_dir`` and ``responses`` do not apply (the HMM has no reward and every fit starts on its own).

Writes ``mode_levels.json``, ``mode_level_{links,modes,describes,responses}.csv`` and ``figures/levels_<model>.png``. Levels whose
fits are missing are left out with a warning.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from naturenet.models.irl import map_swirl as ms

LIMITS = dict(returns=0.5, share=0.05, difference=0.3, in_animals=0.5, same_profile=0.5)
MOVES = ("stays", "distance_log", "ahead")


# --- labels ---------------------------------------------------------------------------------------------------------------------

def fits(ch, cfg, name, K):
    """Results of every fold, or None. One mode of a shared reward is the plain model."""
    spec = ms.usable_models(ch, cfg).get(name)
    if spec is None:
        return None
    if K == 1:
        name, spec = ms.one_mode_name(cfg, name, spec)
    rs = [ms._read(os.path.join(cfg["out_dir"], "fits", f"{name}_k{K}_f{f}.npz"), ms._key(ch, spec, cfg, K)) for f in range(len(ms.folds_of(ch, cfg)))]
    return None if any(r is None for r in rs) else rs


def table(a, b, Ka, Kb):
    return np.bincount(a * Kb + b, minlength=Ka * Kb).reshape(Ka, Kb).astype(float)


def match(ref, other, K):
    """``other`` renumbered so that it agrees best with ``ref``."""
    from scipy.optimize import linear_sum_assignment
    i, j = linear_sum_assignment(-table(ref, other, K, K))
    new = np.empty(K, int)
    new[j] = i
    return new[other]


def jaccard(a, b, K):
    c = table(a, b, K, K)
    return np.diag(c) / np.maximum(c.sum(0) + c.sum(1) - np.diag(c), 1)


def common_labels(rs, folds, K):
    """(held-out mode of every step in one numbering, mean overlap of each mode between folds or None)."""
    hard = [r["modes"].argmax(1) for r in rs]
    if len(hard) == 1:
        return hard[0], None
    agree = [np.mean([ms.same_mode(a, b, max(K, 3)) if K > 2 else (match(a, b, K) == a).mean() for b in hard]) for a in hard]
    ref = hard[int(np.argmax(agree))]
    hard = [match(ref, h, K) for h in hard]
    out = np.zeros(len(ref), int)
    for h, t in zip(hard, folds):
        out[t] = h[t]
    return out, np.mean([jaccard(hard[a], hard[b], K) for a in range(len(hard)) for b in range(a)], 0)


def shift(x, idx, rng):
    """Every animal's modes moved in time by a random number of steps."""
    y = x.copy()
    for i in idx:
        y[i] = np.roll(x[i], rng.integers(1, max(len(i), 2)))
    return y


def nesting(fine, coarse, uid, Kf, Kc, rng, n_shifts=50, n_boot=500):
    """Nesting of one labelling in another, its value by chance, the adjusted value and its interval over animals."""
    u, a = np.unique(uid, return_inverse=True)
    idx = [np.flatnonzero(a == i) for i in range(len(u))]
    tab = lambda c: np.bincount((a * Kf + fine) * Kc + c, minlength=len(u) * Kf * Kc).reshape(len(u), Kf, Kc).astype(float)
    val = lambda t: t.max(-1).sum(-1) / t.sum((-1, -2))
    T, N = tab(coarse), np.stack([tab(shift(coarse, idx, rng)) for _ in range(n_shifts)])
    adj = lambda o, c: (o - c) / np.maximum(1 - c, 1e-9)
    o, c = float(val(T.sum(0))), float(val(N.sum(1)).mean())
    w = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=n_boot).astype(float)
    bo = val(np.einsum("ba,afc->bfc", w, T))
    bc = np.mean([val(np.einsum("ba,afc->bfc", w, x)) for x in N], 0)
    q = np.quantile(adj(bo, bc), [.025, .975])
    return dict(nesting=o, by_chance=c, nesting_adjusted=float(adj(o, c)), ci95=[float(x) for x in q])


# --- what modes are ------------------------------------------------------------------------------------------------------------

def variables(ch, cfg):
    """(names, (n, F) values): movement of the step, time, and the measured variables at the cell the animal went to."""
    f, go = ch.first, ch.bin > 0
    ring = np.where(go, (ch.bin - 1) // ms.N_SECTORS, 0)
    mid = (ch.edges[:-1] + ch.edges[1:]) / 2
    ang = ((ch.bin - 1) % ms.N_SECTORS) * 2 * np.pi / ms.N_SECTORS
    out = dict(stays=(~go).astype(float), distance_log=np.where(go, np.log(mid[ring]), np.nan),
               ahead=np.where(go & (f["prev_stay"].to_numpy(float) == 0), np.cos(ang - f["prev_bearing"].to_numpy(float)), np.nan))
    cols = ["dark", "season_sin", "season_cos"]
    for s in (cfg.get("groups") or {}).values():
        cols += list(s) if isinstance(s, (list, tuple)) else []
    for c in dict.fromkeys(cols):
        if c in f and np.isfinite(f[c].to_numpy(float)).mean() > 0.5:
            out[c] = f[c].to_numpy(float)
    return list(out), np.stack(list(out.values()), 1)


def within(X, uid):
    """Each variable minus the animal's own mean, per standard deviation of what is left."""
    d = pd.DataFrame(X)
    z = (d - d.groupby(uid).transform("mean")).to_numpy().copy()
    sd = np.nanstd(z, 0)
    z[:, sd < 1e-6] = np.nan
    return z / np.where(sd < 1e-6, 1, sd)


def differences(z, lab, uid, K, rng, n_boot=500):
    """(K, F) mean of a mode minus that of the other modes, and its interval over animals."""
    u, a = np.unique(uid, return_inverse=True)
    f = np.isfinite(z)
    S, C = (np.zeros((len(u), K, z.shape[1])) for _ in range(2))
    np.add.at(S, (a, lab), np.where(f, z, 0))
    np.add.at(C, (a, lab), f.astype(float))

    def diff(s, c):
        with np.errstate(invalid="ignore", divide="ignore"):
            return s / c - (s.sum(-2, keepdims=True) - s) / (c.sum(-2, keepdims=True) - c)
    w = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=n_boot).astype(float)
    b = diff(np.einsum("ba,akf->bkf", w, S), np.einsum("ba,akf->bkf", w, C))
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lo, hi = np.nanquantile(b, .025, axis=0), np.nanquantile(b, .975, axis=0)
    return diff(S.sum(0), C.sum(0)), lo, hi


def explained(z, lab, K):
    """Share of the variation of each variable between modes."""
    f = np.isfinite(z)
    c = np.stack([np.bincount(lab, f[:, j], K) for j in range(z.shape[1])], 1)
    s = np.stack([np.bincount(lab, np.where(f[:, j], z[:, j], 0), K) for j in range(z.shape[1])], 1)
    tot = np.nansum(np.where(f, z, 0) ** 2, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nansum(s ** 2 / np.where(c > 0, c, np.nan), 0) / np.where(tot > 0, tot, np.nan)


def profile_match(a, b):
    k = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[k], b[k])[0, 1]) if k.sum() > 2 and a[k].std() > 0 and b[k].std() > 0 else np.nan


# --- one model -----------------------------------------------------------------------------------------------------------------

def responses(ch, cfg, name, got):
    """Reward weight of every term per level, averaged over modes by their use, with its range over folds."""
    spec, rows = cfg["models"][name], []
    if not spec.get("reward"):
        return rows
    cols = ch.features(cfg.get("groups") or {}, spec["reward"])
    terms = [f if c is None else f"{f}_x_{c}" for f, c in cols]
    mv = sum(len(ch.move_names[t]) for t in spec["move"])
    sw = len([c for c in spec.get("switching", cfg.get("switching")) or [] if c in ch.tab]) + (0 if spec.get("slow_days") else 1)
    for K, rs in got.items():
        W = np.stack([np.asarray(ms._parts(r["theta"], (K, mv, len(terms), (), sw))[0]["w"]) for r in rs])      # fold, mode, term
        use = np.stack([r["modes"].mean(0) for r in rs])
        v = np.einsum("fk,fkj->fj", use, W)
        same = np.all(v > 0, 0) | np.all(v < 0, 0)
        opposed = np.mean((W.max(1) > 0.05) & (W.min(1) < -0.05), 0)
        rows += [dict(model=name, k=K, term=t, mean=v[:, j].mean(), low=v[:, j].min(), high=v[:, j].max(), same_sign_in_all_folds=bool(same[j]),
                      folds_with_opposed_modes=float(opposed[j])) for j, t in enumerate(terms)]
    return rows


def read_responses(d):
    """Terms that keep their sign at every level of a model, those that do so in every model, and those that turn round."""
    if d.empty:
        return {}
    d = d.assign(s=np.sign(d["mean"]) * d["same_sign_in_all_folds"])
    g = d.groupby(["model", "term"])["s"].agg(["min", "max", "size"])
    size = d.groupby(["model", "term"])["mean"].mean()
    held = {m: {t: size[(m, t)] for t in g.loc[m].index if g.loc[(m, t), "min"] == g.loc[(m, t), "max"] != 0} for m in d["model"].unique()}
    order = lambda x: [f"{t} {'+' if v > 0 else '-'}" for t, v in sorted(x.items(), key=lambda i: -abs(i[1]))]
    out = {m: dict(n_terms=len(g.loc[m]), at_every_level=order(held[m]), at_some_levels=sorted(t for t in g.loc[m].index if t not in held[m] and g.loc[(m, t)][["min", "max"]].abs().max() > 0),
                   turns_round=sorted(t for t in g.loc[m].index if g.loc[(m, t), "min"] < 0 < g.loc[(m, t), "max"])) for m in held}
    if len(held) > 1:
        both = set.intersection(*(set(h) for h in held.values()))
        first = next(iter(held.values()))
        out["every_model_and_level"] = dict(at_every_level=order({t: first[t] for t in both if len({np.sign(h[t]) for h in held.values()}) == 1}))
    return out


def read_model(ch, cfg, name, new=None, free=None):
    """Levels of one ``map_swirl`` model, with new animals, independent starts and habitat responses where they exist."""
    folds, got = ms.folds_of(ch, cfg), {}
    for K in sorted({1, *ms.ks_of(cfg, name, cfg["models"][name])}):
        r = fits(ch, cfg, name, K)
        if r is None:
            print(f"WARNING: {name} k={K}: fits missing; level left out")
        else:
            got[K] = r
    names, X = variables(ch, cfg)
    N = None
    if new is not None:
        nch, ncfg = new
        old = np.flatnonzero(~nch.new)
        pos = np.searchsorted(ch.sid, nch.sid[old])
        fine = (pos < ch.n) & (ch.sid[np.clip(pos, 0, ch.n - 1)] == nch.sid[old])

        def on_new(K):
            r = fits(nch, ncfg, name, K)
            q = None if r is None else r[0]["modes"].argmax(1)
            return None if r is None else (q[old[fine]], q[nch.new])
        N = dict(uid=nch.uid[nch.new], z=within(variables(nch, cfg)[1][nch.new], nch.uid[nch.new]), pos=pos[fine], get=on_new)
    r = read_levels(name, got, folds, ch.uid, names, X, cfg["levels"], int(cfg.get("seed", 0)), N,
                    None if free is None else (lambda K: fits(ch, free, name, K)))
    if r is not None:
        r["responses"] = responses(ch, cfg, name, got)
    return r


def read_levels(name, got, folds, uid, names, X, lc, seed=0, N=None, free=None):
    """Levels of any set of fits. ``got``: {K: [{modes: (n, K) probabilities, logp_total: (n,)} per fold]}, ``folds``: the steps each fold
    left out, ``uid``: animal of every step (steps in time order within an animal), ``names``, ``X``: what describes the steps."""
    lim, n = {**LIMITS, **(lc.get("limits") or {})}, len(uid)
    ns, nb = int(lc.get("n_shifts", 50)), int(lc.get("n_boot", 500))
    rng = np.random.default_rng(seed)
    ks = [K for K in sorted(got) if K > 1]
    if not ks:
        return None
    lab = {K: common_labels(got[K], folds, K) for K in ks}
    z = within(X, uid)
    idx = [np.flatnonzero(uid == u) for u in np.unique(uid)]
    held = lambda rs: np.stack([r["modes"].argmax(1) for r in rs])

    def nest(fine, coarse, Kf, Kc):
        """Inside each fold's own pair of fits, on the animals it left out; averaged over folds by steps."""
        r = [(t.sum(), nesting(f[t], c[t], uid[t], Kf, Kc, rng, ns, nb if len(folds) == 1 else 2)) for f, c, t in zip(held(fine), held(coarse), folds)]
        w = np.array([x[0] for x in r], float)
        v = [x[1]["nesting_adjusted"] for x in r]
        return dict(nesting=float(np.average([x[1]["nesting"] for x in r], weights=w)), by_chance=float(np.average([x[1]["by_chance"] for x in r], weights=w)),
                    nesting_adjusted=float(np.average(v, weights=w)), range_over_folds=[min(v), max(v)])
    levels, modes, links, desc = {}, [], [], []
    before = 0.0
    for i, K in enumerate(ks):
        h, jac = lab[K]
        share = np.bincount(h, minlength=K) / n
        d, lo, hi = differences(z, h, uid, K, rng, nb)
        e = dict(k=K, smallest_mode_share=float(share.min()))
        if i:
            c = ks[i - 1]
            e.update(finer_than=c, **nest(got[K], got[c], K, c))
            e["nesting_adjusted_in_2"] = nest(got[K], got[2], K, 2)["nesting_adjusted"] if 2 in got and c != 2 else e["nesting_adjusted"]
            t = table(h, lab[c][0], K, c)
            links += [dict(model=name, k=K, mode=a, coarser_k=c, coarser_mode=b, share_of_mode=t[a, b] / max(t[a].sum(), 1), share_of_steps=t[a, b] / n)
                      for a in range(K) for b in range(c) if t[a, b]]
        nl = None
        if N is not None:
            r = N["get"](K)
            if r is not None:
                from scipy.optimize import linear_sum_assignment
                a, b = linear_sum_assignment(-table(h[N["pos"]], r[0], K, K))
                to = np.empty(K, int)
                to[b] = a
                nl = to[r[1]]
                dn = differences(N["z"], nl, N["uid"], K, rng, 2)[0]
                each = pd.crosstab(N["uid"], nl, normalize="index").reindex(columns=range(K), fill_value=0)
        ex, by = explained(z, h, K), np.mean([explained(z, shift(h, idx, rng), K) for _ in range(ns)], 0)
        desc += [dict(model=name, k=K, variable=v, explained=ex[j], by_chance=by[j], beyond_chance=ex[j] - by[j]) for j, v in enumerate(names)]
        e["explained_beyond_chance"] = {v: round(float(ex[j] - by[j]), 4) for j, v in sorted(enumerate(names), key=lambda x: -np.nan_to_num(ex[x[0]] - by[x[0]]))[:5]}
        n_ok = 0
        for k in range(K):
            clear = (np.abs(d[k]) >= lim["difference"]) & ((lo[k] > 0) | (hi[k] < 0))
            o = [j for j in np.argsort(-np.abs(np.nan_to_num(d[k]))) if clear[j]]
            say = lambda js: ", ".join(f"{names[j]} {d[k, j]:+.2f}" for j in js[:5])
            m = dict(model=name, k=K, mode=k, share=share[k], overlap_between_folds=None if jac is None else jac[k],
                     largest_animal_share=float(np.bincount(np.unique(uid, return_inverse=True)[1][h == k]).max() / max((h == k).sum(), 1)) if (h == k).any() else np.nan,
                     named_by_movement=say([j for j in o if names[j] in MOVES]), named_by_setting=say([j for j in o if names[j] not in MOVES]))
            ok = dict(returns=None if jac is None else bool(jac[k] >= lim["returns"]), nameable=bool(o), not_tiny=bool(share[k] >= lim["share"]), in_new=None)
            if nl is not None:
                m.update(share_new=float((nl == k).mean()), new_animals_with_it=float((each[k] >= 0.02).mean()), same_profile_in_new=profile_match(d[k], dn[k]))
                ok["in_new"] = bool(m["share_new"] >= lim["share"] and m["new_animals_with_it"] >= lim["in_animals"] and m["same_profile_in_new"] >= lim["same_profile"])
            m.update(ok, readable=all(v is not False for v in ok.values()), not_checked=" ".join(a for a, v in ok.items() if v is None))
            n_ok += m["readable"]
            modes.append(m)
        e.update(n_readable_modes=n_ok, readable_share_of_steps=float(sum(share[m["mode"]] for m in modes if m["model"] == name and m["k"] == K and m["readable"])))
        lp = float(np.sum([r["logp_total"][t].sum() for r, t in zip(got[K], folds)]) / n)
        e.update(logp_total=lp, gain_over_coarser=lp - before if i else None)
        before = lp
        levels[f"{name}_k{K}"] = e
    # fits that did not start from the coarser one
    if free is not None:
        last, any_free = None, False
        for K in ks:
            if K == 2:
                last = (2, got[2])
                continue
            r = free(K)
            if r is None:
                last = None
                continue
            any_free, e = True, levels[f"{name}_k{K}"]
            e["independent_same_steps"] = float(np.mean([(match(a, b, K) == a).mean() for a, b in zip(held(got[K]), held(r))]))
            e["independent_logp_minus_this"] = float(np.sum([(x["logp_total"] - y["logp_total"])[t].sum() for x, y, t in zip(r, got[K], folds)]) / n)
            if last and last[0] == K - 1:
                e["independent_nesting_adjusted"] = nest(r, last[1], K, K - 1)["nesting_adjusted"]
            last = (K, r)
        if not any_free:
            print(f"NOTE: no independent-start fits for {name}")
    return dict(levels=levels, modes=modes, links=links, describes=desc, responses=[], labels={K: lab[K][0] for K in ks})


def picture(res, name, path):
    """Levels from left to right, bars = share of steps per mode, bands = steps they share; pale = not readable."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("NOTE: no matplotlib; figure skipped")
        return
    ks, lab = list(res["labels"]), res["labels"]
    n, ok = len(lab[ks[0]]), {(m["k"], m["mode"]): m["readable"] for m in res["modes"]}
    fig, ax = plt.subplots(figsize=(max(5, 1.5 * len(ks) + 1), 5))
    col, gap, top = plt.get_cmap("tab10"), 0.015, {}
    order = {ks[0]: list(range(ks[0]))}
    for a, b in zip(ks, ks[1:]):                                          # finer modes next to their main coarser mode
        t = table(lab[b], lab[a], b, a)
        rank = np.argsort(order[a])
        order[b] = sorted(range(b), key=lambda m: (rank[int(t[m].argmax())], -t[m].sum()))
    tint = {(ks[0], m): m for m in range(ks[0])}
    for x, K in enumerate(ks):
        y = 0.0
        if x:
            t = table(lab[K], lab[ks[x - 1]], K, ks[x - 1])
            tint.update({(K, m): tint[(ks[x - 1], int(t[m].argmax()))] for m in range(K)})
        for m in order[K]:
            s = (lab[K] == m).sum() / n
            top[(K, m)] = y
            ax.bar(x, s, 0.16, y, color=col(tint[(K, m)] % 10), alpha=1 if ok[(K, m)] else 0.35, edgecolor="black", linewidth=0.6)
            if s > 0.03:
                ax.text(x, y + s / 2, str(m), ha="center", va="center", fontsize=8)
            y += s + gap
    for x, (a, b) in enumerate(zip(ks, ks[1:])):
        t, ya, yb = table(lab[a], lab[b], a, b) / n, {m: top[(a, m)] for m in range(a)}, {m: top[(b, m)] for m in range(b)}
        for i in order[a]:
            for j in order[b]:
                s = t[i, j]
                if s > 0.003:
                    u = np.linspace(0, 1, 20)
                    c, xx = u * u * (3 - 2 * u), x + 0.08 + 0.84 * u
                    lo = ya[i] + (yb[j] - ya[i]) * c
                    ax.fill_between(xx, lo, lo + s, color=col(tint[(a, i)] % 10), alpha=0.3, linewidth=0)
                ya[i] += s
                yb[j] += s
    ax.set_xticks(range(len(ks)), [f"{K} modes" for K in ks])
    ax.set_yticks([])
    ax.set_xlim(-0.3, len(ks) - 0.7)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"{name}: how the steps are grouped at each level\n(numbers = modes, colour = main two-mode group, pale = does not pass the checks)" if ks[0] == 2 else name, fontsize=10)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def read_hmm(cfg):
    """Levels of the HMM states of ``layered_reward``: state of a step from the steps up to and including it, as in the other fits."""
    import glob

    from scipy import stats
    lc, od = cfg["levels"], cfg["out_dir"]
    split = lc.get("split", "animal")
    where = {int(os.path.basename(p)[1:]): os.path.join(p, "fits", f"hmm_{split}") for p in glob.glob(os.path.join(od, "hmm_states", "k*"))}
    where[int(cfg["hmm"]["states"])] = os.path.join(od, "fits", f"hmm_{split}")
    sc = {}
    for K, p in sorted(where.items()):
        if os.path.exists(os.path.join(p, "scores.parquet")):
            sc[K] = pd.read_parquet(os.path.join(p, "scores.parquet")).drop_duplicates("ctx").set_index("ctx")
        else:
            print(f"WARNING: hmm k={K}: fits missing; level left out")
    if not sc:
        return None
    s = pd.read_parquet(cfg.get("steps_parquet") or os.path.join(od, "steps.parquet"))
    s = s[s["rep"] == 0].sort_values(["uid", "time_start"]).set_index("ctx")
    for t in lc.get("tables") or []:
        if os.path.exists(t):
            x = pd.read_parquet(t).drop_duplicates("ctx").set_index("ctx")
            s = s.join(x[[c for c in x if c not in s]])
        else:
            print(f"WARNING: table not found: {t}")
    ctx = s.index[np.logical_and.reduce([s.index.isin(x.index) for x in sc.values()])]
    s, fold = s.loc[ctx], next(iter(sc.values())).loc[ctx, "fold"].to_numpy()
    if any((x.loc[ctx, "fold"].to_numpy() != fold).any() for x in sc.values()):
        raise SystemExit("STOP: the numbers of states were fitted with different folds")
    got = {}
    for K, x in sc.items():
        got[K], lp = [], x.loc[ctx, "logp"].to_numpy()
        for f in np.unique(fold):
            q = np.load(os.path.join(where[K], f"fold{f}.npz"))
            pr = np.exp(q["log_prior"][pd.Index(q["ctx"]).get_indexer(ctx)])
            e = np.column_stack([stats.gamma.pdf(s["sl"].clip(lower=1.0), a, scale=b) * stats.vonmises.pdf(s["ta"], c) for a, b, c, _ in q["params"]])
            got[K].append(dict(modes=pr * e / np.maximum((pr * e).sum(1, keepdims=True), 1e-300), logp_total=lp))
    v = {"distance_log": np.log(s["sl"].clip(lower=1.0)), "ahead": np.cos(s["ta"])}
    for c in lc.get("variables") or []:
        if c in s:
            v[c] = s[c].astype(float)
        else:
            print(f"WARNING: no column {c}; left out")
    return read_levels("hmm", got, [np.flatnonzero(fold == f) for f in np.unique(fold)], s["group_id"].astype(str).to_numpy(), list(v),
                       np.column_stack(list(v.values())), lc, int(cfg.get("seed", 0)))


def run(cfg):
    lc = cfg.get("levels") or {}
    if lc.get("source") == "hmm":
        r = read_hmm(cfg)
        return None if r is None else write(cfg, {"hmm": r}, False)
    ch = ms.load(cfg)
    new = free = None
    if lc.get("new_animals") and os.path.exists(lc["new_animals"]) and lc.get("new_dir"):
        c = dict(cfg, new_animals=lc["new_animals"], out_dir=lc["new_dir"])
        new = (ms.load(c), c)
    elif lc.get("new_dir"):
        print("WARNING: no table of new animals; that check is left out")
    if lc.get("independent_dir"):
        free = dict(cfg, grow=False, out_dir=lc["independent_dir"])
    got = {}
    for name in lc.get("models") or list(cfg["models"]):
        if name not in cfg["models"]:
            print(f"WARNING: no such model: {name}")
            continue
        r = read_model(ch, dict(cfg, levels=lc), name, new, free)
        if r is not None:
            got[name] = r
    return write(cfg, got, new is not None) if got else None


def write(cfg, got, checked_new):
    lc, od, out, d = cfg["levels"], cfg["out_dir"], {}, {}
    for name, r in got.items():
        out.update(r["levels"])
        picture(r, name, os.path.join(od, "figures", f"levels_{name}.png"))
    for k in ("links", "modes", "describes", "responses"):
        d[k] = pd.DataFrame(sum((r[k] for r in got.values()), []))
        if len(d[k]):
            d[k].to_csv(os.path.join(od, f"mode_level_{k}.csv"), index=False, float_format="%.4f")
    s = dict(limits={**LIMITS, **(lc.get("limits") or {})}, new_animals_checked=checked_new, levels=out, responses=read_responses(d["responses"]),
             reading="levels are views of the same steps, not candidates for one best number; the limits are conventions")
    p = os.path.join(od, "mode_levels.json")
    with open(p + ".tmp", "w") as f:
        json.dump(s, f, indent=1, default=float)
    os.replace(p + ".tmp", p)
    print(json.dumps({m: {k: e.get(k) for k in ("n_readable_modes", "nesting_adjusted", "independent_nesting_adjusted")} for m, e in out.items()}, indent=1, default=float))
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    with open(ap.parse_args(argv).yaml) as f:
        if run(yaml.safe_load(f)) is None:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
