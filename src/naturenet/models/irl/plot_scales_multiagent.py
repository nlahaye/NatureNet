"""
Figures for run_scales_multiagent.

    python -m naturenet.models.irl.plot_scales_multiagent -y config/swirl/scales_multiagent.yaml [--K 2]
           [--coupling all | temporal ...] [--primary proximity_wide] [--out <out_dir>/ma_scales_plots]
    # several configs (e.g. one HIQL-scales and one SWIRL-scales config) -> one figure with a column per backend:
    python -m naturenet.models.irl.plot_scales_multiagent -y whales_scales_multiagent_kin.yaml \
           whales_scales_multiagent_swirl_kin.yaml --K 5

--coupling: kernels drawn in 1 and 2 (default all = every kernel in ma_cv.csv, one row each); --primary: kernel of
3 and 4 (default proximity_wide when present, else the first). With one backend the file names get _<backend>, so
per-config calls into the same --out no longer overwrite each other.
1  ma_scales_gain.png      held-out gain per step (coupled - independent) by scale variant (columns: backend, rows:
                           kernel), per-animal points, pooled bar; time-shift null replicates (grey points, mean +- sd)
                           and p_gain from ma_summary.json when the nulls ran
2  ma_scales_coupling.png  alpha and beta (fold medians) by variant and kernel, with the null replicates
3  ma_scales_hazard.png    durations variants: full-data hazard h(tau) per intention with w (1 - c[z]) = 0 (no partner
                           or partners agree) vs = 1 (partners in another intention)
4  ma_scales_regimes_<backend>_<variant>.png   regime / intention posteriors of the full-data coupled fit vs time
                           for each animal (first R2 variant per backend), with the partner weight w
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from naturenet.models.irl.run_hiavi_multiagent import read_conf  # noqa: E402
from naturenet.models.irl.run_scales_multiagent import scale_variants  # noqa: E402


def _pair_dir(out_dir, backend, name):
    return os.path.join(out_dir, f"multiagent_{backend}_{name}")


def load_cv(runs):
    """runs: [(out_dir, backend, (name, step, vc))] -> ma_cv rows (+ backend, scale_variant, step, p_gain)."""
    frames = []
    for out_dir, b, (name, step, _) in runs:
        d = _pair_dir(out_dir, b, name)
        f = os.path.join(d, "ma_cv.csv")
        if not os.path.exists(f):
            continue
        x = pd.read_csv(f).assign(backend=b, scale_variant=name, step=step)
        x["p_gain"] = np.nan
        js = os.path.join(d, "ma_summary.json")
        if os.path.exists(js):
            sm = json.load(open(js)).get("K", {})
            for K, kk in sm.items():
                for v, e in (kk.get("variants") or {}).items():
                    if "p_gain" in e:
                        x.loc[(x["K"] == int(K)) & (x["variant"] == v), "p_gain"] = e["p_gain"]
        frames.append(x)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _couplings(cv, K, want):
    have = list(dict.fromkeys(cv.loc[cv["K"] == K, "variant"]))
    return have if not want or want == ["all"] else [c for c in want if c in have]


def plot_gain(cv, K, couplings, path):
    d = cv[(cv["K"] == K) & (cv["variant"].isin(couplings))]
    if d.empty:
        return False
    obs, nul = d[d["null_id"] < 0], d[d["null_id"] >= 0]
    backends = sorted(obs["backend"].unique())
    names = list(dict.fromkeys(obs.sort_values(["step", "scale_variant"])["scale_variant"]))
    rows = [c for c in couplings if c in set(obs["variant"])]
    fig, axes = plt.subplots(len(rows), len(backends), figsize=(max(4.5, 0.75 * len(names) + 2.5) * len(backends),
                                                                 3.0 * len(rows) + 0.6),
                             squeeze=False, sharex=True)
    for r, cpl in enumerate(rows):
        for ax, b in zip(axes[r], backends):
            for i, n in enumerate(names):
                o = obs[(obs["backend"] == b) & (obs["scale_variant"] == n) & (obs["variant"] == cpl)]
                if o.empty:
                    continue
                pooled = o["d_total"].sum() / max(o["n_test_steps"].sum(), 1)
                ax.bar(i, pooled, color="C%d" % int(o["step"].iloc[0] or 0), alpha=0.55, width=0.6)
                jit = np.random.default_rng(i).uniform(-0.2, 0.2, len(o))
                ax.scatter(i + jit, o["d_per_step"], s=7, color="k", zorder=3, lw=0)
                nu = nul[(nul["backend"] == b) & (nul["scale_variant"] == n) & (nul["variant"] == cpl)]
                if len(nu):
                    g = nu.groupby("null_id").apply(lambda x: x["d_total"].sum() / max(x["n_test_steps"].sum(), 1))
                    ax.scatter(np.full(len(g), i + 0.36), g, s=6, color="0.55", zorder=2, lw=0)
                    ax.errorbar(i + 0.36, g.mean(), yerr=g.std(ddof=0), fmt="s", color="0.3", ms=3, capsize=2)
                    p = o["p_gain"].iloc[0]
                    if np.isfinite(p):
                        ax.annotate(f"p={p:.2f}\nn={len(g)}", (i, 0.97), xycoords=("data", "axes fraction"),
                                    ha="center", va="top", fontsize=6.5,
                                    color="C3" if p <= 0.05 else "0.3")
            ax.axhline(0, color="k", lw=0.8)
            lo, hi = np.nanpercentile(obs.loc[(obs["backend"] == b) & (obs["variant"] == cpl), "d_per_step"], [3, 97]) \
                if len(obs[(obs["backend"] == b) & (obs["variant"] == cpl)]) else (-0.01, 0.01)
            pad = 0.2 * max(hi - lo, 1e-3)
            ax.set_ylim(min(lo, 0) - pad, max(hi, 0) + 2 * pad)
            ax.set_title(f"{b} (K={K}, {cpl})", fontsize=9)
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
        axes[r, 0].set_ylabel("held-out dLL / step\n(coupled - indep.)", fontsize=8)
    fig.text(0.01, 0.003, "bars: pooled; black dots: held-out animals (3-97% range shown); grey: time-shift null "
             "replicates, mean +- sd; p: p_gain (merged runs)", fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def plot_coupling(cv, K, couplings, path):
    d = cv[(cv["K"] == K) & (cv["variant"].isin(couplings))]
    if d.empty:
        return False
    params = [p for p in ("alpha", "beta") if p in d and d[p].abs().sum() > 0]
    if not params:
        return False
    rows = [c for c in couplings if c in set(d["variant"])]
    ds = d.sort_values(["backend", "step", "scale_variant"])
    keys = list(dict.fromkeys(zip(ds["backend"], ds["scale_variant"])))
    fig, axes = plt.subplots(len(rows), len(params), figsize=(0.7 * len(keys) * len(params) + 3, 3.0 * len(rows) + 0.5),
                             squeeze=False)
    for r, cpl in enumerate(rows):
        for ax, p in zip(axes[r], params):
            for i, (b, n) in enumerate(keys):
                s_ = d[(d["backend"] == b) & (d["scale_variant"] == n) & (d["variant"] == cpl)]
                if s_.empty:
                    continue
                ob = s_[s_["null_id"] < 0][p].median()
                nu = s_[s_["null_id"] >= 0].groupby("null_id")[p].median()
                if len(nu):
                    ax.boxplot(nu.to_numpy(), positions=[i], widths=0.5, showfliers=False)
                ax.scatter([i], [ob], color="C3", zorder=3, s=26)
            ax.set_xticks(range(len(keys)))
            ax.set_xticklabels([f"{b.split('_')[0]}:{n}" for b, n in keys], rotation=45, ha="right", fontsize=7)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_title(f"{p} ({cpl})", fontsize=9)
    fig.suptitle("fold medians: red = observed calendar, boxes = time-shift null", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def plot_hazard(runs, K, coupling, path):
    panels = []
    for out_dir, b, (name, step, vc) in runs:
        f = os.path.join(_pair_dir(out_dir, b, name), f"ma_final_K{K}.npz")
        if not vc.get("durations") or not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        if f"hazard_{coupling}" in z.files:
            panels.append((b, name, z[f"hazard_{coupling}"], z[f"hazard_partner_{coupling}"]
                           if f"hazard_partner_{coupling}" in z.files else None,
                           float(z[f"beta_{coupling}"]) if f"beta_{coupling}" in z.files else 0.0))
    if not panels:
        return False
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.2), squeeze=False)
    for ax, (b, name, h, hp, beta) in zip(axes[0], panels):
        tau = np.arange(1, h.shape[-1] + 1)
        for k in range(h.shape[1]):
            ax.plot(tau, h[0, k], color=f"C{k}", label=f"z={k}, w(1-c)=0")
            if hp is not None:
                ax.plot(tau, hp[0, k], color=f"C{k}", ls="--", label=f"z={k}, w(1-c)=1")
        ax.set_title(f"{b.split('_')[0]}:{name}  beta={beta:+.2f}", fontsize=8)
        ax.set_xlabel("dwell tau (steps)")
        ax.set_ylim(0, 1)
    axes[0, 0].set_ylabel(f"switch hazard (regime 0, {coupling})")
    axes[0, 0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def plot_regimes(out_dir, backend, name, K, coupling, path, max_animals=4):
    f = os.path.join(_pair_dir(out_dir, backend, name), f"ma_final_K{K}.npz")
    if not os.path.exists(f):
        return False
    z = np.load(f, allow_pickle=True)
    if f"gamma_r_{coupling}" not in z.files:
        return False
    gr, g, w = z[f"gamma_r_{coupling}"], z[f"gamma_{coupling}"], z[f"w_{coupling}"]
    times, animal, orig = z["times"], z["animal"].astype(str), z["original"]
    ans = sorted(np.unique(animal[orig]))[:max_animals]
    fig, axes = plt.subplots(len(ans), 1, figsize=(10, 1.7 * len(ans)), squeeze=False, sharex=True)
    cmap = plt.get_cmap("tab10")
    for ax, an in zip(axes[:, 0], ans):
        for n in np.flatnonzero((animal == an) & orig):              # one segment per sequence (no joins)
            t = times[n]
            ax.fill_between(t, 0, w[n], color="0.88", step="mid", lw=0)
            if gr.shape[-1] > 1:
                ax.plot(t, gr[n, :, -1], color="k", lw=1)
            ax.scatter(t, np.full(len(t), -0.08), c=[cmap(k) for k in g[n].argmax(-1)], s=4, marker="s", lw=0)
        ax.set_ylim(-0.15, 1)
        ax.set_ylabel(an[-10:], fontsize=8)
    handles = [plt.Line2D([], [], color="k", label=f"P(regime {gr.shape[-1] - 1})"),
               plt.Rectangle((0, 0), 1, 1, color="0.88", label="partner weight w")] + \
              [plt.Line2D([], [], color=cmap(k), marker="s", ls="", label=f"MAP z={k}") for k in range(g.shape[-1])]
    axes[0, 0].legend(handles=handles, fontsize=6, ncol=len(handles), loc="upper right")
    axes[-1, 0].set_xlabel("time (days since 1970)")
    fig.suptitle(f"{backend}:{name} ({coupling}, K={K}) full-data coupled fit", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-y", "--yaml", nargs="+", required=True, help="one or more scales multi-agent configs")
    ap.add_argument("--K", type=int, default=None)
    ap.add_argument("--coupling", nargs="+", default=["all"], help="kernels of the gain / coupling figures (all)")
    ap.add_argument("--primary", default=None, help="kernel of the hazard / regime figures (proximity_wide if present)")
    ap.add_argument("--regimes", choices=["first", "all"], default="first",
                    help="regime figures: first hierarchy variant per backend, or every one with a final fit")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    runs, K, out_dir0 = [], a.K, None
    for y in a.yaml:
        conf = read_conf(y)
        m = conf.get("multiagent") or {}
        K = K or int((m.get("Ks") or [conf.get("n_hidden", 2)])[0])
        out_dir0 = out_dir0 or conf["out_dir"]
        for b in list(m.get("scales_backends") or ["hiql_scales", "swirl_scales"]):
            runs += [(conf["out_dir"], b, v) for v in scale_variants(conf)]
    runs = list({(o, b, v[0]): (o, b, v) for o, b, v in runs}.values())
    backends = list(dict.fromkeys(b for _, b, _ in runs))
    out = a.out or os.path.join(out_dir0, "ma_scales_plots")
    os.makedirs(out, exist_ok=True)
    sfx = f"_{backends[0]}" if len(backends) == 1 else ""
    cv = load_cv(runs)
    couplings = _couplings(cv, K, a.coupling) if not cv.empty else []
    primary = a.primary or ("proximity_wide" if "proximity_wide" in couplings else (couplings or ["temporal"])[0])
    done = []
    if not cv.empty and couplings:
        if plot_gain(cv, K, couplings, os.path.join(out, f"ma_scales_gain{sfx}.png")):
            done.append(f"ma_scales_gain{sfx}.png")
        if plot_coupling(cv, K, couplings, os.path.join(out, f"ma_scales_coupling{sfx}.png")):
            done.append(f"ma_scales_coupling{sfx}.png")
    if plot_hazard(runs, K, primary, os.path.join(out, f"ma_scales_hazard{sfx}.png")):
        done.append(f"ma_scales_hazard{sfx}.png")
    for b in backends:
        for o, bb, (name, step, vc) in runs:
            if bb != b or not vc.get("hierarchy"):
                continue
            p = os.path.join(out, f"ma_scales_regimes_{b}_{name}_{primary}.png")
            if plot_regimes(o, b, name, K, primary, p):
                done.append(os.path.basename(p))
                if a.regimes == "first":
                    break
    print("wrote", out, done)


if __name__ == "__main__":
    main()
