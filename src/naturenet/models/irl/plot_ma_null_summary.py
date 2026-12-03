"""
Cross-run summary of the multi-agent time-shift null test (manuscript figure + table).

    python -m naturenet.models.irl.plot_ma_null_summary --roots <R>/multiagent <R>/multiagent_scales_kin --K 5 \
        --out <R>/multiagent/ma_null_summary [--labels multiagent_swirl_kin="SWIRL+kin" ...] [--include_untested]

Run dirs are found under --roots (any dir with ma_cv.csv, or with parts/*/cv_K<K>_obs.csv) or given with --dirs.
Rows come from the merged ma_cv.csv when it holds null replicates; otherwise from the newest parts folder
(observed + finished null replicates; marked "interim" in the figure and table).

<out>.png
  A  per (run, coupling kernel): held-out gain per step of every time-shift null replicate (grey) and the observed
     calendar (coloured diamond), with p_gain = (1 + #null >= obs) / (1 + n_null); runs sorted by best observed gain,
     the selection-aware p_gain_max (best observed kernel vs the per-replicate max over the null-tested kernels) in
     the run label
  B  per held-out animal: gain per step of the best kernel of each run (dots), with the fraction of animals improved
<out>.csv  one row per (run, kernel): gain_per_step, pooled_gain, null mean / sd / q95 (per step), p_gain,
           p_gain_max (on the best-kernel row), animals_improved, n_animals, n_null, source (merged | interim)
Gains are differences of held-out LLs within one model family, so they are comparable across families in nats per step.
Generic: works for any run_hiavi_multiagent / run_swirl_multiagent / run_scales_multiagent output.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

VCOL = {"temporal": "#1f77b4", "proximity": "#d62728", "proximity_wide": "#2ca02c"}


def default_label(name):
    """multiagent_swirl_kin -> 'SWIRL+kin'; multiagent_hiql_scales_S2_N1_R2 -> 'HIQL scales S2_N1_R2'."""
    n = name[len("multiagent_"):] if name.startswith("multiagent_") else name
    for fam, lab in (("hiql_scales_", "HIQL scales "), ("swirl_scales_", "SWIRL scales ")):
        if n.startswith(fam):
            return lab + n[len(fam):]
    parts = n.split("_")
    fam = {"kin": "HIQL", "swirl": "SWIRL", "hiavi": "HIQL"}.get(parts[0], parts[0].upper())
    rest = parts[1:] if parts[0] != "kin" else parts
    return fam + ("+" + "+".join(rest) if rest else "")


def find_runs(roots, K):
    out = []
    for r in roots:
        for d in sorted(glob.glob(os.path.join(r, "**", ""), recursive=True)):
            d = d.rstrip("/")
            if os.path.basename(d) in ("parts", "plots") or "/parts/" in d + "/":
                continue
            if os.path.exists(os.path.join(d, "ma_cv.csv")) or glob.glob(os.path.join(d, "parts", "*", f"cv_K{K}_obs.csv")):
                out.append(d)
    return list(dict.fromkeys(out))


def load_rows(d, K):
    """-> (rows with null_id; -1 = observed, source)."""
    f = os.path.join(d, "ma_cv.csv")
    if os.path.exists(f):
        cv = pd.read_csv(f)
        cv = cv[cv["K"] == K] if "K" in cv else cv
        if (cv["null_id"] >= 0).any():
            return cv, "merged"
        merged = cv
    else:
        merged = None
    obs = sorted(glob.glob(os.path.join(d, "parts", "*", f"cv_K{K}_obs.csv")), key=os.path.getmtime)
    if obs:
        folder = os.path.dirname(obs[-1])
        frames = []
        for p in [obs[-1]] + sorted(glob.glob(os.path.join(folder, f"cv_K{K}_null[0-9]*.csv"))):
            try:
                x = pd.read_csv(p)
            except Exception:
                continue
            if p != obs[-1]:
                x = x.assign(null_id=int(os.path.basename(p)[len(f"cv_K{K}_null"):-4]))
            else:
                x = x.assign(null_id=-1)
            frames.append(x)
        rows = pd.concat(frames, ignore_index=True)
        if (rows["null_id"] >= 0).any() or merged is None:
            return rows, "interim"
    return merged, "merged"


def summarize(label, rows, source):
    obs, nul = rows[rows["null_id"] < 0], rows[rows["null_id"] >= 0]
    out, reps = [], {}
    for v, o in obs.groupby("variant", sort=False):
        steps = max(o["n_test_steps"].sum(), 1)
        ent = dict(run=label, variant=v, source=source, pooled_gain=o["d_total"].sum(),
                   gain_per_step=o["d_total"].sum() / steps, animals_improved=int((o["d_total"] > 0).sum()),
                   n_animals=int(len(o)), n_null=0)
        nv = nul[nul["variant"] == v]
        if len(nv):
            g = nv.groupby("null_id").apply(lambda x: x["d_total"].sum() / max(x["n_test_steps"].sum(), 1))
            gp = nv.groupby("null_id")["d_total"].sum()
            reps[v] = (g, gp)
            ent.update(n_null=int(len(g)), null_mean=g.mean(), null_sd=g.std(ddof=0), null_q95=g.quantile(0.95),
                       p_gain=(1 + (gp >= ent["pooled_gain"]).sum()) / (1 + len(gp)))
        out.append(ent)
    df = pd.DataFrame(out)
    tested = [v for v in reps]
    if len(tested) >= 2:            # selection over the kernels null-tested in every replicate
        ids = set.intersection(*[set(reps[v][1].index) for v in tested])
        mx = pd.concat([reps[v][1].loc[sorted(ids)] for v in tested], axis=1).max(axis=1)
        best = df[df["variant"].isin(tested)].sort_values("pooled_gain").iloc[-1]
        df.loc[df["variant"] == best["variant"], "p_gain_max"] = (1 + (mx >= best["pooled_gain"]).sum()) / (1 + len(mx))
    df["best"] = df["pooled_gain"] == df["pooled_gain"].max()
    return df, reps


def plot(tab, reps, per_animal, path, title):
    runs = list(dict.fromkeys(tab.sort_values("gain_per_step", ascending=False)
                              .drop_duplicates("run")["run"]))
    variants = list(dict.fromkeys(tab["variant"]))
    nv = len(variants)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 0.62 * len(runs) * max(1, nv / 2.2) + 1.8),
                                   gridspec_kw=dict(width_ratios=[1.5, 1]), sharey=True)
    y0 = {r: i for i, r in enumerate(runs)}
    off = {v: (j - (nv - 1) / 2) * 0.24 for j, v in enumerate(variants)}
    for _, t in tab.iterrows():
        y = y0[t["run"]] + off[t["variant"]]
        col = VCOL.get(t["variant"], f"C{variants.index(t['variant']) + 3}")
        key = (t["run"], t["variant"])
        if key in reps:
            g = reps[key][0].to_numpy()
            axA.scatter(g, np.full(len(g), y), s=9, color="0.55", alpha=0.6, lw=0, zorder=2)
        axA.scatter([t["gain_per_step"]], [y], marker="D", s=46, color=col, edgecolor="k", lw=0.6, zorder=3)
        if t.get("n_null", 0):
            axA.annotate(f"p={t['p_gain']:.3f}" + (" (interim)" if t["source"] == "interim" else ""),
                         (t["gain_per_step"], y), xytext=(6, -3), textcoords="offset points", fontsize=6.5)
    axA.axvline(0, color="k", lw=0.8)
    labels = []
    for r in runs:
        s = tab[tab["run"] == r]
        pm = s["p_gain_max"].dropna() if "p_gain_max" in s else pd.Series(dtype=float)
        nn = int(s["n_null"].max())
        labels.append(r + (f"\nn_null={nn}" if nn else "\nno null yet") + (f", p_max={pm.iloc[0]:.3f}" if len(pm) else ""))
    axA.set_yticks(range(len(runs)))
    axA.set_yticklabels(labels, fontsize=7.5)
    axA.invert_yaxis()
    axA.set_xlabel("held-out LL gain per step, coupled - independent (nats)")
    axA.set_title("A  observed calendar (diamonds) vs time-shift null replicates (grey)", fontsize=9, loc="left")
    handles = [plt.Line2D([], [], marker="D", ls="", color=VCOL.get(v, f"C{j + 3}"), mec="k", label=v)
               for j, v in enumerate(variants)] + \
              [plt.Line2D([], [], marker="o", ls="", color="0.55", ms=4, label="null replicate")]
    axA.legend(handles=handles, fontsize=7, frameon=False, loc="lower right")
    for r in runs:
        d = per_animal.get(r)
        if d is None or d.empty:
            continue
        y = y0[r] + np.random.default_rng(0).uniform(-0.15, 0.2, len(d))
        v = d["variant"].iloc[0]
        axB.scatter(d["d_per_step"], y, s=12, color=VCOL.get(v, "C3"), alpha=0.8, lw=0)
        axB.annotate(f"{v}: {(d['d_total'] > 0).sum()}/{len(d)} improved", (1.0, y0[r] - 0.3),
                     xycoords=("axes fraction", "data"), xytext=(-4, 0), textcoords="offset points",
                     ha="right", va="center", fontsize=6.5, color="0.25")
    axB.axvline(0, color="k", lw=0.8)
    lo, hi = np.nanpercentile(np.concatenate([d["d_per_step"].to_numpy() for d in per_animal.values()
                                              if d is not None and len(d)] or [np.zeros(1)]), [2, 98])
    pad = 0.15 * max(hi - lo, 1e-3)
    axB.set_xlim(lo - pad, hi + pad * 4)
    axB.set_xlabel("per held-out animal, best kernel (nats / step; 2-98% range shown)")
    axB.set_title("B  held-out animals", fontsize=9, loc="left")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="*", default=[])
    ap.add_argument("--dirs", nargs="*", default=[])
    ap.add_argument("--K", type=int, default=5)
    ap.add_argument("--labels", nargs="*", default=[], help="dirname=label overrides")
    ap.add_argument("--exclude", nargs="*", default=[], help="glob patterns on run dir names to leave out")
    ap.add_argument("--include_untested", action="store_true", help="also show runs without null replicates")
    ap.add_argument("--title", default="Multi-agent coupling: held-out gain vs time-shift null")
    ap.add_argument("--out", required=True, help="output prefix (<out>.png, <out>.csv)")
    a = ap.parse_args(argv)
    lab = dict(x.split("=", 1) for x in a.labels)
    dirs = list(dict.fromkeys(a.dirs + find_runs([r for r in a.roots if os.path.isdir(r)], a.K)))
    import fnmatch
    dirs = [d for d in dirs if not any(fnmatch.fnmatch(os.path.basename(d), p) for p in a.exclude)]
    tabs, reps, per_animal = [], {}, {}
    for d in dirs:
        try:
            rows, src = load_rows(d, a.K)
        except Exception as e:
            print(f"skip {d}: {e}")
            continue
        if rows is None or rows.empty:
            continue
        name = os.path.basename(d)
        label = lab.get(name, default_label(name))
        t, r = summarize(label, rows, src)
        if not a.include_untested and not t["n_null"].any():
            continue
        tabs.append(t)
        reps.update({(label, v): x for v, x in r.items()})
        bv = t.sort_values("pooled_gain").iloc[-1]["variant"]
        per_animal[label] = rows[(rows["null_id"] < 0) & (rows["variant"] == bv)]
    if not tabs:
        print("no runs with null replicates (use --include_untested to plot observed gains only)")
        return
    tab = pd.concat(tabs, ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    tab.to_csv(a.out + ".csv", index=False)
    plot(tab, reps, per_animal, a.out + ".png", a.title)
    print(f"wrote {a.out}.png / .csv ({tab['run'].nunique()} runs, {len(tab)} rows)")


if __name__ == "__main__":
    main()
