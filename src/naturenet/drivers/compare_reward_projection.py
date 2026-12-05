"""
Compare a reference and a sensitivity run of naturenet.models.irl.reward_env_projection (any use case).

    python -m naturenet.drivers.compare_reward_projection --ref <dir> --alt <dir> -o <out_dir> --label union_refit \
        [--ref_series <series dir> --alt_series <series dir>] [--match identity|steps|coef] \
        [--key_vars dist_200m_isobath_km depth_m strat_0_100m] [--min_rho 0.7] [--min_modes 3]

<dir> holds reward_projection_coefficients.csv (and optionally use_availability.csv).
Mode matching (sensitivity refits relabel modes):
  identity  same mode ids (default when no series are given and --match is not set; same rewards, filtered steps)
  steps     Hungarian matching on the decoded-mode contingency table of fixes shared by both series
            (uid, segment, seg_pos; *_time_series_pd.csv from plot_hiavi / plot_swirl_new); also reports AMI
  coef      Hungarian matching on the correlation of the coefficient vectors (fallback; circular for rho)
Outputs in out_dir (file names carry --label):
  mode_match_<label>.csv               ref mode -> alt mode, matched share of fixes / coefficient r
  sensitivity_coefficients_<label>.csv per matched mode x variable: ref / alt coef and CI, sign agreement,
                                       both CIs excluding 0 with the same sign
  sensitivity_summary_<label>.csv      per matched mode: Spearman rho of the coefficients, cv_r2 ref / alt,
                                       n_states, predictable (ref cv_r2 > 0), key-variable agreement; plus an
                                       ALL row with the overall verdict
  sensitivity_use_availability_<label>.csv  per matched mode x variable: ref / alt diff_sd_units and CI agreement
  sensitivity_coefficients_<label>.png side-by-side coefficients (ref vs alt) per matched mode
Verdict (printed and in the ALL row): robust when, for every key variable, the sign is the same and both CIs
exclude 0 in >= min_modes predictable modes where the reference CI excludes 0 (or in all of them if fewer), and
the median rho over predictable modes is >= min_rho.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr


def read_dir(d):
    c = pd.read_csv(os.path.join(d, "reward_projection_coefficients.csv"))
    ua = os.path.join(d, "use_availability.csv")
    return c, (pd.read_csv(ua) if os.path.exists(ua) else None)


def read_series(d):
    files = sorted(glob.glob(os.path.join(d, "*_time_series_pd.csv")))
    if not files:
        raise FileNotFoundError(f"no *_time_series_pd.csv in {d}")
    s = pd.concat([pd.read_csv(f, dtype={"uid": str}, usecols=["uid", "segment", "seg_pos", "latent"])
                   for f in files], ignore_index=True)
    s = s[np.isfinite(s["latent"])]
    s["latent"] = s["latent"].astype(int)
    return s.drop_duplicates(["uid", "segment", "seg_pos"])


def _hungarian(score, ref_modes, alt_modes):
    r, c = linear_sum_assignment(-score)
    return {int(ref_modes[i]): int(alt_modes[j]) for i, j in zip(r, c)}, {int(ref_modes[i]): float(score[i, j])
                                                                         for i, j in zip(r, c)}


def match_steps(ref_series, alt_series):
    from sklearn.metrics import adjusted_mutual_info_score
    m = ref_series.merge(alt_series, on=["uid", "segment", "seg_pos"], suffixes=("_ref", "_alt"))
    if m.empty:
        raise ValueError("no fixes shared by the two series")
    tab = pd.crosstab(m["latent_ref"], m["latent_alt"])
    mapping, score = _hungarian(tab.to_numpy(float), tab.index.to_numpy(), tab.columns.to_numpy())
    share = {k: v / tab.loc[k].sum() for k, v in score.items()}
    ami = adjusted_mutual_info_score(m["latent_ref"], m["latent_alt"])
    return mapping, share, dict(shared_fixes=len(m), ami=ami,
                                agreement=sum(score.values()) / len(m))


def match_coef(ref, alt):
    pr = ref.pivot(index="variable", columns="mode", values="coef")
    pa = alt.pivot(index="variable", columns="mode", values="coef").reindex(pr.index)
    r = np.array([[np.corrcoef(pr[i].fillna(0), pa[j].fillna(0))[0, 1] for j in pa.columns] for i in pr.columns])
    mapping, score = _hungarian(np.nan_to_num(r), pr.columns.to_numpy(), pa.columns.to_numpy())
    return mapping, score, {}


def compare(ref_dir, alt_dir, out_dir, label, match=None, ref_series=None, alt_series=None,
            key_vars=("dist_200m_isobath_km", "depth_m", "strat_0_100m"), min_rho=0.7, min_modes=3):
    os.makedirs(out_dir, exist_ok=True)
    ref, ref_ua = read_dir(ref_dir)
    alt, alt_ua = read_dir(alt_dir)
    match = match or ("steps" if ref_series and alt_series else "identity")
    info = {}
    if match == "steps":
        mapping, score, info = match_steps(read_series(ref_series), read_series(alt_series))
    elif match == "coef":
        mapping, score, info = match_coef(ref, alt)
    else:
        common = sorted(set(ref["mode"]) & set(alt["mode"]))
        mapping, score = {int(k): int(k) for k in common}, {int(k): np.nan for k in common}
    mm = pd.DataFrame([dict(ref_mode=k, alt_mode=v, score=score[k], match=match, **info) for k, v in mapping.items()])
    mm.to_csv(os.path.join(out_dir, f"mode_match_{label}.csv"), index=False)

    cols = ["mode", "variable", "coef", "ci_low", "ci_high", "ci_excludes_0", "cv_r2", "n_states"]
    rows, summ = [], []
    for k, v in sorted(mapping.items()):
        a = ref[ref["mode"] == k][cols].set_index("variable")
        b = alt[alt["mode"] == v][cols].set_index("variable")
        j = a.merge(b, left_index=True, right_index=True, suffixes=("_ref", "_alt"))
        if j.empty:
            continue
        j["same_sign"] = np.sign(j["coef_ref"]) == np.sign(j["coef_alt"])
        j["both_ci_excl0_same_sign"] = j["ci_excludes_0_ref"].astype(bool) & j["ci_excludes_0_alt"].astype(bool) \
            & j["same_sign"]
        j = j.reset_index()
        rows.append(j)
        rho = spearmanr(j["coef_ref"], j["coef_alt"]).correlation if len(j) > 2 else np.nan
        cv_ref, cv_alt = float(j["cv_r2_ref"].iloc[0]), float(j["cv_r2_alt"].iloc[0])
        row = dict(ref_mode=k, alt_mode=v, spearman_rho=rho, cv_r2_ref=cv_ref, cv_r2_alt=cv_alt,
                   n_states_ref=int(j["n_states_ref"].iloc[0]), n_states_alt=int(j["n_states_alt"].iloc[0]),
                   predictable=cv_ref > 0)
        for kv in key_vars:
            r = j[j["variable"] == kv]
            row[f"{kv}_ref_sig"] = bool(r["ci_excludes_0_ref"].iloc[0]) if len(r) else np.nan
            row[f"{kv}_agree"] = bool(r["both_ci_excl0_same_sign"].iloc[0]) if len(r) else np.nan
        summ.append(row)
    if not rows:
        raise ValueError("no matched modes with shared variables")
    coefs = pd.concat(rows, ignore_index=True)
    coefs.to_csv(os.path.join(out_dir, f"sensitivity_coefficients_{label}.csv"), index=False)
    summ = pd.DataFrame(summ)

    pred = summ[summ["predictable"]]
    verdict, notes = True, []
    for kv in key_vars:
        if f"{kv}_agree" not in summ or pred[f"{kv}_ref_sig"].isna().all():
            notes.append(f"{kv}: not in both runs")
            continue
        sig = pred[pred[f"{kv}_ref_sig"] == True]  # noqa: E712
        need = min(min_modes, len(sig))
        n_ok = int((sig[f"{kv}_agree"] == True).sum())  # noqa: E712
        ok = n_ok >= need and need > 0
        verdict &= ok
        notes.append(f"{kv}: {n_ok}/{len(sig)} modes agree (need {need})")
    med_rho = float(pred["spearman_rho"].median()) if len(pred) else np.nan
    verdict &= bool(np.isfinite(med_rho) and med_rho >= min_rho)
    notes.append(f"median rho {med_rho:.2f} over {len(pred)} predictable modes (need {min_rho})")
    allrow = dict(ref_mode="ALL", alt_mode="", spearman_rho=med_rho, predictable=len(pred),
                  verdict="robust" if verdict else "not robust", notes="; ".join(notes), **info)
    summ = pd.concat([summ, pd.DataFrame([allrow])], ignore_index=True)
    summ.to_csv(os.path.join(out_dir, f"sensitivity_summary_{label}.csv"), index=False)
    print(f"compare {label} ({match}): {allrow['verdict']} - {allrow['notes']}")

    if ref_ua is not None and alt_ua is not None:
        u = []
        for k, v in sorted(mapping.items()):
            a = ref_ua[ref_ua["mode"] == k].set_index("variable")[["diff_sd_units", "ci_excludes_0", "n_steps"]]
            b = alt_ua[alt_ua["mode"] == v].set_index("variable")[["diff_sd_units", "ci_excludes_0", "n_steps"]]
            j = a.merge(b, left_index=True, right_index=True, suffixes=("_ref", "_alt")).reset_index()
            j.insert(0, "alt_mode", v)
            j.insert(0, "ref_mode", k)
            j["same_sign"] = np.sign(j["diff_sd_units_ref"]) == np.sign(j["diff_sd_units_alt"])
            j["both_ci_excl0_same_sign"] = j["ci_excludes_0_ref"].astype(bool) & j["ci_excludes_0_alt"].astype(bool) \
                & j["same_sign"]
            u.append(j)
        if u:
            pd.concat(u, ignore_index=True).to_csv(
                os.path.join(out_dir, f"sensitivity_use_availability_{label}.csv"), index=False)
    plot(coefs, mapping, os.path.join(out_dir, f"sensitivity_coefficients_{label}.png"), label)
    return summ


def plot(coefs, mapping, out_png, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = sorted(mapping)
    nv = coefs["variable"].nunique()
    fig, axes = plt.subplots(1, len(ks), figsize=(3.2 * len(ks), 0.28 * nv + 1.5), sharey=True, squeeze=False)
    order = sorted(coefs["variable"].unique())
    for ax, k in zip(axes[0], ks):
        c = coefs[coefs["mode_ref"] == k].set_index("variable").reindex(order)
        y = np.arange(len(order))
        for off, sfx, col in ((-0.18, "ref", "0.3"), (0.18, "alt", "tab:red")):
            ax.errorbar(c[f"coef_{sfx}"], y + off, xerr=[c[f"coef_{sfx}"] - c[f"ci_low_{sfx}"],
                                                       c[f"ci_high_{sfx}"] - c[f"coef_{sfx}"]],
                        fmt="o", ms=3, color=col, label=sfx)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_title(f"mode {k} -> {mapping[k]}", fontsize=9)
        ax.set_yticks(y)
        ax.set_yticklabels(order, fontsize=7)
    axes[0][0].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"reward projection: reference vs {label}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--alt", required=True)
    ap.add_argument("-o", "--out_dir", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--match", choices=["identity", "steps", "coef"])
    ap.add_argument("--ref_series")
    ap.add_argument("--alt_series")
    ap.add_argument("--key_vars", nargs="+", default=["dist_200m_isobath_km", "depth_m", "strat_0_100m"])
    ap.add_argument("--min_rho", type=float, default=0.7)
    ap.add_argument("--min_modes", type=int, default=3)
    a = ap.parse_args()
    for d in (a.ref, a.alt):
        if not os.path.exists(os.path.join(d, "reward_projection_coefficients.csv")):
            print(f"WARNING: no reward_projection_coefficients.csv in {d} - nothing to compare")
            return
    compare(a.ref, a.alt, a.out_dir, a.label, a.match, a.ref_series, a.alt_series, a.key_vars, a.min_rho,
            a.min_modes)


if __name__ == "__main__":
    main()
