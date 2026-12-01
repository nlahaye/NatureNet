"""
Minimum-viable multi-agent IRL test: do concurrently tracked animals share intention dynamics?

    python -m naturenet.models.irl.run_hiavi_multiagent -y config/swirl/hiavi_multiagent.yaml [--K 2] [--skip_null]
    python -m naturenet.models.irl.run_swirl_multiagent -y config/swirl/swirl_multiagent.yaml   # SWIRL backend
    python -m naturenet.models.irl.run_hiavi_multiagent -y <yaml> --concurrency_only            # data check only
    python -m naturenet.models.irl.plot_hiavi_multiagent -y <yaml> [--subdir multiagent_swirl]

The CV / null / synchrony logic is model-agnostic: a backend (HiaviBackend here, swirl_multiagent.SwirlBackend,
scales_multiagent.ScalesSwirlBackend / ScalesHiqlBackend for the decision-scale toggles) fits the independent
and the partner-coupled model and scores them (multiagent.backend: hiavi | swirl | swirl_scales | hiql_scales;
run_scales_multiagent loops the scale variants).
With a `kinematics` block both models also emit per-intention step / turn densities (kinematics.py); the
coupled-vs-independent comparison then isolates the coupling with kinematics held in both models, and
ma_final_K<K>.npz / ma_kinematics.csv carry the kinematic parameters, exploit / explore labels and P(exploit).

Uses the HIAVI data pipeline (same YAML keys as hiavi_kfold.yaml: actions / positions / n_states / seq_len /
segment_policy / hiavi_*), plus a `multiagent` block (see the YAML). Steps:

1. Step metadata: every aligned HIAVI step is mapped to its fix (timestamp, lat, lon) through the sequence
   ids (key, segment, start) and <df_dir>/<df_run_uid>_dfs.pkl (step t <-> fix start + seq_offset + t).
2. Concurrency report (ma_concurrency.csv): per animal, original-track steps with another animal tracked
   within the kernel window, and within the proximity cut.
3. Leave-one-animal-out CV for each K and coupling variant (default: temporal; proximity-weighted):
     independent HIAVI (restarts, best train LL)  vs  coupled HIAVI (warm start, mean-field coupling).
   The held-out animal's context comes from the TRAINING animals' posteriors at the same calendar time;
   the per-fold transition model uses the training animals only.
   Metric: held-out one-step predictive LL difference (coupled - independent), summed / per step over the
   held-out animal's original-track steps (augmented copies excluded unless eval_include_aug), overall and
   on the steps that have partner context (w > 0).
4. Time-shift null: each animal's calendar is circularly shifted by an independent random offset
   (>= null_min_shift_days) inside the window, which keeps every track and its autocorrelation but breaks
   co-timing. The whole CV is re-run per replicate; p = (1 + #{null >= observed}) / (1 + n_null) on the
   pooled held-out gain.
5. Synchrony index on a full-data independent HIAVI fit (no coupling in the model): mean expected
   intention agreement sum_k gamma_i(k) c_i(k) over steps with partner context, vs the time-shift null and
   vs chance sum_k pbar_k^2.
6. Final full-data fits (independent and every coupled variant) with posteriors / times for plotting.

Outputs in <out_dir>/<ma_subdir>/: ma_concurrency.csv, ma_pairs.npz, ma_cv.csv, ma_sync.csv, ma_summary.json,
ma_final_K<K>.npz (+ ma_kinematics.csv with kinematics).

Null kinds (multiagent.null_kind):
  time_shift    (default) each animal's calendar is circularly shifted (no concurrency left)
  env_matched   environment-matched social null: every partner step in the kernel is replaced by a random step
                of another animal in the SAME environment state that is not concurrent with the target step
                (|dt| >= env_null.min_dt_days, default null_min_shift_days; optional env_null.doy_window_days keeps
                the season). Kernel weights w and the partners' environment composition are preserved, so a gain
                that survives this null is not explained by animals sharing the same habitat.
  The env_matched replicates reuse the observed CV parts and the independent fits (same parts folder) and write
  cv_K<K>_envnull####.csv parts plus ma_cv_env_matched.csv / ma_summary_env_matched.json /
  ma_final_K<K>_env_matched.npz, so both nulls can be run side by side.
Coupling forms and kernel options (per variant; multiagent.variants.<name>):
  h_days, max_dt_days, lambda_km, max_km   partner kernel (as before)
  lag_days                                 context from the partners' intentions lag_days earlier (lead / follow)
  coupling: mixture | align | matrix       mixture = alpha (default, as before); align = one signed alignment
                                           weight beta; matrix = K x K log-linear weights B (hiavi_multiagent)
  coupling_l2                              ridge on beta / B (default 1.0)
multiagent.variant_grid expands a base variant over value lists, e.g.
  variant_grid:
    - {base: temporal, coupling: [mixture, align, matrix], h_days: [0.5, 1, 2], lag_days: [0, 1]}
-> variants temporal__coupling-align__h_days-0.5__lag_days-1, ... (one value list per key; product of the lists).
null_variants: all runs the null on every variant. With >= 2 null variants the summary adds, per K, the
selection-aware test p_gain_max: the best observed pooled gain over the null variants against the per-replicate
maximum over the same variants (choosing the best kernel / form is then part of the null).
ma_cv.csv carries coupling, align (beta or mean centred diag of B) and B_fro per row; ma_final_K<K>.npz B_<variant>.

Every held-out row also carries d_by_state (JSON {state: [sum d, n]} over steps with partner context), for the
per-environment-state coupling summary (naturenet.drivers.coupling_env).
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
import yaml

from naturenet.models.irl.hiavi_model import HIAVI
from naturenet.models.irl.hiavi_multiagent import (
    CoupledHIAVI,
    PartnerContext,
    fit_coupled,
    hiavi_step_loglik,
)
from naturenet.models.irl.kinematics import kin_conf, labels_from_conf, p_exploit
from naturenet.models.irl.parallel import atomic_to_csv, cpu_map, jobs_from
from naturenet.models.irl.run_hiavi_kfold import (
    _fit_restart,
    _seed,
    fold_trans_prob,
    hiavi_kinematics,
    hiavi_settings,
    prepare_hiavi_data,
)
from naturenet.models.irl.swirl_track_series import _df_key

DEFAULT_VARIANTS = {"temporal": {"h_days": 1.0, "max_dt_days": 3.0},
                    "proximity": {"h_days": 1.0, "max_dt_days": 3.0, "lambda_km": 50.0, "max_km": 150.0}}
KERNEL_KEYS = ("h_days", "max_dt_days", "lambda_km", "max_km", "lag_days")
MODEL_KEYS = ("coupling", "coupling_l2")


def split_variant(v):
    """variant dict -> (PartnerContext.build kwargs, coupling kwargs). Unknown keys are an error."""
    v = dict(v or {})
    bad = [k for k in v if k not in KERNEL_KEYS + MODEL_KEYS]
    if bad:
        raise ValueError(f"unknown variant keys {bad} (kernel: {KERNEL_KEYS}; model: {MODEL_KEYS})")
    kv = {k: v[k] for k in KERNEL_KEYS if k in v}
    if "max_dt_days" not in kv and "h_days" in kv:
        kv["max_dt_days"] = 3.0 * float(kv["h_days"])
    return kv, {k: v[k] for k in MODEL_KEYS if k in v}


def build_kernel(pc, tgt, src, v, times=None):
    """pc.build for one variant; the coupling settings ride along in kern['coupling'] for the backend."""
    kv, mv = split_variant(v)
    kern = pc.build(tgt, src, times=times, **kv)
    kern["coupling"] = mv
    return kern


def expand_variant_grid(variants, grid):
    """multiagent.variant_grid entries {base: <variant>, key: [values], ...} -> extra variants (product)."""
    import itertools
    out = dict(variants)
    for g in grid or []:
        g = dict(g)
        base = g.pop("base")
        if base not in variants:
            raise ValueError(f"variant_grid base {base!r} is not in multiagent.variants ({sorted(variants)})")
        keys = list(g)
        for vals in itertools.product(*[g[k] if isinstance(g[k], (list, tuple)) else [g[k]] for k in keys]):
            v = dict(variants[base], **dict(zip(keys, vals)))
            if "h_days" in keys and "max_dt_days" not in keys:
                v["max_dt_days"] = 3.0 * float(v["h_days"])
            split_variant(v)
            name = base + "".join(f"__{k}-{x}" for k, x in zip(keys, vals))
            out[name] = v
    return out


# ---------------------------------------------------------------------------
# Config / data
# ---------------------------------------------------------------------------

def read_conf(path):
    with open(path) as f:
        return expand_inputs(yaml.safe_load(f))


def expand_inputs(yml_conf):
    """
    actions may be a glob ("<df_dir>/hammerhead_v1_*_actions.pkl"); positions "auto" pairs each actions file
    with its <...>_states_abstract_env.pkl. Optional multiagent.animals keeps only those base ids;
    multiagent.max_aug keeps only augmented copies __aug1..__aug<max_aug> (0 = original tracks only; null = all).
    """
    acts = yml_conf["actions"]
    if isinstance(acts, str) and any(ch in acts for ch in "*?["):
        acts = sorted(glob.glob(acts))
        if not acts:
            raise FileNotFoundError(f"no files match {yml_conf['actions']}")
    acts = [acts] if isinstance(acts, str) else list(acts)
    keep = (yml_conf.get("multiagent") or {}).get("animals")
    if keep:
        keep = {str(k) for k in keep}
        def _animal(f):
            k = re.sub(r"__aug\d+$", "", os.path.basename(f)[:-len("_actions.pkl")])
            return k.split(yml_conf["df_run_uid"] + "_", 1)[-1]
        acts = [f for f in acts if any(_animal(f) == k or _animal(f).startswith(k + "_") for k in keep)]
        if not acts:
            raise ValueError(f"multiagent.animals {sorted(keep)} matched no actions files")
    max_aug = (yml_conf.get("multiagent") or {}).get("max_aug")
    if max_aug is not None:
        def _aug(f):
            m = re.search(r"__aug(\d+)_actions\.pkl$", os.path.basename(f))
            return int(m.group(1)) if m else 0
        acts = [f for f in acts if _aug(f) <= int(max_aug)]
    pos = yml_conf.get("positions", "auto")
    if pos == "auto" or pos is None:
        pos = [f.replace("_actions.pkl", "_states_abstract_env.pkl") for f in acts]
    yml_conf = dict(yml_conf, actions=acts, positions=pos)
    return yml_conf


def ma_conf(yml_conf):
    m = dict(yml_conf.get("multiagent") or {})
    m.setdefault("Ks", [int(yml_conf.get("n_hidden", 2))])
    m.setdefault("variants", DEFAULT_VARIANTS)
    m.setdefault("n_outer", 5)
    m.setdefault("alpha0", 0.1)
    m.setdefault("n_null", 20)
    m.setdefault("null_variants", ["temporal"])
    m.setdefault("null_min_shift_days", 30)
    m.setdefault("n_null_sync", 200)
    m.setdefault("sync_variant", "temporal")
    m.setdefault("eval_include_aug", False)
    m.setdefault("min_context_steps", 30)
    m.setdefault("ma_subdir", "multiagent")
    m.setdefault("null_kind", "time_shift")
    if m["null_kind"] not in ("time_shift", "env_matched"):
        raise ValueError(f"multiagent.null_kind must be time_shift | env_matched, got {m['null_kind']!r}")
    m["env_null"] = dict(dict(min_dt_days=None, doy_window_days=None, max_tries=50, n_null=None),
                         **(m.get("env_null") or {}))
    m.setdefault("seed", int(yml_conf.get("seed", 0)))
    m["variants"] = expand_variant_grid(m["variants"], m.get("variant_grid"))
    for v in m["variants"].values():
        split_variant(v)
    # null_test_variants (optional) replaces null_variants for the null jobs only. It is left out of the parts
    # fingerprint, so a config that adds it (e.g. to test a kernel picked from the screen, inside the
    # selection-aware max) reuses the observed parts of the screen run.
    if m.get("null_test_variants"):
        m["null_variants"] = m["null_test_variants"]
    if m["null_variants"] in ("all", ["all"]):
        m["null_variants"] = list(m["variants"])
    bad = [v for v in m["null_variants"] if v not in m["variants"]]
    if bad:
        raise ValueError(f"multiagent.null_variants {bad} are not variants (have {sorted(m['variants'])})")
    return m


def _to_days(ts):
    ts = pd.to_datetime(pd.Series(ts), utc=True, errors="coerce", format="mixed").dt.tz_convert(None)
    return (ts - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy() / 86400.0


def step_metadata(yml_conf, data, dfs=None):
    """(N, T) times (days since 1970), lat, lon for the aligned HIAVI steps; animal (N,), key (N,)."""
    if dfs is None:
        path = yml_conf.get("multiagent", {}).get("dfs_pkl") or \
            os.path.join(yml_conf["df_dir"], yml_conf["df_run_uid"] + "_dfs.pkl")
        dfs = pd.read_pickle(path)
    s = data["hiavi_s"]
    N, T = s.shape
    off = int(data["hiavi_offset"])
    valid = np.asarray(data.get("hiavi_mask", np.ones((N, T), bool)), bool)   # padded steps: NaN metadata
    times, lat, lon = np.full((N, T), np.nan), np.full((N, T), np.nan), np.full((N, T), np.nan)
    keys = []
    for i, m in enumerate(data["meta"]):
        dkey = _df_key(m["key"], yml_conf["df_run_uid"])
        if dkey not in dfs:
            raise KeyError(f"sequence {i}: no movement DataFrame for {dkey} in dfs.pkl")
        df = dfs[dkey][m["seg"]]
        nt = int(valid[i].sum())
        assert valid[i, :nt].all(), "padding must be at the end of a sequence"
        pos = m["start"] + off + np.arange(nt)
        if pos.max() >= len(df):
            raise ValueError(f"{dkey} segment {m['seg']}: step position {pos.max()} >= {len(df)} fixes "
                             "(dfs.pkl and actions / positions out of sync?)")
        sub = df.iloc[pos]
        times[i, :nt] = _to_days(sub["timestamp"].to_numpy())
        lat[i, :nt] = sub["latitude"].to_numpy(dtype=float)
        lon[i, :nt] = sub["longitude"].to_numpy(dtype=float)
        keys.append(str(m["key"]))
    if not np.all(np.isfinite(times[valid])):
        raise ValueError(f"{int((~np.isfinite(times[valid])).sum())} steps have no valid timestamp")
    return PartnerContext(times, lat, lon, np.asarray(data["groups"]).astype(str), np.asarray(keys), valid=valid)


def original_mask(pc):
    return np.array([re.search(r"__aug\d+", k) is None for k in pc.key])


def resolve_windows(w):
    """
    multiagent.window -> list of (first_day, last_day) date strings (inclusive), or None. Accepts
      [start, end]                       one window
      [[start, end], [start, end], ...]  one window per season (time-shift null stays inside each)
      {scene_index_csv: <cmems_env index>, complete_scenes_only: True, split_gap_days: null}
          first .. last usable scene day, so the null calendar follows the environment without hardcoded
          dates; split_gap_days N splits the scene days at gaps > N days into seasons (multi-year tracks).
    """
    if not w:
        return None
    if isinstance(w, dict):
        idx = pd.read_csv(w["scene_index_csv"])
        if w.get("complete_scenes_only", True) and "complete" in idx.columns:
            idx = idx[idx["complete"].map(lambda v: v is True or str(v).strip().lower() in ("true", "1", "yes"))]
        if not len(idx):
            raise ValueError(f"no usable scenes in {w['scene_index_csv']}")
        d = pd.Series(sorted(pd.to_datetime(idx["date"]).unique()))
        gap = w.get("split_gap_days")
        if gap is None:
            return [(str(d.iloc[0].date()), str(d.iloc[-1].date()))]
        cut = np.where(d.diff().dt.days.to_numpy()[1:] > float(gap))[0] + 1
        parts = np.split(np.arange(len(d)), cut)
        return [(str(d.iloc[p[0]].date()), str(d.iloc[p[-1]].date())) for p in parts]
    if len(w) and isinstance(w[0], (list, tuple)):
        return [(str(a), str(b)) for a, b in w]
    return [(str(w[0]), str(w[1]))]


def resolve_window(w):
    """multiagent.window -> overall (first_day, last_day) date strings (inclusive), or None."""
    ws = resolve_windows(w)
    return (min(a for a, _ in ws), max(b for _, b in ws)) if ws else None


def window_days(conf, pc):
    """(t0, t1) in days for one window, or a list of (t0, t1) seasons."""
    ws = resolve_windows(conf.get("window"))
    if ws:
        out = [(float(_to_days([a])[0]), float(_to_days([b])[0]) + 1.0) for a, b in ws]
        return out[0] if len(out) == 1 else out
    return float(np.nanmin(pc.times)), float(np.nanmax(pc.times)) + 1.0


def draw_shifts(animals, rng, window, min_shift):
    """Per-animal shift U(min_shift, L - min_shift); with seasons, L = the shortest season."""
    wins = [window] if np.ndim(window[0]) == 0 else list(window)
    L = min(b - a for a, b in wins)
    if L <= 2 * min_shift:
        raise ValueError(f"window ({L:.0f} d) too short for null_min_shift_days={min_shift}")
    return {a: float(rng.uniform(min_shift, L - min_shift)) for a in animals}


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------

def concurrency_report(pc, variants, out_dir):
    allidx = np.arange(pc.N)
    orig = original_mask(pc)
    rows, pairs = [], {}
    for vname, v in variants.items():
        kern = build_kernel(pc, allidx, allidx, v)
        mass = np.asarray(kern["K"].sum(axis=1)).ravel().reshape(pc.N, pc.T)
        pairs[vname + "_dist_km"] = pc._last_pairs["dist_km"]
        pairs[vname + "_dt_days"] = pc._last_pairs["dt_days"]
        for an in np.unique(pc.animal):
            m = (pc.animal == an) & orig
            v_ = pc.valid[m]                                  # real (unpadded) steps
            mm = mass[m][v_]
            rows.append(dict(variant=vname, animal=an, seqs=int(m.sum()), steps=int(v_.sum()),
                             steps_with_context=int((mm > 0).sum()),
                             frac_with_context=float((mm > 0).mean()) if mm.size else 0.0,
                             mean_w=float((1 - np.exp(-mm)).mean()) if mm.size else 0.0))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "ma_concurrency.csv"), index=False)
    np.savez(os.path.join(out_dir, "ma_pairs.npz"), **pairs)
    print("Concurrency (original tracks):")
    print(df.to_string(index=False))
    return df


# ---------------------------------------------------------------------------
# Backends: the CV / null / synchrony logic below is model-agnostic. A backend fits the independent and the
# partner-coupled model and scores / decodes them; HIAVI here, SWIRL in swirl_multiagent.SwirlBackend.
# ---------------------------------------------------------------------------

class HiaviBackend:
    """Independent HIAVI vs CoupledHIAVI (optionally with per-intention kinematic emissions)."""
    name = "HIAVI"

    def __init__(self, yml_conf, conf):
        self.yml_conf, self.conf = yml_conf, conf
        self.st = hiavi_settings(yml_conf)

    def prepare(self):
        self.data = prepare_hiavi_data(self.yml_conf)
        self.s, self.a = self.data["hiavi_s"], self.data["hiavi_a"]
        self.kin = hiavi_kinematics(self.yml_conf, self.data)
        return self.data

    def _k(self, idx):
        return None if self.kin is None else self.kin[idx]

    def fold_env(self, tr):
        return fold_trans_prob(self.yml_conf, self.data, tr)

    def fit_independent(self, K, T_env, idx, kf_ind):
        best, best_ll = None, -np.inf
        fits = cpu_map(_fit_restart, [(K, T_env, _seed(self.yml_conf["seed"], kf_ind, rs), self.st, self.s[idx],
                                       self.a[idx], self._k(idx))
                                      for rs in range(int(self.yml_conf.get("hiavi_restarts", 10)))],
                       jobs_from(self.yml_conf, "hiavi_restart_jobs"))
        for m, ll in fits:          # same order / rule as the serial loop
            if np.isfinite(ll) and ll > best_ll:
                best, best_ll = m, ll
        if best is None:
            raise RuntimeError(f"all HIAVI restarts failed (K={K}, fold {kf_ind})")
        return best, best_ll

    def fit_coupled(self, m0, T_env, idx, kern):
        return fit_coupled(m0, T_env, self.s, self.a, None, idx, self.st, kern, n_outer=self.conf["n_outer"],
                           alpha0=self.conf["alpha0"], kin=self.kin)

    @staticmethod
    def extra(m):
        """coupling form, align (beta / mean centred diag B), B_fro and B (JSON) per fitted coupled model."""
        st = m.coupling_stats()
        return dict(coupling=st["coupling"], align=st["align"], B_fro=st["B_fro"],
                    B=json.dumps(np.round(np.asarray(m.B), 6).tolist()))

    def step_ll_indep(self, m0, T_env, idx):
        return hiavi_step_loglik(m0, self.s[idx], self.a[idx], self._k(idx))

    def posteriors_indep(self, m0, T_env, idx):
        return m0.posteriors(self.s[idx], self.a[idx], self._k(idx))

    def posteriors(self, m, T_env, idx, w, c):
        return m.posteriors(self.s[idx], self.a[idx], w, c, self._k(idx))

    def step_ll(self, m, T_env, idx, w, c):
        return m.step_loglik(self.s[idx], self.a[idx], w, c, self._k(idx))

    def loglik(self, m, T_env, idx, w, c):
        return m.loglik(self.s[idx], self.a[idx], w, c, self._k(idx))

    @staticmethod
    def alpha(m):
        return float(m.alpha)

    def kin_model(self, m):
        return getattr(m, "kin_model", None)

    def arrays(self, m, tag):
        out = {f"logp_tr_{tag}": m.logp_tr, f"pis_{tag}": m.pis, f"r_{tag}": m.r}
        if hasattr(m, "B"):
            out[f"B_{tag}"] = np.asarray(m.B)
        return out


def _d_by_state(d, conc, states):
    if states is None or np.shape(states) != np.shape(d) or not conc.any():
        return "{}"
    s = np.asarray(states)[conc]
    dd = np.asarray(d)[conc]
    return json.dumps({int(k): [float(dd[s == k].sum()), int((s == k).sum())] for k in np.unique(s)})


def heldout_scores(bk, T_env, model0, models, tr, te, kerns_te, eval_mask, valid=None, states=None):
    """
    Per-step predictive LLs on te for the independent and each coupled model; context from train.
    valid (N, T): real steps (padded steps of segment_policy: variable are excluded from every score).
    """
    out = {}
    l0 = bk.step_ll_indep(model0, T_env, te)
    for vname, (m, (w_tr, c_tr)) in models.items():
        post = getattr(bk, "context_posteriors", bk.posteriors)            # scales backends: ctx_source
        g_tr = post(m, T_env, tr, w_tr, c_tr)
        w_te, c_te = PartnerContext.context(kerns_te[vname], g_tr)
        l1 = bk.step_ll(m, T_env, te, w_te, c_te)
        msk = eval_mask[te][:, None] & (np.ones_like(w_te, dtype=bool) if valid is None else valid[te])
        conc = msk & (w_te > 0)
        d = l1 - l0
        ex = bk.extra(m) if hasattr(bk, "extra") else {}
        out[vname] = dict(alpha=bk.alpha(m), **ex, test_ll_indep=float(l0[msk].mean()),
                          test_ll_coupled=float(l1[msk].mean()),
                          d_total=float(d[msk].sum()), d_per_step=float(d[msk].mean()),
                          d_conc=float(d[conc].sum()) if conc.any() else 0.0,
                          d_conc_per_step=float(d[conc].mean()) if conc.any() else np.nan,
                          n_test_steps=int(msk.sum()), n_conc_steps=int(conc.sum()),
                          d_by_state=_d_by_state(d, conc, None if states is None else states[te]))
    return out


def run_cv(bk, conf, pc, K, variants, times=None, null_id=-1, base_cache=None, verbose=True, kernel_fn=None,
           null_kind="time_shift"):
    """
    One leave-one-animal-out pass (observed calendar if times is None, else shifted). Returns rows.
    kernel_fn(kern, tgt, src, vname) -> kern transforms every kernel after it is built (environment-matched null).
    """
    groups = np.asarray(bk.data["groups"]).astype(str)
    eval_mask = np.ones(len(groups), bool) if conf["eval_include_aug"] else original_mask(pc)
    animals = sorted(np.unique(groups))
    if conf.get("heldout_animals"):  # short ids ("10826") or full group names ("SWIRL_WHALE_v1_10826")
        want = [str(k) for k in conf["heldout_animals"]]
        sel = [g for g in animals if any(g == k or g.endswith("_" + k) or ("_" + k + "_") in g for k in want)]
        miss = [k for k in want if not any(g == k or g.endswith("_" + k) or ("_" + k + "_") in g for g in animals)]
        if miss:
            print(f"WARNING: heldout_animals not found in the data: {miss}")
        if not sel:
            raise ValueError(f"heldout_animals {want} matched none of {animals}")
        animals = sel
    rows = []
    for kf, an in enumerate(animals):
        te = np.where(groups == str(an))[0]
        tr = np.where(groups != str(an))[0]
        ck = (K, an)
        if base_cache is not None and ck in base_cache:
            T_env, m0, ll0 = base_cache[ck]
        else:
            T_env = bk.fold_env(tr)
            m0, ll0 = bk.fit_independent(K, T_env, tr, kf)
            if base_cache is not None:
                base_cache[ck] = (T_env, m0, ll0)
        models, kerns_te = {}, {}
        for vname, v in variants.items():
            kern_tr = build_kernel(pc, tr, tr, v, times=times)
            kerns_te[vname] = build_kernel(pc, te, tr, v, times=times)
            if kernel_fn is not None:
                kern_tr = kernel_fn(kern_tr, tr, tr, vname)
                kerns_te[vname] = kernel_fn(kerns_te[vname], te, tr, vname)
            models[vname] = bk.fit_coupled(m0, T_env, tr, kern_tr)
        st = bk.data.get("hiavi_s") if isinstance(getattr(bk, "data", None), dict) else None
        sc = heldout_scores(bk, T_env, m0, models, tr, te, kerns_te, eval_mask, valid=pc.valid, states=st)
        for vname, r in sc.items():
            m, (w_tr, c_tr) = models[vname]
            rows.append(dict(model=bk.name, K=K, fold=kf, heldout=an, variant=vname, null_id=null_id,
                             null_kind=null_kind if null_id >= 0 else "observed",
                             train_ll_indep=ll0, train_ll_coupled=bk.loglik(m, T_env, tr, w_tr, c_tr), **r))
            if verbose:
                print(f"{bk.name} K={K} hold {an} {vname:9s} null {null_id:3d}: alpha {r['alpha']:.3f} "
                      f"dLL/step {r['d_per_step']:+.4f} (context steps {r['n_conc_steps']}, "
                      f"dLL there {r['d_conc_per_step']:+.4f})")
    return rows


class EnvMatchedNull:
    """
    Kernel transform for the environment-matched social null. Every nonzero (target step i, source step j) of a
    kernel is moved to a random source step j' with the same environment state as j, of an animal other than the
    target, with |t_j' - t_i| >= min_dt_days (and |day-of-year difference| <= doy_window_days if set). The weight
    is kept; entries without a candidate after max_tries draws are dropped (share reported in .stats).
    """

    def __init__(self, pc, states, seed, rep, min_dt_days, doy_window_days=None, max_tries=50):
        self.pc, self.states = pc, np.asarray(states)
        if self.states.shape != pc.times.shape:
            raise ValueError(f"env_matched null: states {self.states.shape} != step metadata {pc.times.shape}")
        self.seed, self.rep = int(seed), int(rep)
        self.min_dt, self.doy = float(min_dt_days), doy_window_days
        self.max_tries = int(max_tries)
        self.stats = dict(entries=0, dropped=0)

    def __call__(self, kern, tgt, src, vname):
        from zlib import crc32
        Km = kern["K"].tocoo()
        if Km.nnz == 0:
            return kern
        pc, T = self.pc, self.pc.T
        tgt, src = np.asarray(tgt), np.asarray(src)
        s_state = self.states[src].ravel()
        s_time = pc.times[src].ravel()
        s_an = np.repeat(pc.animal[src], T)
        s_ok = pc.valid[src].ravel() & (s_state >= 0)
        t_time = pc.times[tgt].ravel()
        t_an = np.repeat(pc.animal[tgt], T)
        rng = np.random.default_rng([self.seed, self.rep, crc32(f"{vname}|{len(tgt)}|{int(tgt[0])}".encode())])
        pools = {int(k): np.flatnonzero(s_ok & (s_state == k)) for k in np.unique(s_state[s_ok])}
        rows, cols, vals = Km.row, Km.col.copy(), Km.data.copy()
        new = np.full(len(cols), -1)
        st = s_state[cols]
        for k, pool in pools.items():
            todo = np.flatnonzero((st == k) & (new < 0))
            for _ in range(self.max_tries):
                if not len(todo) or not len(pool):
                    break
                cand = pool[rng.integers(0, len(pool), len(todo))]
                ok = (s_an[cand] != t_an[rows[todo]]) & (np.abs(s_time[cand] - t_time[rows[todo]]) >= self.min_dt)
                if self.doy is not None:
                    dd = np.abs(np.mod(s_time[cand], 365.25) - np.mod(t_time[rows[todo]], 365.25))
                    ok &= np.minimum(dd, 365.25 - dd) <= float(self.doy)
                new[todo[ok]] = cand[ok]
                todo = todo[~ok]
        keep = new >= 0
        self.stats["entries"] += int(len(new))
        self.stats["dropped"] += int((~keep).sum())
        from scipy import sparse as sp
        Kn = sp.csr_matrix((vals[keep], (rows[keep], new[keep])), shape=Km.shape)
        return dict(kern, K=Kn)


def synchrony(pc, gamma, variant, times=None, mask=None):
    """Mean expected agreement sum_k gamma_i c_i over steps with context (full-data independent posteriors)."""
    idx = np.arange(pc.N)
    kern = build_kernel(pc, idx, idx, variant, times=times)
    w, c = PartnerContext.context(kern, gamma)
    m = (w > 0) & pc.valid if mask is None else (w > 0) & pc.valid & mask[:, None]
    if not m.any():
        return np.nan, 0
    agree = (gamma * c).sum(-1)
    return float(agree[m].mean()), int(m.sum())


def _kin_final(bk, m, gamma, tag):
    """Kinematic parameters, labels and per-step P(exploit) of a fitted model (empty without kinematics)."""
    km = bk.kin_model(m)
    if km is None:
        return {}, None
    cfg = kin_conf(bk.yml_conf)
    lab = labels_from_conf(km, cfg)
    pe, px = p_exploit(gamma, lab)
    out = {f"p_exploit_{tag}": pe, f"p_explore_{tag}": px, f"kin_labels_{tag}": np.asarray(lab["label"])}
    out.update(km.params(prefix=f"kin_{tag}_"))
    return out, lab


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def make_backend(yml_conf, conf):
    b = str(conf.get("backend", "hiavi")).lower()
    if b == "hiavi":
        return HiaviBackend(yml_conf, conf)
    if b == "swirl":
        from naturenet.models.irl.swirl_multiagent import SwirlBackend
        return SwirlBackend(yml_conf, conf)
    if b in ("swirl_scales", "hiql_scales"):          # decision-scale toggles + coupling (scales_multiagent)
        from naturenet.models.irl.scales_multiagent import ScalesHiqlBackend, ScalesSwirlBackend
        return (ScalesSwirlBackend if b == "swirl_scales" else ScalesHiqlBackend)(yml_conf, conf)
    raise ValueError(f"multiagent.backend must be hiavi | swirl | swirl_scales | hiql_scales, got {b}")


# ---------------------------------------------------------------------------
# Parts (parallel / resumable runs): the observed CV and every time-shift null replicate can run as separate
# jobs (--part obs | null:<i> | null:<i>-<j>) that write <out_dir>/<ma_subdir>/parts/<fingerprint>/cv_K<K>_*.csv;
# the default run (no --part) reuses every part file present and computes the rest, then does the full-data fits
# and the summary as before. Null replicate r always uses the r-th shift draw (drawn first, in order), so parts
# merge into exactly the rows of a single run. The independent fits per (K, held-out animal) are cached as
# pickles in the same folder and shared by all parts (they do not depend on the calendar shift).
# fingerprint = hash of the YAML without multiagent.n_null / n_null_sync (adding replicates keeps the parts).
# ---------------------------------------------------------------------------

def _fingerprint(yml_conf):
    import hashlib
    y = json.loads(json.dumps(yml_conf, sort_keys=True, default=str))
    m = y.get("multiagent") or {}
    for k in ("n_null", "n_null_sync", "null_kind", "env_null", "null_test_variants"):  # null settings: not obs parts
        m.pop(k, None)
    return hashlib.sha1(json.dumps(y, sort_keys=True).encode()).hexdigest()[:12]


class DiskCache(dict):
    """dict of (K, animal) -> (T_env, model, train LL), mirrored to pickles (atomic writes; shared by parts)."""

    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        os.makedirs(folder, exist_ok=True)

    def _path(self, key):
        K, an = key
        return os.path.join(self.folder, f"base_K{int(K)}_{re.sub(r'[^A-Za-z0-9_.-]', '_', str(an))}.pkl")

    def __contains__(self, key):
        return dict.__contains__(self, key) or os.path.exists(self._path(key))

    def __getitem__(self, key):
        if not dict.__contains__(self, key):
            import pickle
            with open(self._path(key), "rb") as f:
                dict.__setitem__(self, key, pickle.load(f))
        return dict.__getitem__(self, key)

    def __setitem__(self, key, value):
        import pickle
        dict.__setitem__(self, key, value)
        path = self._path(key)
        tmp = f"{path}.tmp{os.getpid()}"
        try:
            with open(tmp, "wb") as f:
                pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
        except Exception as e:  # noqa: BLE001  (unpicklable backend model: keep it in memory only)
            print(f"WARNING: could not cache the independent fit {key}: {e}")
            if os.path.exists(tmp):
                os.remove(tmp)


def parse_part(part, n_null):
    """None | 'obs' | 'null:<i>' | 'null:<i>-<j>' (inclusive) | 'null:all' -> (do_obs, [null ids])."""
    if part in (None, "", "all", "merge"):
        return None
    if part == "obs":
        return True, []
    if part.startswith("null:"):
        r = part[5:]
        if r == "all":
            ids = list(range(n_null))
        elif "-" in r:
            a, b = (int(x) for x in r.split("-"))
            ids = list(range(a, b + 1))
        else:
            ids = [int(r)]
        bad = [i for i in ids if not 0 <= i < n_null]
        if bad:
            raise ValueError(f"null replicate ids {bad} outside 0..{n_null - 1} (multiagent.n_null)")
        return False, ids
    raise ValueError(f"--part must be obs | null:<i> | null:<i>-<j> | null:all, got {part!r}")


def _part_csv(folder, K, null_id, null_kind="time_shift"):
    tag = "null" if null_kind == "time_shift" else "envnull"
    return os.path.join(folder, f"cv_K{int(K)}_obs.csv" if null_id < 0 else f"cv_K{int(K)}_{tag}{int(null_id):04d}.csv")


def _cv_part(folder, K, null_id, compute, null_kind="time_shift", expect=None):
    """Rows of one CV pass: read the part file if present, else compute and write it.
    expect: variant names the part must contain; a null part written with a smaller null-variant set (e.g. before
    null_test_variants was added) is recomputed instead of silently mixing variant sets."""
    path = _part_csv(folder, K, null_id, null_kind) if folder else None
    if path and os.path.exists(path):
        old = pd.read_csv(path)
        miss = sorted(set(expect or ()) - set(old["variant"].astype(str))) if "variant" in old else []
        if not miss:
            return old.to_dict("records")
        print(f"part {os.path.basename(path)} lacks null variant(s) {miss}: recomputing")
    rows = compute()
    if path:
        atomic_to_csv(pd.DataFrame(rows), path, index=False)
    return rows


def select_heldout(conc, conf):
    """Data-driven held-out set from the concurrency report (None = keep heldout_animals / all animals).

    multiagent.heldout_min_context: True -> only animals with >= min_context_steps original steps that have partner
        context under sync_variant (animals without partners cannot show a coupling gain).
    multiagent.heldout_top_n: N -> the N animals with the most such steps (ties broken by id; after the filter above).
    An explicit heldout_animals list takes precedence over both.
    """
    if conf.get("heldout_animals"):
        return None
    top_n, need = conf.get("heldout_top_n"), bool(conf.get("heldout_min_context", False))
    if not top_n and not need:
        return None
    c = conc[conc["variant"] == conf["sync_variant"]]
    if need:
        c = c[c["steps_with_context"] >= int(conf["min_context_steps"])]
    c = c.sort_values(["steps_with_context", "animal"], ascending=[False, True])
    if top_n:
        c = c.head(int(top_n))
    out = [str(a) for a in c["animal"]]
    if not out:
        raise ValueError("heldout_top_n / heldout_min_context selected no animals (see ma_concurrency.csv)")
    return out


def run_multiagent(yml_conf, Ks=None, skip_null=False, verbose=True, backend=None, concurrency_only=False, part=None):
    yml_conf = expand_inputs(yml_conf)
    conf = ma_conf(yml_conf)
    if backend is not None:
        conf["backend"] = backend
        if not (yml_conf.get("multiagent") or {}).get("ma_subdir"):
            conf["ma_subdir"] = "multiagent" if backend == "hiavi" else f"multiagent_{backend}"
    bk = make_backend(yml_conf, conf)
    out_dir = os.path.join(yml_conf["out_dir"], conf["ma_subdir"])
    os.makedirs(out_dir, exist_ok=True)
    data = bk.prepare()
    pc = step_metadata(yml_conf, data)
    variants = conf["variants"]
    win = window_days(conf, pc)
    rng = np.random.default_rng(conf["seed"])
    animals = sorted(np.unique(pc.animal))
    orig = original_mask(pc)

    conc = concurrency_report(pc, variants, out_dir)
    ok = conc[(conc["variant"] == conf["sync_variant"]) & (conc["steps_with_context"] >= conf["min_context_steps"])]
    if len(ok) < 2:
        print(f"WARNING: fewer than 2 animals have >= {conf['min_context_steps']} steps with partner context; "
              "the multi-agent test has no power on this window")
    if concurrency_only:
        return {"concurrency": conc}
    sel_h = select_heldout(conc, conf)
    if sel_h is not None:
        conf["heldout_animals"] = sel_h
        print(f"held-out animals from the concurrency report ({len(sel_h)}): {sel_h}")

    null_shifts = [draw_shifts(animals, rng, win, conf["null_min_shift_days"]) for _ in range(int(conf["n_null"]))]
    sync_shifts = [draw_shifts(animals, rng, win, conf["null_min_shift_days"])
                   for _ in range(int(conf["n_null_sync"]))]
    null_kind = conf["null_kind"]
    en = conf["env_null"]
    n_null = len(null_shifts) if null_kind == "time_shift" else int(en.get("n_null") or conf["n_null"])
    sfx = "" if null_kind == "time_shift" else f"_{null_kind}"
    env_states = data.get("hiavi_s") if null_kind == "env_matched" else None
    if null_kind == "env_matched" and env_states is None:
        raise ValueError("null_kind env_matched needs the aligned environment states (data['hiavi_s'])")

    def null_kw(r):
        """run_cv keyword arguments of null replicate r."""
        if null_kind == "time_shift":
            return dict(times=pc.shifted_times(null_shifts[r], win))
        fn = EnvMatchedNull(pc, env_states, conf["seed"], r, en.get("min_dt_days") or conf["null_min_shift_days"],
                            en.get("doy_window_days"), en.get("max_tries", 50))
        return dict(kernel_fn=fn, null_kind=null_kind)

    def null_cv(K, r, cache, verbose_r):
        """rows of null replicate r (env_matched: + share of kernel entries without a matched candidate)."""
        kw = null_kw(r)
        rows_r = run_cv(bk, conf, pc, K, nv, null_id=r, base_cache=cache, verbose=verbose_r, **kw)
        fn = kw.get("kernel_fn")
        if fn is not None:
            share = fn.stats["dropped"] / max(fn.stats["entries"], 1)
            for row in rows_r:
                row["env_null_dropped"] = share
        return rows_r

    sel = parse_part(part, n_null)
    folder = os.path.join(out_dir, "parts", f"{re.sub(r'[^A-Za-z0-9_.-]', '_', str(bk.name))}_{_fingerprint(yml_conf)}")
    # part files are written by --part jobs (or multiagent.parts: True) and REUSED by the merge run whenever the
    # folder exists (it used to be ignored without multiagent.parts, so the merge recomputed every part serially)
    use_parts = sel is not None or bool(conf.get("parts", False)) or os.path.isdir(folder)
    folder = folder if use_parts else None
    nv = {v: variants[v] for v in conf["null_variants"] if v in variants}
    if sel is not None:             # one piece only (parallel job): write part files and return
        do_obs, null_ids = sel
        for K in (Ks or conf["Ks"]):
            K = int(K)
            cache = DiskCache(folder)
            if do_obs:
                _cv_part(folder, K, -1, lambda: run_cv(bk, conf, pc, K, variants, base_cache=cache, verbose=verbose))
            for r in null_ids:
                _cv_part(folder, K, r, lambda: null_cv(K, r, cache, False), null_kind, expect=nv)
                if verbose:
                    print(f"K={K}: null replicate {r} done")
        print("wrote parts in", folder)
        return None
    rows, sync_rows = [], []
    summary = {"model": bk.name, "kinematics": bk.kin is not None, "window_days": win, "animals": animals, "K": {},
               "null_kind": null_kind}
    kin_tables = []
    for K in (Ks or conf["Ks"]):
        K = int(K)
        cache = DiskCache(folder) if folder else {}
        rows_k = _cv_part(folder, K, -1, lambda: run_cv(bk, conf, pc, K, variants, base_cache=cache, verbose=verbose))
        if not skip_null:
            for r in range(n_null):
                rows_k += _cv_part(folder, K, r, lambda: null_cv(K, r, cache, False), null_kind, expect=nv)
                if verbose:
                    print(f"K={K}: {null_kind} null replicate {r + 1}/{n_null} done")
        rows += rows_k

        # full-data fits
        all_idx = np.arange(pc.N)
        T_all = bk.fold_env(all_idx)
        m0, ll0 = bk.fit_independent(K, T_all, all_idx, None)
        g0 = bk.posteriors_indep(m0, T_all, all_idx)
        sv = variants[conf["sync_variant"]]
        a_obs, n_obs = synchrony(pc, g0, sv, mask=orig)
        a_null = [synchrony(pc, g0, sv, times=pc.shifted_times(sh, win), mask=orig)[0] for sh in sync_shifts]
        pbar = g0[orig[:, None] & pc.valid].reshape(-1, K).mean(0)
        chance = float((pbar ** 2).sum())
        a_null = np.asarray([x for x in a_null if np.isfinite(x)])
        p_sync = float((1 + np.sum(a_null >= a_obs)) / (1 + len(a_null))) if len(a_null) else np.nan
        sync_rows += [dict(K=K, kind="observed", agreement=a_obs, n_steps=n_obs)] + \
                     [dict(K=K, kind="time_shift", agreement=x, n_steps=np.nan) for x in a_null]
        final = dict(times=pc.times, lat=pc.lat, lon=pc.lon, animal=pc.animal, key=pc.key, original=orig,
                     valid=pc.valid,
                     gamma_indep=g0, train_ll_indep=ll0, model=bk.name, **bk.arrays(m0, "indep"))
        kf0, lab0 = _kin_final(bk, m0, g0, "indep")
        final.update(kf0)
        k_all = bk._k(all_idx)
        if k_all is not None:
            final.update(kin_step=k_all.step, kin_turn=k_all.turn)
        if lab0 is not None:
            kin_tables.append(lab0.assign(K=K, model=bk.name, fit="indep"))
        for vname, v in variants.items():
            kern = build_kernel(pc, all_idx, all_idx, v)
            m, (w, c) = bk.fit_coupled(m0, T_all, all_idx, kern)
            g = bk.posteriors(m, T_all, all_idx, w, c)
            if hasattr(bk, "extra"):
                final.update({f"{k}_{vname}": v for k, v in bk.extra(m).items()})
            final.update({f"gamma_{vname}": g, f"w_{vname}": w, f"alpha_{vname}": bk.alpha(m),
                          f"train_ll_{vname}": bk.loglik(m, T_all, all_idx, w, c), **bk.arrays(m, vname)})
            kf, lab = _kin_final(bk, m, g, vname)
            final.update(kf)
            if lab is not None:
                kin_tables.append(lab.assign(K=K, model=bk.name, fit=vname))
        np.savez(os.path.join(out_dir, f"ma_final_K{K}{sfx}.npz"), **final)

        # summary
        df = pd.DataFrame(rows_k)
        sk = {"sync": dict(observed=a_obs, n_steps=n_obs, null_mean=float(np.mean(a_null)) if len(a_null) else None,
                           null_sd=float(np.std(a_null)) if len(a_null) else None, chance=chance, p=p_sync),
              "variants": {}}
        for vname in variants:
            ob = df[(df["variant"] == vname) & (df["null_id"] < 0)]
            nu = df[(df["variant"] == vname) & (df["null_id"] >= 0)]
            pooled_ = float(ob["d_total"].sum())
            n_steps = int(ob["n_test_steps"].sum())
            wv = final[f"w_{vname}"]
            sel = (wv > 0) & orig[:, None] & pc.valid
            ent = dict(pooled_d_total=pooled_, pooled_d_per_step=pooled_ / max(n_steps, 1),
                       pooled_d_conc=float(ob["d_conc"].sum()), n_conc_steps=int(ob["n_conc_steps"].sum()),
                       alpha_median=float(ob["alpha"].median()),
                       **({"beta_median": float(ob["beta"].median())} if "beta" in ob else {}),
                       animals_improved=int((ob["d_total"] > 0).sum()), n_animals=int(len(ob)),
                       full_data_alpha=float(final[f"alpha_{vname}"]),
                       # alpha * mean w on steps with context: the mixing weight actually applied (alpha can sit
                       # at its bound when w is small, e.g. under the proximity kernel)
                       effective_coupling=float(final[f"alpha_{vname}"] * wv[sel].mean()) if sel.any() else 0.0)
            if len(nu):
                null_pooled = nu.groupby("null_id")["d_total"].sum().to_numpy()
                null_alpha = nu.groupby("null_id")["alpha"].median().to_numpy()
                ent.update(null_pooled_mean=float(null_pooled.mean()), null_pooled_sd=float(null_pooled.std()),
                           p_gain=float((1 + np.sum(null_pooled >= pooled_)) / (1 + len(null_pooled))),
                           p_alpha=float((1 + np.sum(null_alpha >= ent["alpha_median"])) / (1 + len(null_alpha))),
                           n_null=int(len(null_pooled)))
                if "beta" in nu and "beta_median" in ent:     # partner hazard term (decision-scale backends)
                    null_beta = nu.groupby("null_id")["beta"].median().to_numpy()
                    ent.update(null_beta_mean=float(null_beta.mean()),
                               p_beta=float((1 + np.sum(null_beta >= ent["beta_median"])) / (1 + len(null_beta))))
            if "beta" in ob:
                ent["full_data_beta"] = float(final.get(f"beta_{vname}", np.nan))
            if "align" in ob and ob["align"].notna().any():         # log-linear coupling (align / matrix)
                ent.update(coupling=str(ob["coupling"].iloc[0]), align_median=float(ob["align"].median()),
                           B_fro_median=float(ob["B_fro"].median()),
                           full_data_align=float(final.get(f"align_{vname}", np.nan)))
                if len(nu) and "align" in nu:
                    null_al = nu.groupby("null_id")["align"].median().to_numpy()
                    ent.update(null_align_mean=float(np.nanmean(null_al)),
                               p_align=float((1 + np.sum(np.abs(null_al) >= abs(ent["align_median"])))
                                             / (1 + len(null_al))))          # two-sided: attraction or avoidance
            elif "coupling" in ob:
                ent["coupling"] = str(ob["coupling"].iloc[0])
            sk["variants"][vname] = ent
        sk["selection"] = selection_test(df, [v for v in conf["null_variants"] if v in variants])
        if lab0 is not None:
            sk["kinematic_labels_indep"] = list(map(str, lab0["label"]))
        summary["K"][str(K)] = sk
        print(json.dumps(sk, indent=1))

    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"ma_cv{sfx}.csv"), index=False)
    pd.DataFrame(sync_rows).to_csv(os.path.join(out_dir, f"ma_sync{sfx}.csv"), index=False)
    if kin_tables:
        pd.concat(kin_tables).to_csv(os.path.join(out_dir, f"ma_kinematics{sfx}.csv"), index=False)
    with open(os.path.join(out_dir, f"ma_summary{sfx}.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("wrote", out_dir)
    return summary


def selection_test(df, names):
    """
    Selection-aware test over several variants (kernel / coupling grid): observed max pooled gain over names vs
    the null distribution of the per-replicate max over the same names. None with < 2 names or no null rows.
    """
    if len(names) < 2:
        return None
    ob = df[(df["null_id"] < 0) & df["variant"].isin(names)].groupby("variant")["d_total"].sum()
    nu = df[(df["null_id"] >= 0) & df["variant"].isin(names)]
    if ob.empty:
        return None
    out = dict(variants=list(names), best_variant=str(ob.idxmax()), best_pooled_gain=float(ob.max()))
    if len(nu):
        mx = nu.groupby(["null_id", "variant"])["d_total"].sum().groupby("null_id").max().to_numpy()
        out.update(null_max_mean=float(mx.mean()), n_null=int(len(mx)),
                   p_gain_max=float((1 + np.sum(mx >= out["best_pooled_gain"])) / (1 + len(mx))))
    return out


def cli(default_backend="hiavi"):
    ap = argparse.ArgumentParser()
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--K", type=int, nargs="*", default=None)
    ap.add_argument("--skip_null", action="store_true")
    ap.add_argument("--concurrency_only", action="store_true",
                    help="only write ma_concurrency.csv / ma_pairs.npz (data-sufficiency check, e.g. new species)")
    ap.add_argument("--part", default=None, help="obs | null:<i> | null:<i>-<j> | null:all: run one piece of the CV "
                    "(parallel jobs; then run without --part to merge, fit the full data and write the summary)")
    ap.add_argument("--backend", default=None, help="hiavi | swirl | swirl_scales | hiql_scales (default: "
                    "multiagent.backend or " +
                    default_backend + ")")
    args = ap.parse_args()
    conf = read_conf(args.yaml)
    b = args.backend or (conf.get("multiagent") or {}).get("backend") or default_backend
    run_multiagent(conf, Ks=args.K, skip_null=args.skip_null, backend=b, concurrency_only=args.concurrency_only,
                   part=args.part)


if __name__ == "__main__":
    cli("hiavi")
