"""
Step-length / turning-angle hidden Markov models (momentuHMM-equivalent) with grouped cross-validation.

This is the conventional baseline for the Washington Predator-Prey Project (WPPP) work: it reproduces the
Bassing et al. 2024 (Ecology 105:e4448) two-state HMMs (gamma steps with a zero mass, von Mises turns with mean 0,
step mean / sd ~ daytime + cosinor(hour, 12), transition probabilities ~ habitat and predator / prey RSF covariates)
and scores every model on held-out animals, so NatureNet models fitted to the same steps can be compared on
the same footing (held-out log-likelihood per step, not only AIC on the training animals).

    python -m naturenet.models.hmm.step_hmm -y config/hmm/wppp_step_hmm.yaml --subset elk_smr

Config::

    steps_manifest: /data/.../{dataset}_steps_manifest.json      # naturenet.telemetry.steps output; {dataset}
    subsets:                                                      # is filled from the subset's dataset
      elk_smr: {dataset: wppp_elk, season: Summer, study_area: null,
                trans: [TRI, PercOpen, Dist2Road, COUG_RSF, WOLF_RSF],
                step_covs: [daytime, cosinor12], zeromass: auto,
                init: {mean: [100, 450], sd: [100, 450], zeromass: [0.01, 0.005], kappa: [0.1, 0.5]}}
    models: [iid, "null", covariates]   # iid = one state; null = 2 states, no covariates (Bassing m1);
                                      # covariates = step_covs on step mean / sd and trans on transitions (m2)
    n_states: 2
    n_folds: 5                        # leave-animals-out folds (uid); 0 = full-data fit only
    seed: 0
    restarts: 3                       # extra fits from jittered starts; best training likelihood is kept
    standardize: true                 # z-score continuous transition covariates on the training animals
    max_iter: 500
    out_dir: /data/.../hmm/wppp/{subset}

Writes ``fit_<model>.json`` (estimates, SEs from the observed information, AIC, state occupancy),
``cv_<model>.csv`` (per fold: held-out log-likelihood, steps, animals) and ``summary.json`` (per-model mean
held-out log-likelihood per step and the difference to ``null``). Finished outputs are skipped unless --force.
A missing manifest or subset with no steps warns and exits 0 without outputs.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

BINARY_HINT = ("daytime", "SnowCover", "snow_flag")


# ------------------------------------------------------------------------------------------------ design matrices
def step_design(df, step_covs):
    cols, names = [np.ones(len(df))], ["(Intercept)"]
    for c in step_covs or []:
        if c == "cosinor12" or c.startswith("cosinor"):
            per = float(c.replace("cosinor", "") or 12)
            h = pd.to_numeric(df["hour"], errors="coerce").to_numpy(float)
            cols += [np.cos(2 * np.pi * h / per), np.sin(2 * np.pi * h / per)]
            names += [f"cos(hour/{per:g})", f"sin(hour/{per:g})"]
        else:
            cols.append(pd.to_numeric(df[c], errors="coerce").to_numpy(float))
            names.append(c)
    return np.nan_to_num(np.column_stack(cols)), names


def trans_design(df, trans, stats=None, standardize=True):
    cols, names, st = [np.ones(len(df))], ["(Intercept)"], dict(stats or {})
    for c in trans or []:
        x = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
        binary = c in BINARY_HINT or set(np.unique(x[np.isfinite(x)])) <= {0.0, 1.0}
        if standardize and not binary:
            if c not in st:
                st[c] = (float(np.nanmean(x)), float(np.nanstd(x)) or 1.0)
            x = (x - st[c][0]) / st[c][1]
        cols.append(np.where(np.isfinite(x), x, 0.0))          # missing covariate -> mean (momentuHMM drops)
        names.append(c)
    return np.column_stack(cols), names, st


def pad_tracks(df, *arrays):
    """Group rows by track_id (input already sorted) -> (n_tracks, T) padded arrays + mask."""
    codes, idx = np.unique(df["track_id"].to_numpy(str), return_inverse=True)
    order = np.argsort(idx, kind="stable")
    counts = np.bincount(idx)
    T = int(counts.max())
    pos = np.concatenate([np.arange(n) for n in counts])
    rows = idx[order]
    out = []
    for a in arrays:
        a = np.asarray(a)
        shp = (len(codes), T) + a.shape[1:]
        z = np.zeros(shp, dtype=float)
        z[rows, pos] = a[order]
        out.append(z)
    mask = np.zeros((len(codes), T), bool)
    mask[rows, pos] = True
    return out, mask


# ------------------------------------------------------------------------------------------------ likelihood (jax)
def _jax():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax.scipy.special import gammaln, i0e, logsumexp
    return jax, jnp, gammaln, i0e, logsumexp


class StepHMM:
    """N-state HMM; params are a flat vector (unpacked by ``unpack``)."""

    def __init__(self, n_states, n_step_cov, n_trans_cov, zeromass):
        self.N, self.ps, self.pt, self.zm = int(n_states), int(n_step_cov), int(n_trans_cov), bool(zeromass)
        N = self.N
        self.sizes = dict(mean=N * self.ps, sd=N * self.ps, zm=N if self.zm else 0, kappa=N,
                          trans=N * (N - 1) * self.pt, delta=N - 1)

    @property
    def n_params(self):
        return int(sum(self.sizes.values()))

    def unpack(self, th):
        out, i = {}, 0
        for k, n in self.sizes.items():
            out[k] = th[i:i + n]
            i += n
        N = self.N
        out["mean"] = out["mean"].reshape(N, self.ps)
        out["sd"] = out["sd"].reshape(N, self.ps)
        out["trans"] = out["trans"].reshape(N * (N - 1), self.pt)
        return out

    def init_vector(self, init, rng=None, jitter=0.0):
        N = self.N
        mean = np.zeros((N, self.ps))
        sd = np.zeros((N, self.ps))
        # state ordering (encamped < exploratory) is enforced on the intercept: state k = state k-1 + softplus
        m0 = np.log(np.asarray(init["mean"], float))
        mean[0, 0] = m0[0]
        for k in range(1, N):
            mean[k, 0] = np.log(np.expm1(max(m0[k] - m0[k - 1], 1e-3)))
        sd[:, 0] = np.log(np.asarray(init["sd"], float))
        zm = np.log(np.asarray(init.get("zeromass", [0.01] * N), float) /
                    (1 - np.asarray(init.get("zeromass", [0.01] * N), float))) if self.zm else np.zeros(0)
        kappa = np.log(np.asarray(init["kappa"], float))
        trans = np.zeros((N * (N - 1), self.pt))
        trans[:, 0] = -1.5
        th = np.concatenate([mean.ravel(), sd.ravel(), zm, kappa, trans.ravel(), np.zeros(N - 1)])
        if rng is not None and jitter:
            th = th + rng.normal(0, jitter, th.shape)
        return th

    def build(self):
        jax, jnp, gammaln, i0e, logsumexp = _jax()
        N = self.N

        def log_gamma_trans(p, Xt):          # (B, T, N, N) log transition matrices from Xt (B, T, pt)
            eta = jnp.einsum("btp,kp->btk", Xt, p["trans"])     # off-diagonal logits
            full = jnp.zeros(Xt.shape[:2] + (N, N))
            k = 0
            for i in range(N):
                for j in range(N):
                    if i != j:
                        full = full.at[:, :, i, j].set(eta[:, :, k])
                        k += 1
            return full - logsumexp(full, axis=-1, keepdims=True)

        def log_emis(p, step, ang, Xs, has_step, has_ang):     # (B, T, N)
            # ordered intercepts (state 0 = encamped): b_k = b_{k-1} + softplus(raw_k); slopes enter linearly
            raw = p["mean"][:, 0]
            b = jnp.cumsum(jnp.concatenate([raw[:1], jax.nn.softplus(raw[1:])]))
            lmean = b[None, None, :] + jnp.einsum("btp,np->btn", Xs[..., 1:], p["mean"][:, 1:])
            lsd = jnp.einsum("btp,np->btn", Xs, p["sd"])
            mu, sd = jnp.exp(lmean), jnp.exp(lsd)
            shape = (mu / sd) ** 2
            rate = mu / sd ** 2
            x = jnp.where(step > 0, step, 1.0)[..., None]
            lg = shape * jnp.log(rate) - gammaln(shape) + (shape - 1) * jnp.log(x) - rate * x
            if self.zm:
                z = jax.nn.sigmoid(p["zm"])
                lpos = jnp.log1p(-z) + lg
                lstep = jnp.where((step == 0)[..., None], jnp.log(z), lpos)
            else:
                lstep = jnp.where((step == 0)[..., None], -1e3, lg)   # zero step under a pure gamma: penalised
            kap = jnp.exp(p["kappa"])
            lvm = kap * jnp.cos(ang)[..., None] - jnp.log(2 * jnp.pi * i0e(kap)) - kap
            return jnp.where(has_step[..., None], lstep, 0.0) + jnp.where(has_ang[..., None], lvm, 0.0)

        def track_ll(th, step, ang, Xs, Xt, mask):            # per-track log-likelihood (B,)
            p = self.unpack(th)
            has_step = mask & jnp.isfinite(step)
            has_ang = mask & jnp.isfinite(ang)
            step0 = jnp.nan_to_num(step)
            ang0 = jnp.nan_to_num(ang)
            le = log_emis(p, step0, ang0, Xs, has_step, has_ang)
            lG = log_gamma_trans(p, Xt) if N > 1 else jnp.zeros(Xt.shape[:2] + (1, 1))
            ld = jnp.concatenate([jnp.zeros(1), p["delta"]])
            ld = ld - logsumexp(ld)
            a0 = ld[None, :] + le[:, 0]

            def body(a, t):
                nxt = logsumexp(a[:, :, None] + lG[:, t - 1], axis=1) + le[:, t]
                a = jnp.where(mask[:, t][:, None], nxt, a)
                return a, None

            T = step.shape[1]
            a, _ = jax.lax.scan(body, a0, jnp.arange(1, T)) if T > 1 else (a0, None)
            return logsumexp(a, axis=1)

        def nll(th, *data):
            return -jnp.sum(track_ll(th, *data))

        self._track_ll = jax.jit(track_ll)
        self._nll = jax.jit(nll)
        self._grad = jax.jit(jax.grad(nll))
        self._hess = jax.jit(jax.hessian(nll))
        return self

    def fit(self, data, th0, max_iter=500):
        from scipy.optimize import minimize
        f = lambda th: float(self._nll(th, *data))                      # noqa: E731
        g = lambda th: np.asarray(self._grad(th, *data), dtype=float)   # noqa: E731
        r = minimize(f, th0, jac=g, method="L-BFGS-B", options=dict(maxiter=int(max_iter)))
        return r

    def loglik_tracks(self, th, data):
        return np.asarray(self._track_ll(th, *data), dtype=float)


# ------------------------------------------------------------------------------------------------ data prep
def subset_frame(df, spec):
    d = df
    for k in ("season", "study_area"):
        v = spec.get(k)
        if v:
            d = d[d[k].astype(str).isin([v] if isinstance(v, str) else list(v))]
    if spec.get("season_ids"):
        d = d[d["season_id"].astype(str).isin(spec["season_ids"])]
    return d.sort_values(["track_id", "timestamp"]).reset_index(drop=True)


def default_init(df, N):
    pos = df["step_m"][(df["step_m"] > 0) & np.isfinite(df["step_m"])]
    q = np.quantile(pos, np.linspace(0.25, 0.75, N)) if len(pos) else np.linspace(100, 1000, N)
    return dict(mean=list(q), sd=list(q), zeromass=[0.01] * N, kappa=list(np.linspace(0.1, 1.0, N)))


def arrays(df, step_covs, trans, stats=None, standardize=True):
    Xs, sn = step_design(df, step_covs)
    Xt, tn, st = trans_design(df, trans, stats, standardize)
    (step, ang, Xs_p, Xt_p), mask = pad_tracks(df, df["step_m"].to_numpy(float), df["angle"].to_numpy(float), Xs, Xt)
    step = np.where(mask, step, np.nan)
    ang = np.where(mask, ang, np.nan)
    return (step, ang, Xs_p, Xt_p, mask), sn, tn, st


def model_spec(name, spec):
    if name == "iid":
        return dict(n_states=1, step_covs=[], trans=[])
    if name == "null":
        return dict(n_states=None, step_covs=[], trans=[])
    if name == "covariates":
        return dict(n_states=None, step_covs=spec.get("step_covs", []), trans=spec.get("trans", []))
    if isinstance(name, dict):
        return name
    raise ValueError(f"unknown model {name!r} (iid | null | covariates | {{name, n_states, step_covs, trans}})")


def _fit_one(df, ms, N, spec, cfg, stats=None, seed=0):
    zeromass = spec.get("zeromass", "auto")
    zm = bool((df["step_m"] == 0).any()) if zeromass == "auto" else bool(zeromass)
    data, sn, tn, st = arrays(df, ms["step_covs"], ms["trans"], stats, cfg.get("standardize", True))
    mdl = StepHMM(N, len(sn), len(tn), zm).build()
    init = spec.get("init") or default_init(df, N)
    if N == 1:
        pos = df["step_m"][df["step_m"] > 0]
        init = dict(mean=[float(pos.mean())], sd=[float(pos.std())], zeromass=[0.01], kappa=[0.3])
    else:
        init = {k: list(v)[:N] for k, v in init.items()}
    rng = np.random.default_rng(seed)
    best = None
    for r in range(1 + int(cfg.get("restarts", 3))):
        th0 = mdl.init_vector(init, rng if r else None, jitter=0.3 if r else 0.0)
        res = mdl.fit(data, th0, cfg.get("max_iter", 500))
        if np.isfinite(res.fun) and (best is None or res.fun < best.fun):
            best = res
    return mdl, best, data, sn, tn, st, zm


def _ll_heldout(mdl, th, df, ms, st, cfg):
    data, *_ = arrays(df, ms["step_covs"], ms["trans"], st, cfg.get("standardize", True))
    return float(mdl.loglik_tracks(th, data).sum()), int(np.isfinite(data[0]).sum())


def _folds(uids, k, seed):
    rng = np.random.default_rng(seed)
    u = np.array(sorted(set(uids)))
    rng.shuffle(u)
    return [set(u[i::k]) for i in range(k)]


def _estimates(mdl, res, data, sn, tn, N):
    th = res.x
    try:
        H = np.asarray(mdl._hess(th, *data), dtype=float)
        cov = np.linalg.pinv(H)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except Exception:  # noqa: BLE001
        se = np.full_like(th, np.nan)
    p, s = mdl.unpack(th), mdl.unpack(se)
    out = dict(step_mean_log={f"state{k}": dict(zip(sn, map(float, p["mean"][k]))) for k in range(N)},
               step_sd_log={f"state{k}": dict(zip(sn, map(float, p["sd"][k]))) for k in range(N)},
               kappa_log=list(map(float, p["kappa"])), zeromass_logit=list(map(float, p["zm"])),
               trans_logit={}, se={})
    k = 0
    for i in range(N):
        for j in range(N):
            if i != j:
                out["trans_logit"][f"{i}->{j}"] = {n: dict(est=float(p["trans"][k, q]), se=float(s["trans"][k, q]))
                                                   for q, n in enumerate(tn)}
                k += 1
    out["note"] = ("state 0 = encamped (shorter steps). step_mean_log intercepts of states > 0 are softplus "
                   "increments over the previous state (ordering constraint); read fitted_step_mean_m_at_intercept")
    lm = [p["mean"][0, 0]]
    for kk in range(1, N):
        lm.append(lm[-1] + np.log1p(np.exp(p["mean"][kk, 0])))
    out["fitted_step_mean_m_at_intercept"] = list(map(float, np.exp(lm)))
    out["fitted_step_sd_m_at_intercept"] = list(map(float, np.exp(p["sd"][:, 0])))
    return out


def run(cfg, subset, force=False):
    spec = cfg["subsets"][subset]
    od = cfg["out_dir"].format(subset=subset)
    os.makedirs(od, exist_ok=True)
    summ_p = os.path.join(od, "summary.json")
    if os.path.exists(summ_p) and not force:
        print(f"exists: {summ_p}")
        return json.load(open(summ_p))
    mp = cfg["steps_manifest"].format(dataset=spec["dataset"])
    if not os.path.exists(mp):
        print(f"WARNING: {subset}: step manifest not found, skipping: {mp}")
        return None
    from naturenet.telemetry.schema import read_manifest, require
    from naturenet.telemetry.steps import read_steps
    man = read_manifest(mp)
    require(man, "fit_step_hmm")
    df = subset_frame(read_steps(man["steps"]), spec)
    missing = [c for c in spec.get("trans", []) if c not in df.columns]
    if missing:
        print(f"WARNING: {subset}: transition covariates {missing} not in the step table; dropped from 'covariates'")
        spec = dict(spec, trans=[c for c in spec.get("trans", []) if c in df.columns])
    share = {c: float(df[c].isna().mean()) for c in spec.get("trans", [])}
    empty = [c for c, v in share.items() if v == 1.0]
    if empty:                                 # would otherwise be fitted silently as a constant
        print(f"WARNING: {subset}: transition covariates {empty} are missing at every fix; dropped from 'covariates'")
        spec = dict(spec, trans=[c for c in spec["trans"] if c not in empty])
    if any(v > 0 for v in share.values()):
        print(f"{subset}: share of fixes missing each covariate (set to its mean): {share}")
    if df["step_m"].notna().sum() < 50:
        print(f"WARNING: {subset}: only {int(df['step_m'].notna().sum())} steps; nothing fitted")
        return None
    N = int(cfg.get("n_states", 2))
    k = int(cfg.get("n_folds", 5))
    seed = int(cfg.get("seed", 0))
    summary = dict(subset=subset, dataset=spec["dataset"], n_steps=int(df["step_m"].notna().sum()),
                   n_animals=int(df["uid"].nunique()), n_tracks=int(df["track_id"].nunique()),
                   covariate_missing_share=share, models={})
    for name in cfg.get("models", ["iid", "null", "covariates"]):
        name = "null" if name is None else name      # YAML reads a bare null as None
        ms = model_spec(name, spec)
        mname = name if isinstance(name, str) else name["name"]
        Nm = ms["n_states"] or N
        fp = os.path.join(od, f"fit_{mname}.json")
        cvp = os.path.join(od, f"cv_{mname}.csv")
        if not (os.path.exists(fp) and os.path.exists(cvp)) or force:
            mdl, res, data, sn, tn, st, zm = _fit_one(df, ms, Nm, spec, cfg, seed=seed)
            ll = -float(res.fun)
            fit = dict(model=mname, n_states=Nm, zeromass=zm, converged=bool(res.success), message=str(res.message),
                       loglik=ll, n_params=mdl.n_params, aic=2 * mdl.n_params - 2 * ll,
                       ll_per_step=ll / summary["n_steps"], step_covs=sn, trans=tn, standardization=st,
                       estimates=_estimates(mdl, res, data, sn, tn, Nm))
            json.dump(fit, open(fp, "w"), indent=1)
            rows = []
            for f, test in enumerate(_folds(df["uid"], k, seed) if k > 1 else []):
                tr_df, te_df = df[~df["uid"].isin(test)], df[df["uid"].isin(test)]
                if te_df["step_m"].notna().sum() == 0:
                    continue
                m2, r2, _, _, _, st2, _ = _fit_one(tr_df, ms, Nm, spec, cfg, seed=seed + f + 1)
                lt, nt = _ll_heldout(m2, r2.x, te_df, ms, st2, cfg)
                rows.append(dict(fold=f, test_animals=len(test), test_steps=nt, heldout_ll=lt, ll_per_step=lt / nt,
                                 converged=bool(r2.success)))
            pd.DataFrame(rows).to_csv(cvp, index=False)
        fit = json.load(open(fp))
        cv = pd.read_csv(cvp) if os.path.getsize(cvp) > 1 else pd.DataFrame()
        summary["models"][mname] = dict(
            aic=fit["aic"], ll_per_step_train=fit["ll_per_step"], converged=fit["converged"],
            heldout_ll_per_step=(float(cv["heldout_ll"].sum() / cv["test_steps"].sum()) if len(cv) else None),
            n_folds=int(len(cv)))
    base = summary["models"].get("null", {}).get("heldout_ll_per_step")
    for m in summary["models"].values():
        h = m["heldout_ll_per_step"]
        m["heldout_gain_vs_null"] = (h - base) if (h is not None and base is not None) else None
    json.dump(summary, open(summ_p, "w"), indent=1)
    print(json.dumps(summary, indent=1))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--subset", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    run(cfg, a.subset, a.force)


if __name__ == "__main__":
    main()
