"""
Grid step-selection baselines on the IRL data pipeline: SSF / iSSA-type conditional logit (K = 1) and HMM-SSF
(K latent behavioural states, each with its own selection coefficients; Nicosia et al. 2017, Klappstein et al. 2023).

They use the SAME sequences, alignment, padding, animal-grouped folds, per-fold transition tensor T (train animals)
and optional kinematic block as HIQL (run_hiavi_kfold.prepare_hiavi_data / fold_trans_prob / hiavi_kinematics), and
score the SAME event: the next move a_t in {stay, 8 neighbours} given the state x_t. Held-out LL per real step is
therefore directly comparable with HIQL, SWIRL, IAVI and the ARHMM re-scored on actions (plot_ll_comparison methods
"ssf" and "hmm_ssf").

Choice model for step t (all 9 moves available, as in the IRL models):

    P(a_t = j | x_t, a_{t-1}, z_t = k) = softmax_j( h(x_t, j) . beta_k^hab + m(a_{t-1}, j) . beta_k^mov )

    h(x, j)   expected habitat of the destination: sum_x' T[x, j, x'] phi(x')   (T from the train animals)
              habitat: profile  phi = z-scored state profiles (reward_env_projection profiles: SIT-FUSE cluster medians,
                                      Seascapes interpret profiles, ...), plus a 'profile missing' indicator
                       onehot   phi = state indicator (L2-penalised): the SSF analogue of a state-only reward with
                                      discount 0 (HIQL with hiavi_discount 0 is the saturated per-(x, a) version)
                       none     movement-only kernel
    m(p, j)   movement kernel: stay (j = stay), turn (cos of the angle between move j and the previous move;
              0 when either is a stay or the previous move is unknown), reverse (j opposite the previous move)

Because both terms depend only on (x_t, a_{t-1}, j), the likelihood is a weighted conditional logit over the table
W[x, p, a] of (posterior-weighted) step counts, so fits are fast even with one-hot habitat.

HMM-SSF: EM with forward-backward on the padded sequences (padding only at the end, as segment_policy variable
writes it), closed-form initial / transition updates (Dirichlet pseudo-count + sticky prior), weighted L-BFGS for each
state's coefficients and, with the run YAML's kinematics block, per-state zero-inflated gamma step / von Mises turn
emissions (kinematics.KinematicEmissions, initialised by step quantiles). Saved LL = LL_joint - LL_kin_pooled
(kinematics.comparable_ll; kin null fitted on the train animals) so it is on the HIQL + kin scale. K = 1 ignores
kinematics (the comparable LL of a one-state model equals its action LL). Best of `restarts` by TRAIN LL.

    python -m naturenet.models.ssf.grid_ssf -y <run>.yaml [--n_hidden K] [--run i] [--fold k ...]

The run YAML is a HIQL K-fold YAML (e.g. *_hiavi_kfold_kin.yaml) plus::

    ssf:
      variant: prof_move            # label (file tag); out_dir should be per variant
      n_hidden: 5                   # optional: K for this variant (sets n_hidden = min_latent = max_latent)
      num_runs: 3                   # optional: seeds (seed + i, run_uid <base>_loop_<i>_latent_<K>_states)
      habitat: profile              # profile | onehot | none
      profile_yaml: <reward_env_projection yaml>   # profile: profiles_csv, class_mapper, cluster_scale, ...
      profile_key: reward_env_projection
      movement: [stay, turn, reverse]
      kinematics: true              # use the YAML kinematics block in the HMM emissions (K > 1)
      l2: 0.001                     # ridge on all coefficients (onehot default 0.01)
      restarts: 3
      em_max_iters: 200
      em_tol: 1.0e-6                # relative change of the train LL
      sticky: 0.9                   # initial self-transition probability
      trans_pseudocount: 1.0

Outputs (base = <out_dir>/<run_uid>_<K>_<seed>, tag = _KF_<k>):
  base_ssf<tag>.npz          beta (K, d), feature names, logpi0, logP, kin params, train LL history
  base_ssf_LL<tag>.npz       LL (comparable), LL_joint, LL_kin_null, LL_action, learnt_zs (posterior mode), seq meta
  base_ssf_LL_test<tag>.npz  same for the test animals
  base_ssf<tag>_coefficients.csv   state, feature, beta, se (se: finite-difference Hessian, when d <= 150)
  <out_dir>/ll_ssf.csv       K, seed, run_uid, variant, fold, train_ll, test_ll
"""
from __future__ import annotations

import argparse
import os
import pickle

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from naturenet.environment.grid_utils import ACTION_FROM_STEP, N_ACTIONS
from naturenet.models.irl.kinematics import KinematicEmissions, comparable_ll, kin_conf, pooled
from naturenet.models.irl.parallel import update_csv
from naturenet.models.irl.run_hiavi_kfold import fold_trans_prob, hiavi_kinematics, prepare_hiavi_data
from naturenet.models.irl.swirl_data import (as_list, get_folds, iter_loop_configs, load_swirl_dataset,
                                             seq_meta_arrays, subsample_fold)

A = N_ACTIONS
P_CODES = A + 1                     # previous action -1 (unknown) .. 8 -> index 0 .. 9
_ANG = np.full(A, np.nan)
for (_dr, _dc), _a in ACTION_FROM_STEP.items():
    if _a:
        _ANG[_a] = np.arctan2(-_dr, _dc)
OPPOSITE = {1: 5, 2: 6, 3: 7, 4: 8, 5: 1, 6: 2, 7: 3, 8: 4}
SSF_DEFAULTS = dict(variant="ssf", habitat="profile", profile_yaml=None, profile_key="reward_env_projection",
                    movement=["stay", "turn", "reverse"], kinematics=True, l2=None, restarts=3, em_max_iters=200,
                    em_tol=1e-6, sticky=0.9, trans_pseudocount=1.0, init_noise=0.5)


# ---------------------------------------------------------------------------
# design tables
# ---------------------------------------------------------------------------

def movement_table(terms):
    """(P_CODES, A, d_m) movement kernel m(prev, j) and the term names."""
    cols = []
    for t in terms or []:
        M = np.zeros((P_CODES, A))
        for pi in range(P_CODES):
            p = pi - 1
            for j in range(A):
                if t == "stay":
                    M[pi, j] = float(j == 0)
                elif t == "turn":
                    M[pi, j] = np.cos(_ANG[j] - _ANG[p]) if (j > 0 and p > 0) else 0.0
                elif t == "reverse":
                    M[pi, j] = float(p > 0 and OPPOSITE[p] == j)
                else:
                    raise ValueError(f"unknown movement term {t!r} (stay | turn | reverse)")
        cols.append(M)
    if not cols:
        return np.zeros((P_CODES, A, 0)), []
    return np.stack(cols, -1), list(terms)


def state_profile_matrix(scfg, n_states, weights=None):
    """(S, V+1) z-scored state profiles (missing -> 0) + 'profile_missing' indicator, from a projection YAML."""
    from naturenet.config_io import read_yaml
    from naturenet.models.irl.reward_env_projection import DEFAULTS as PDEF, state_profiles
    if not scfg.get("profile_yaml") or not os.path.exists(scfg["profile_yaml"]):
        raise FileNotFoundError(f"ssf.profile_yaml {scfg.get('profile_yaml')!r} not found (habitat: profile)")
    conf = dict(PDEF)
    conf.update(read_yaml(scfg["profile_yaml"]).get(scfg.get("profile_key", "reward_env_projection"), {}) or {})
    mapper = None
    if conf["profile_index"] == "cluster":
        with open(conf["class_mapper"], "rb") as f:
            mapper = pickle.load(f)
    P, names = state_profiles(pd.read_csv(conf["profiles_csv"]), n_states, mapper, conf["cluster_scale"],
                              conf["profile_index"], conf["variables"])
    miss = ~np.isfinite(P).all(1)
    w = np.ones(n_states) if weights is None else np.asarray(weights, float)
    ok = ~miss & (w > 0)
    if ok.sum() < 2:
        raise ValueError("fewer than two visited states have a profile")
    mu = np.average(P[ok], axis=0, weights=w[ok])
    sd = np.sqrt(np.average((P[ok] - mu) ** 2, axis=0, weights=w[ok]))
    Z = np.where(np.isfinite(P), (P - mu) / np.where(sd > 0, sd, 1.0), 0.0)
    keep = sd > 0
    return np.column_stack([Z[:, keep], miss.astype(float)]), [n for n, k in zip(names, keep) if k] + ["profile_missing"]


def habitat_table(scfg, T, data, train_index):
    """(S, A, d_h) expected destination habitat and names; T is the fold's (S, A, S) tensor."""
    kind = scfg["habitat"]
    S = T.shape[0]
    if kind == "none":
        return np.zeros((S, A, 0)), []
    if kind == "onehot":
        return T, [f"state_{i}" for i in range(S)]
    if kind == "profile":
        s = data["hiavi_s"][train_index]
        m = data["hiavi_a"][train_index] >= 0
        w = np.bincount(s[m].ravel(), minlength=S)
        Phi, names = state_profile_matrix(scfg, S, w)
        return np.einsum("xay,yv->xav", T, Phi), names
    raise ValueError(f"ssf.habitat must be profile | onehot | none, got {kind!r}")


def prev_actions(data):
    """(N, T) previous move for each aligned step (-1 unknown / padded)."""
    a = data["hiavi_a"]
    acts = np.asarray(data["actions"])
    off = int(data["hiavi_offset"])
    if off >= 1:
        p = acts[:, off - 1: off - 1 + a.shape[1]]
    else:
        p = np.concatenate([np.full((a.shape[0], 1), -1), a[:, :-1]], 1)
    p = np.asarray(p, dtype=np.int64)
    if p.shape != a.shape:
        p = np.concatenate([np.full((a.shape[0], 1), -1), a[:, :-1]], 1)
    return np.where((a >= 0) & (p >= 0) & (p < A), p, -1)


# ---------------------------------------------------------------------------
# weighted conditional logit on the (x, prev, a) table
# ---------------------------------------------------------------------------

class ChoiceModel:
    def __init__(self, H, M, l2):
        self.H, self.M, self.l2 = H, M, float(l2)
        self.dh, self.dm = H.shape[2], M.shape[2]
        self.d = self.dh + self.dm

    def utilities(self, beta):
        Uh = self.H @ beta[:self.dh] if self.dh else np.zeros(self.H.shape[:2])
        Um = self.M @ beta[self.dh:] if self.dm else np.zeros(self.M.shape[:2])
        return Uh[:, None, :] + Um[None, :, :]                       # (S, P, A)

    def logp(self, beta):
        U = self.utilities(beta)
        return U - logsumexp(U, axis=-1, keepdims=True)

    def nll_grad(self, beta, W):
        lp = self.logp(beta)
        p = np.exp(lp)
        Wt = W.sum(-1, keepdims=True)
        R = W - Wt * p                                               # y - E[y], (S, P, A)
        nll = -np.sum(W * lp) + 0.5 * self.l2 * beta @ beta
        g = np.zeros(self.d)
        if self.dh:
            g[:self.dh] = -np.einsum("xa,xav->v", R.sum(1), self.H)
        if self.dm:
            g[self.dh:] = -np.einsum("pa,pav->v", R.sum(0), self.M)
        return nll, g + self.l2 * beta

    def fit(self, W, beta0=None, maxiter=500):
        b0 = np.zeros(self.d) if beta0 is None else np.asarray(beta0, float)
        if self.d == 0:
            return b0
        r = minimize(self.nll_grad, b0, args=(W,), jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter))
        return r.x

    def se(self, beta, W, max_d=150, eps=1e-5):
        if self.d == 0 or self.d > max_d:
            return np.full(self.d, np.nan)
        Hs = np.zeros((self.d, self.d))
        for i in range(self.d):
            e = np.zeros(self.d)
            e[i] = eps
            Hs[i] = (self.nll_grad(beta + e, W)[1] - self.nll_grad(beta - e, W)[1]) / (2 * eps)
        try:
            return np.sqrt(np.clip(np.diag(np.linalg.inv(0.5 * (Hs + Hs.T))), 0, None))
        except np.linalg.LinAlgError:
            return np.full(self.d, np.nan)


def count_table(s, p, a, w, S):
    """W[x, prev + 1, a] = sum of weights over real steps."""
    m = a >= 0
    W = np.zeros((S, P_CODES, A))
    np.add.at(W, (s[m], p[m] + 1, a[m]), w[m] if w is not None else 1.0)
    return W


# ---------------------------------------------------------------------------
# HMM machinery (padding only at the end of each row)
# ---------------------------------------------------------------------------

def forward_backward(logpi0, logP, e, mask):
    N, T, K = e.shape
    e = np.where(mask[..., None], e, 0.0)
    al = np.empty((N, T, K))
    al[:, 0] = logpi0 + e[:, 0]
    for t in range(1, T):
        nxt = logsumexp(al[:, t - 1, :, None] + logP[None], axis=1) + e[:, t]
        al[:, t] = np.where(mask[:, t, None], nxt, al[:, t - 1])
    ll_n = logsumexp(al[:, -1], axis=-1)
    be = np.zeros((N, T, K))
    for t in range(T - 2, -1, -1):
        nb = logsumexp(logP[None] + (e[:, t + 1] + be[:, t + 1])[:, None, :], axis=2)
        be[:, t] = np.where(mask[:, t + 1, None], nb, 0.0)
    g = np.exp(al + be - ll_n[:, None, None]) * mask[..., None]
    xi = np.zeros((K, K))
    for t in range(1, T):
        lx = al[:, t - 1, :, None] + logP[None] + (e[:, t] + be[:, t])[:, None, :] - ll_n[:, None, None]
        xi += np.sum(np.exp(lx) * mask[:, t, None, None], axis=0)
    return float(ll_n.sum()), g, xi


def forward_ll(logpi0, logP, e, mask):
    e = np.where(mask[..., None], e, 0.0)
    al = logpi0 + e[:, 0]
    for t in range(1, e.shape[1]):
        nxt = logsumexp(al[:, :, None] + logP[None], axis=1) + e[:, t]
        al = np.where(mask[:, t, None], nxt, al)
    return float(logsumexp(al, axis=-1).sum())


class HMMSSF:
    def __init__(self, K, cm: ChoiceModel, kin_cfg=None, sticky=0.9, pseudocount=1.0, seed=0, init_noise=0.5):
        self.K, self.cm, self.kin_cfg = int(K), cm, kin_cfg
        self.sticky, self.pc = float(sticky), float(pseudocount)
        self.rng = np.random.default_rng(seed)
        self.init_noise = float(init_noise)
        self.beta = np.zeros((self.K, cm.d))
        self.logpi0 = np.full(self.K, -np.log(self.K))
        off = (1 - sticky) / max(self.K - 1, 1)
        P = np.full((self.K, self.K), off) + np.eye(self.K) * (sticky - off) if self.K > 1 else np.ones((1, 1))
        self.logP = np.log(P)
        self.km = None
        self.history = []

    def action_logemit(self, s, p, a):
        lp = np.stack([self.cm.logp(b) for b in self.beta], 0)      # (K, S, P, A)
        aa = np.where(a >= 0, a, 0)
        return np.moveaxis(lp[:, s, p + 1, aa], 0, -1)              # (N, T, K)

    def emissions(self, s, p, a, kin):
        e = self.action_logemit(s, p, a)
        if self.km is not None and kin is not None:
            e = e + self.km.loglik(kin)
        return e

    def fit(self, s, p, a, kin=None, beta_init=None, max_iters=200, tol=1e-6):
        mask = a >= 0
        S = self.cm.H.shape[0]
        base = self.cm.fit(count_table(s, p, a, None, S)) if beta_init is None else beta_init
        self.beta = base[None] + (self.rng.normal(0, self.init_noise, (self.K, self.cm.d)) if self.K > 1 else 0.0)
        if self.kin_cfg is not None and kin is not None and self.K > 1:
            self.km = KinematicEmissions.from_conf(self.K, self.kin_cfg)
            self.km.init_quantiles(kin, rng=self.rng)
        prev = -np.inf
        for it in range(int(max_iters)):
            e = self.emissions(s, p, a, kin)
            ll, g, xi = forward_backward(self.logpi0, self.logP, e, mask)
            self.history.append(ll)
            if it and abs(ll - prev) <= tol * max(1.0, abs(prev)):
                break
            prev = ll
            pi = g[:, 0].sum(0) + self.pc
            self.logpi0 = np.log(pi / pi.sum())
            if self.K > 1:
                Pm = xi + self.pc + np.eye(self.K) * self.pc * self.sticky / max(1e-9, 1 - self.sticky)
                self.logP = np.log(Pm / Pm.sum(1, keepdims=True))
            for k in range(self.K):
                self.beta[k] = self.cm.fit(count_table(s, p, a, g[..., k], S), beta0=self.beta[k])
            if self.km is not None:
                self.km.m_step(g, kin)
        return self

    def loglik_total(self, s, p, a, kin=None):
        return forward_ll(self.logpi0, self.logP, self.emissions(s, p, a, kin), a >= 0)

    def action_loglik_total(self, s, p, a):
        return forward_ll(self.logpi0, self.logP, self.action_logemit(s, p, a), a >= 0)

    def decode(self, s, p, a, kin=None):
        _, g, _ = forward_backward(self.logpi0, self.logP, self.emissions(s, p, a, kin), a >= 0)
        return np.where(a >= 0, g.argmax(-1), -1)


# ---------------------------------------------------------------------------
# one fit (fold) and the CV loop
# ---------------------------------------------------------------------------

def ssf_conf(yml):
    c = dict(SSF_DEFAULTS)
    c.update(yml.get("ssf") or {})
    if c["l2"] is None:
        c["l2"] = 1e-2 if c["habitat"] == "onehot" else 1e-3
    return c


def ssf_names(yml, tag=""):
    base = os.path.join(yml["out_dir"], f'{yml["run_uid"]}_{yml["n_hidden"]}_{yml["seed"]}')
    return dict(model=base + "_ssf" + tag + ".npz", ll=base + "_ssf_LL" + tag + ".npz",
                ll_test=base + "_ssf_LL_test" + tag + ".npz", coef=base + "_ssf" + tag + "_coefficients.csv")


def fit_fold(yml, data, train_index, test_index, tag, kf_ind=None, verbose=True):
    sc = ssf_conf(yml)
    K = int(yml["n_hidden"])
    names = ssf_names(yml, tag)
    T = fold_trans_prob(yml, data, train_index)
    s, a = data["hiavi_s"], data["hiavi_a"]
    p = data.setdefault("_ssf_prev", prev_actions(data))
    tr = np.asarray(train_index)
    H, hn = habitat_table(sc, T, data, tr)
    M, mn = movement_table(sc["movement"])
    cm = ChoiceModel(H, M, sc["l2"])
    kc = kin_conf(yml) if (sc["kinematics"] and K > 1) else None
    kin = hiavi_kinematics(yml, data) if kc is not None else None
    k_tr = None if kin is None else kin[tr]
    kin_null = None if kin is None else pooled(k_tr, kc)
    base_beta = cm.fit(count_table(s[tr], p[tr], a[tr], None, T.shape[0]))
    best, best_ll = None, -np.inf
    for r in range(int(sc["restarts"]) if K > 1 else 1):
        seed = np.random.SeedSequence([int(yml["seed"]), 0 if kf_ind is None else int(kf_ind) + 1, r])
        m = HMMSSF(K, cm, kc, sc["sticky"], sc["trans_pseudocount"], seed, sc["init_noise"])
        m.fit(s[tr], p[tr], a[tr], k_tr, base_beta, sc["em_max_iters"], sc["em_tol"])
        ll = m.loglik_total(s[tr], p[tr], a[tr], k_tr)
        if verbose and K > 1:
            print(f"  restart {r}: train LL total {ll:.2f} ({len(m.history)} EM iterations)")
        if np.isfinite(ll) and ll > best_ll:
            best, best_ll = m, ll
    if best is None:
        raise RuntimeError(f"all restarts gave non-finite LL ({names['model']})")

    def fields(idx, kk):
        n = int((a[idx] >= 0).sum())
        joint = best.loglik_total(s[idx], p[idx], a[idx], kk)
        act = best.action_loglik_total(s[idx], p[idx], a[idx])
        if kk is not None and best.km is not None:
            cmp_, j, nul = comparable_ll(joint, kin_null, kk, n)
        else:
            cmp_, j, nul = joint / n, joint / n, 0.0
        return dict(LL=cmp_, LL_joint=j, LL_kin_null=nul, LL_action=act / n, n_steps=n,
                    learnt_zs=best.decode(s[idx], p[idx], a[idx], kk), seq_offset=data["hiavi_offset"],
                    **seq_meta_arrays(data, idx))

    feats = hn + mn
    se = np.stack([cm.se(b, count_table(s[tr], p[tr], a[tr], None, T.shape[0])) if K == 1 else
                   np.full(cm.d, np.nan) for b in best.beta])
    rows = [dict(state=k, feature=f, beta=best.beta[k, i], se=se[k, i]) for k in range(K) for i, f in enumerate(feats)]
    pd.DataFrame(rows).assign(variant=sc["variant"], K=K).to_csv(names["coef"], index=False)
    extra = best.km.params() if best.km is not None else {}
    np.savez(names["model"], beta=best.beta, features=np.array(feats, dtype=object), logpi0=best.logpi0,
             logP=best.logP, ll_history=np.asarray(best.history), variant=sc["variant"], habitat=sc["habitat"],
             **extra)
    tr_f = fields(tr, k_tr)
    np.savez(names["ll"], **tr_f)
    out = dict(train_ll=float(tr_f["LL"]), test_ll=np.nan)
    if test_index is not None and len(test_index):
        te = np.asarray(test_index)
        te_f = fields(te, None if kin is None else kin[te])
        np.savez(names["ll_test"], **te_f)
        out["test_ll"] = float(te_f["LL"])
    if verbose:
        print(f"SSF[{sc['variant']}] K={K} {tag or 'final'}: train LL {out['train_ll']:.4f}, test LL {out['test_ll']:.4f} "
              f"(per step{', comparable' if best.km is not None else ''}; d={cm.d})")
    return best, out


def _append_summary(yml, fold, out):
    path = os.path.join(yml["out_dir"], "ll_ssf.csv")
    row = pd.DataFrame([dict(K=int(yml["n_hidden"]), seed=int(yml["seed"]), run_uid=yml["run_uid"],
                             variant=ssf_conf(yml)["variant"], fold=fold, **out)])

    def merge(old):
        if old is None:
            return row
        keep = ~((old["run_uid"] == yml["run_uid"]) & (old["K"] == int(yml["n_hidden"]))
                 & (old["variant"].astype(str) == str(ssf_conf(yml)["variant"]))
                 & (old["seed"] == int(yml["seed"])) & (old["fold"].astype(str) == str(fold)))
        return pd.concat([old[keep], row], ignore_index=True)
    update_csv(path, merge)


def run_kfold(yml, data, folds_to_run=None):
    os.makedirs(yml["out_dir"], exist_ok=True)
    sel = None if folds_to_run is None else set(int(k) for k in as_list(folds_to_run))
    for kf, (tr, te) in enumerate(get_folds(yml, data["groups"])):
        if sel is not None and kf not in sel:
            continue
        tr, te = subsample_fold(yml, data, tr, te, kf)
        tag = "_KF_" + str(kf)
        if os.path.exists(ssf_names(yml, tag)["ll_test"]) and not yml.get("overwrite", False):
            print(f"SSF fold {kf} exists; skipping")
            continue
        _, out = fit_fold(yml, data, tr, te, tag, kf)
        _append_summary(yml, kf, out)


def main(argv=None):
    from naturenet.config_io import read_yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--n_hidden", type=int, default=None)
    ap.add_argument("--run", type=int, default=None)
    ap.add_argument("--fold", type=int, nargs="*", default=None)
    a = ap.parse_args(argv)
    yml = read_yaml(a.yaml)
    sc = yml.get("ssf") or {}
    if sc.get("n_hidden") is not None:                 # variant-level K (SSF: 1, HMM-SSF: e.g. 5)
        yml["n_hidden"] = yml["min_latent"] = yml["max_latent"] = int(sc["n_hidden"])
    if sc.get("num_runs") is not None:
        yml["num_runs"] = int(sc["num_runs"])
    yml.setdefault("min_latent", yml.get("n_hidden", 1))
    yml.setdefault("max_latent", yml.get("n_hidden", 1))
    yml.setdefault("num_runs", 1)
    data = prepare_hiavi_data(yml, load_swirl_dataset(yml, allow_variable=True))
    for conf in iter_loop_configs(yml, n_hidden=a.n_hidden, run=a.run):
        print(conf["run_uid"], "K", conf["n_hidden"], "seed", conf["seed"], "variant", ssf_conf(conf)["variant"])
        run_kfold(conf, data, a.fold)


if __name__ == "__main__":
    main()
