"""
Conditional logit (McFadden) for step-selection / choice data, numpy + scipy only.

    u_ij = x_ij . beta + offset_ij,     P(j | stratum i) = softmax_j(u_ij)

``offset`` is ``-log_q`` for importance-sampled iSSF alternatives (so beta estimates selection, not the proposal),
or 0 when every alternative is equally likely a priori. L2 penalty ``l2 * |beta|^2 / 2`` (not on the offset).
Standard errors come from the inverse of the exact penalised Hessian (the Fisher information of the clogit).
"""
from __future__ import annotations

import dataclasses

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


@dataclasses.dataclass
class ClogitFit:
    features: list
    beta: np.ndarray
    se: np.ndarray
    loglik: float
    n_strata: int
    converged: bool
    l2: float

    def to_dict(self):
        return dict(features=list(self.features), beta=self.beta.tolist(), se=self.se.tolist(),
                    loglik=self.loglik, n_strata=self.n_strata, converged=self.converged, l2=self.l2)

    @classmethod
    def from_dict(cls, d):
        return cls(d["features"], np.asarray(d["beta"]), np.asarray(d["se"]), d["loglik"], d["n_strata"],
                   d["converged"], d["l2"])


def _prep(df, features, offset_col=None):
    df = df.sort_values(["stratum_id", "alt_id"], kind="stable")
    X = df[list(features)].to_numpy(np.float64) if features else np.zeros((len(df), 0))
    off = (-df[offset_col].to_numpy(np.float64)) if offset_col and offset_col in df else np.zeros(len(df))
    y = df["chosen"].to_numpy(np.float64)
    codes, starts = np.unique(df["stratum_id"].to_numpy(), return_index=True)
    starts = np.sort(starts)
    seg = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(df)]))
    return X, off, y, starts, seg


def _seg_logsumexp(u, starts, seg):
    m = np.maximum.reduceat(u, starts)
    s = np.add.reduceat(np.exp(u - m[seg]), starts)
    return m + np.log(s)


def _nll_grad(beta, X, off, y, starts, seg, l2):
    u = X @ beta + off
    lse = _seg_logsumexp(u, starts, seg)
    p = np.exp(u - lse[seg])
    nll = -(np.sum(y * u) - np.sum(lse)) + 0.5 * l2 * beta @ beta
    g = -(X.T @ (y - p)) + l2 * beta
    return nll, g


def _hessian(beta, X, off, starts, seg, l2):
    u = X @ beta + off
    p = np.exp(u - _seg_logsumexp(u, starts, seg)[seg])
    Ex = np.add.reduceat(p[:, None] * X, starts, axis=0)            # (S, d)
    H = (X * p[:, None]).T @ X - Ex.T @ Ex
    return H + l2 * np.eye(len(beta))


def fit(df, features, l2=1e-3, offset_col=None, maxiter=500):
    X, off, y, starts, seg = _prep(df, features, offset_col)
    beta0 = np.zeros(X.shape[1])
    if X.shape[1] == 0:
        nll, _ = _nll_grad(beta0, X, off, y, starts, seg, l2)
        return ClogitFit([], beta0, beta0, -float(nll), len(starts), True, l2)
    b, H, conv = _newton(beta0, X, off, y, starts, seg, l2)
    if not conv:
        r = minimize(_nll_grad, b, args=(X, off, y, starts, seg, l2), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=maxiter))
        b, H, conv = _newton(r.x, X, off, y, starts, seg, l2)
    try:
        se = np.sqrt(np.clip(np.diag(np.linalg.inv(H)), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(len(b), np.nan)
    nll_unpen = _nll_grad(b, X, off, y, starts, seg, l2)[0] - 0.5 * l2 * b @ b
    return ClogitFit(list(features), b, se, -float(nll_unpen), len(starts), conv, l2)


def _newton(b, X, off, y, starts, seg, l2, maxiter=30, tol=1e-3):
    """Newton's method with step halving (the penalised problem is convex): few, cheap iterations, also with nearly
    collinear features, where L-BFGS alone is slow. Converged when the predicted remaining gain (half the squared
    Newton decrement) is below ``tol`` log-likelihood units."""
    f, g = _nll_grad(b, X, off, y, starts, seg, l2)
    H = _hessian(b, X, off, starts, seg, l2)
    for _ in range(maxiter):
        step = np.linalg.lstsq(H, g, rcond=None)[0]
        dec = float(g @ step)
        if dec / 2 < tol:
            return b, H, True
        a = 1.0
        while a > 1e-6:
            f1, g1 = _nll_grad(b - a * step, X, off, y, starts, seg, l2)
            if np.isfinite(f1) and f1 <= f - 1e-4 * a * dec:
                break
            a /= 2
        else:
            return b, H, False
        b, f, g = b - a * step, f1, g1
        H = _hessian(b, X, off, starts, seg, l2)
    return b, H, False


def predict_logp(df, fit_: ClogitFit, offset_col=None):
    """Per-row log P(alternative | stratum), aligned with ``df`` sorted by (stratum_id, alt_id)."""
    d = df.sort_values(["stratum_id", "alt_id"], kind="stable")
    X, off, _, starts, seg = _prep(d, fit_.features, offset_col)
    u = X @ fit_.beta + off
    return d.assign(logp=u - _seg_logsumexp(u, starts, seg)[seg])


def score(df, fit_: ClogitFit, offset_col=None):
    """Per-stratum log score and rank (1 = chosen alternative had the highest probability)."""
    d = predict_logp(df, fit_, offset_col)
    d["rank"] = d.groupby("stratum_id")["logp"].rank(ascending=False, method="average")
    ch = d[d["chosen"] == 1]
    n_alt = d.groupby("stratum_id").size()
    out = ch[["stratum_id", "logp", "rank"]].copy()
    out["n_alt"] = n_alt.loc[out["stratum_id"]].to_numpy()
    for c in ("uid", "group_id"):
        if c in ch:
            out[c] = ch[c].to_numpy()
    return out.reset_index(drop=True)
