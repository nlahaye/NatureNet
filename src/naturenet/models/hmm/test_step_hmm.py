"""Step HMM: parameter recovery on simulated 2-state tracks, held-out CV, missing-input warnings."""
import json
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("jax")

from naturenet.models.hmm import step_hmm  # noqa: E402
from naturenet.telemetry.schema import write_manifest  # noqa: E402


def simulate(n_animals=12, n_tracks=2, T=300, seed=0, beta=1.5):
    rng = np.random.default_rng(seed)
    mu, sd, kap = np.array([80.0, 900.0]), np.array([70.0, 600.0]), np.array([0.2, 2.0])
    rows = []
    for a in range(n_animals):
        for b in range(n_tracks):
            x = rng.normal(size=T)            # covariate raising encamped -> exploratory switching
            s = 0
            t0 = pd.Timestamp("2019-07-01") + pd.Timedelta(days=60 * b)
            for t in range(T):
                if t:
                    lo = (-2.0 + beta * x[t - 1]) if s == 0 else -1.0
                    p_switch = 1 / (1 + np.exp(-lo))
                    s = 1 - s if rng.random() < p_switch else s
                k, th = (mu[s] / sd[s]) ** 2, sd[s] ** 2 / mu[s]
                step = 0.0 if (s == 0 and rng.random() < 0.02) else rng.gamma(k, th)
                ang = rng.vonmises(0.0, kap[s]) if t else np.nan
                rows.append(dict(dataset_id="sim", species="sim", uid=f"A{a}", track_id=f"A{a}_{b}",
                                 timestamp=t0 + pd.Timedelta(hours=4 * t), step_m=step, angle=ang,
                                 season="Summer", study_area="NE", hour=(4 * t) % 24, daytime=float((4 * t) % 24 < 16),
                                 X=x[t]))
    return pd.DataFrame(rows)


def _cfg(tmp_path, df, **kw):
    p = tmp_path / "sim_steps.parquet"
    df.to_parquet(p, index=False)
    write_manifest(str(tmp_path / "sim_steps_manifest.json"),
                   dict(dataset_id="sim", steps=str(p),
                        capabilities=dict(step_metrics=True, ordered_trajectories=True, timestamps=True)))
    cfg = dict(steps_manifest=str(tmp_path / "{dataset}_steps_manifest.json"),
               subsets=dict(sim_smr=dict(dataset="sim", season="Summer", trans=["X"], step_covs=[], zeromass="auto")),
               models=["iid", "null", "covariates"], n_states=2, n_folds=3, seed=0, restarts=0, max_iter=300,
               out_dir=str(tmp_path / "out" / "{subset}"))
    cfg.update(kw)
    return cfg


def test_recovers_states_and_covariate_effect(tmp_path):
    df = simulate()
    s = step_hmm.run(_cfg(tmp_path, df), "sim_smr")
    fit = json.load(open(tmp_path / "out" / "sim_smr" / "fit_covariates.json"))
    m = fit["estimates"]["fitted_step_mean_m_at_intercept"]
    assert 50 < m[0] < 120 and 700 < m[1] < 1100
    b = fit["estimates"]["trans_logit"]["0->1"]["X"]["est"]
    assert 1.0 < b < 2.0                      # true 1.5 (X is already ~N(0,1); standardisation barely moves it)
    assert fit["zeromass"] is True
    mods = s["models"]
    assert mods["null"]["heldout_ll_per_step"] > mods["iid"]["heldout_ll_per_step"]
    assert mods["covariates"]["heldout_gain_vs_null"] > 0
    # second call reuses the outputs
    assert step_hmm.run(_cfg(tmp_path, df), "sim_smr") == json.load(open(tmp_path / "out" / "sim_smr" / "summary.json"))


def test_missing_manifest_and_covariates_warn(tmp_path, capsys):
    cfg = _cfg(tmp_path, simulate(n_animals=3, T=60))
    cfg["steps_manifest"] = str(tmp_path / "nope_{dataset}.json")
    assert step_hmm.run(cfg, "sim_smr") is None
    assert "step manifest not found" in capsys.readouterr().out
    cfg = _cfg(tmp_path, simulate(n_animals=3, T=60), n_folds=0, models=["covariates"])
    cfg["subsets"]["sim_smr"]["trans"] = ["X", "NOT_THERE"]
    s = step_hmm.run(cfg, "sim_smr")
    assert "NOT_THERE" in capsys.readouterr().out and s["models"]["covariates"]["heldout_ll_per_step"] is None


def test_empty_covariate_dropped_with_warning(tmp_path, capsys):
    df = simulate(n_animals=4, n_tracks=1, T=80)
    df["ndvi"] = np.nan
    cfg = _cfg(tmp_path, df, models=["covariates"], n_folds=1, max_iter=30)
    cfg["subsets"]["sim_smr"]["trans"] = ["X", "ndvi"]
    s = step_hmm.run(cfg, "sim_smr")
    fit = json.load(open(tmp_path / "out" / "sim_smr" / "fit_covariates.json"))
    assert fit["trans"] == ["(Intercept)", "X"] and s["covariate_missing_share"] == {"X": 0.0, "ndvi": 1.0}
    assert "missing at every fix" in capsys.readouterr().out
