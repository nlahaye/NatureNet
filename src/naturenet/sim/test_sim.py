"""naturenet.sim: solver parity with SWIRL, lattice semantics, mode model, synthetic end-to-end run_sim."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from naturenet.environment.grid_utils import compute_actions
from naturenet.sim import evaluate as ev
from naturenet.sim import run_sim, synthetic
from naturenet.sim.bundle import load_bundle, load_swirl_bundle, save_bundle
from naturenet.sim.lattice import STEP, build_lattice, majority_coarsen
from naturenet.sim.modes import ModeModel
from naturenet.sim.policies import PlannedLatticePolicy
from naturenet.sim.rollout import simulate
from naturenet.sim.solver import soft_vi_dense, soft_vi_lattice


def test_step_table_matches_compute_actions():
    for a in range(9):
        dr, dc = STEP[a]
        assert compute_actions([5, 5 + dr], [5, 5 + dc])[0] == a


def test_solver_matches_naturenet_jax():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from naturenet.models.irl.swirl_training import jax_soft_find_policy_temp
    rng = np.random.default_rng(0)
    S, A = 7, 9
    T = rng.random((S, A, S))
    T /= T.sum(-1, keepdims=True)
    r = rng.normal(size=S)
    for temp in (0.01, 0.5, 1.0):
        v, Q, pi = soft_vi_dense(T, r, temp)
        vj, Qj, pij = jax_soft_find_policy_temp(jax.numpy.asarray(T), jax.numpy.asarray(r[:, None] * np.ones((1, A))),
                                                0.95, temp)
        assert np.allclose(pi, np.asarray(pij), atol=1e-6)
        assert np.allclose(v, np.asarray(vj), rtol=1e-6, atol=1e-6)


def test_lattice_solver_equals_dense():
    sm = np.arange(12).reshape(3, 4) % 3
    lat = build_lattice(sm, -116, 52, 0.01)
    T = np.zeros((lat.n_cells, 9, lat.n_cells))
    T[np.arange(lat.n_cells)[:, None], np.arange(9)[None], lat.nbr] = 1
    r = np.random.default_rng(1).normal(size=lat.n_cells)
    assert np.allclose(soft_vi_lattice(lat.nbr, r, 0.3)[2], soft_vi_dense(T, r, 0.3)[2])


def test_barriers_and_coarsen():
    sm = np.zeros((4, 4), np.int64)
    sm[:, 2] = -1                           # invalid column = barrier
    lat = build_lattice(sm, 0, 4, 1.0)
    c = 1 * 4 + 1                           # row 1, col 1
    assert lat.nbr[c, 4] == c               # east blocked
    assert lat.nbr[c, 8] == c - 1           # west free
    assert lat.blocked_moves()[0, 1]        # NW off-grid at the corner
    assert majority_coarsen(np.array([[1, 1], [2, -1]]), 2)[0, 0] == 1


def test_mode_model_matches_comp_log_transP():
    jax = pytest.importorskip("jax")
    from naturenet.models.irl.swirl_training import comp_log_transP
    tr = synthetic.truth(S=5, K=2)
    mm = ModeModel(tr["logpi0"], tr["log_Ps"], tr["Rs"])
    states = np.array([0, 3, 4, 1])
    oh = np.eye(5)[states][:, None, :]
    ref = np.asarray(comp_log_transP(jax.numpy.asarray(tr["log_Ps"]), tuple(map(jax.numpy.asarray, tr["Rs"])),
                                     jax.numpy.asarray(oh)))
    assert np.allclose(mm.log_trans(states[:-1]), ref, atol=1e-6)


def test_planned_policy_climbs_reward():
    sm = np.tile(np.arange(10), (10, 1))     # state = column index
    lat = build_lattice(sm, 0, 10, 1.0)
    R = np.linspace(-1, 1, 10)[None, None, :]
    pol = PlannedLatticePolicy(lat, R, np.array([0.05]))
    ro = simulate(lat, pol, np.full(5, 5 * 10 + 1), 20, n_reps=4)
    assert (lat.state[ro.cells[:, -1]] >= 8).mean() > 0.9


def test_bundle_roundtrip_and_train_T(tmp_path):
    out = synthetic.make(str(tmp_path / "s"), n_animals=6, n_steps=40)
    b = load_swirl_bundle(out["s1"], states_glob=str(tmp_path / "s" / "synth_*_states_abstract_env.pkl"),
                          actions_glob=str(tmp_path / "s" / "synth_*_actions.pkl"), train_groups=["synth_a00", "synth_a01"])
    assert b["meta"]["n_train_animals"] == 2 and not b["meta"]["test_leakage"]
    T = b["T"].todense()
    assert np.allclose(T.sum(-1), 1)
    p = save_bundle(str(tmp_path / "b.npz"), b)
    b2 = load_bundle(p)
    assert np.allclose(b2["reward"], b["reward"]) and b2["meta"]["n_train_animals"] == 2


def test_run_sim_end_to_end(tmp_path):
    d = str(tmp_path / "s")
    synthetic.make(d, n_animals=12, n_steps=60)
    folds = [[f"synth_a{i:02d}" for i in range(0, 12, 3)], [f"synth_a{i:02d}" for i in range(12) if i % 3]]
    json.dump(folds, open(os.path.join(d, "folds_2_seed0.json"), "w"))
    g = json.load(open(os.path.join(d, "grid.json")))
    cfg = dict(experiment=dict(name="synth"), run_mode="scenario_compare",
               bundle=dict(s1_npz=os.path.join(d, "synth_2_0_naturenet_iter2_S1_temp_2_KF_0.npz"),
                           states_glob=os.path.join(d, "synth_*_states_abstract_env.pkl"),
                           actions_glob=os.path.join(d, "synth_*_actions.pkl")),
               lattice=dict(state_map=os.path.join(d, "state_map.npy"), grid=g, coarsen=1),
               tracks=dict(movement_csv=os.path.join(d, "synth_movement.csv"),
                           folds_json=os.path.join(d, "folds_2_seed0.json"), fold=0, df_run_uid="synth"),
               policies=["persistence_rw", "swirl_abstract", "swirl_planned"],
               sim=dict(n_reps=20, horizons=[1, 6, 12], stride=12, seed=0, max_cells=2),
               scenarios=[dict(name="fence", kind="barrier", line=dict(lon=g["lon_min"] + 20.5 * g["res_deg"])),
                          dict(name="swap", kind="relabel", mapping={0: 5, 5: 0})],
               bootstrap=dict(n=100), out_dir=str(tmp_path / "out"))
    cfg["run_mode"] = "solve_and_rollout"
    meta = run_sim.run(cfg)
    assert meta["held_out"] and meta["n_test_animals"] == 4 and not meta["bundle"]["test_leakage"]
    summ = pd.read_csv(tmp_path / "out" / "summary.csv")
    es = summ[(summ.h == 12) & (summ.metric == "energy_km")].set_index("policy")["mean"]
    # the oracle reward, planned on the true lattice, forecasts better (proper score) than the null walk
    assert es["swirl_planned"] < es["persistence_rw"]
    assert set(pd.read_csv(tmp_path / "out" / "pooled_all.csv")["policy"]) == {"persistence_rw", "swirl_abstract",
                                                                                "swirl_planned"}
    assert os.path.exists(tmp_path / "out" / "paired_vs_persistence_rw.csv")
    mt = os.path.getmtime(tmp_path / "out" / "sims_swirl_planned.npz")
    run_sim.run(cfg)                                     # resumable: sims reused
    assert os.path.getmtime(tmp_path / "out" / "sims_swirl_planned.npz") == mt
    cfg["run_mode"] = "scenario_compare"
    cfg["policies"] = ["swirl_planned"]
    cfg["out_dir"] = str(tmp_path / "scen")
    run_sim.run(cfg)
    eff = pd.read_csv(tmp_path / "scen" / "scenario_effects.csv")
    assert set(eff["interpretation"]) == {"dynamics_only", "conditional_sensitivity"}
    assert (eff.loc[eff.scenario == "swap", "cluster_shift_js"] > 0).all()


def test_evaluate_perfect_forecast():
    sm = np.zeros((10, 10), np.int64)
    lat = build_lattice(sm, 0, 10, 1.0)
    obs = np.array([[55, 56, 57]])
    meta = pd.DataFrame(dict(uid=["a"], group=["a"], t0=[0]))
    from naturenet.sim.rollout import Rollouts
    ro = Rollouts(np.tile(obs, (10, 1)), np.zeros((10, 3), int), np.full((10, 2), 4), np.zeros((10, 2), bool),
                  np.zeros(10, int))
    per, pooled = ev.evaluate(lat, ro, obs, meta, horizons=(1, 2), n_states=1)
    assert np.allclose(per["endpoint_km"], 0) and np.allclose(per["energy_km"], 0)
    assert np.allclose(pooled["occupancy_js"], 0, atol=1e-9)
