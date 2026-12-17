"""
Tests for the step filter, mask_segments, derive_yaml and compare_reward_projection (synthetic data, CPU, seconds).
    python -m pytest naturenet/drivers/test_migration_sensitivity.py -q
"""
import json
import os
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from naturenet.drivers.step_filter import filter_report, fix_mask, keep_steps

UNION = {"name": "union", "drop_if_any": [{"months": [11, 12]}, {"lat_max": 32.0}]}


def _series():
    ts = pd.to_datetime(["2015-10-30", "2015-10-31", "2015-11-01", "2015-11-02", "2015-09-01", "2015-09-02",
                         "2015-09-03"])
    return pd.DataFrame(dict(uid=["a"] * 4 + ["b"] * 3, segment=[0] * 7, seg_pos=[0, 1, 2, 3, 0, 1, 2],
                             timestamp=ts, month=ts.month, latitude=[35, 35, 35, 35, 33, 31.5, 33],
                             longitude=[-120] * 7, latent=[0, 1, 0, 1, 0, 1, 0]))


def test_fix_mask_rules():
    s = _series()
    assert fix_mask(s, UNION).tolist() == [True, True, False, False, True, False, True]
    assert fix_mask(s, None).all()
    band = {"drop_if_any": [{"lat_min": 31.0, "lat_max": 34.0, "months": [9]}]}
    assert fix_mask(s, band).tolist() == [True] * 4 + [False] * 3
    keep = {"keep_if_any": [{"uids": ["b"]}], "drop_if_any": [{"lat_max": 32}]}
    assert fix_mask(s, keep).tolist() == [False] * 4 + [True, False, True]
    dr = {"drop_if_any": [{"date_ranges": [["2015-10-31", "2015-11-01"]]}]}
    assert fix_mask(s, dr).tolist() == [True, False, False, True, True, True, True]
    with pytest.raises(ValueError):
        fix_mask(s, {"drop_if_any": [{"month": [1]}]})


def test_keep_steps_drops_steps_into_removed_fixes():
    s = _series()
    # a: pos1 -> pos2 enters November (dropped); b: pos0 -> pos1 enters 31.5 N (dropped), pos2 is last (kept)
    assert keep_steps(s, UNION).tolist() == [True, False, False, False, False, False, True]
    rep = filter_report(s, s[keep_steps(s, UNION)], "union")
    assert rep["rows_after"].iloc[0] == 2 and rep["animals_after"].iloc[0] == 2


def _write_run(tmp):
    """Two animals (+ one augmented copy), one segment each, run YAML with positions auto."""
    rng = np.random.default_rng(0)
    dfs, uid = {}, "RUN"
    for key, lat0 in (("2015_1", 36.0), ("2015_2", 30.0)):
        n = 30
        t = pd.date_range("2015-10-17", periods=n, freq="1D", tz="UTC")
        dfs[key] = [pd.DataFrame(dict(timestamp=t, latitude=np.linspace(lat0, lat0 - 1, n), longitude=-120.0))]
    with open(os.path.join(tmp, uid + "_dfs.pkl"), "wb") as f:
        pickle.dump(dfs, f)
    for key in ("2015_1", "2015_1__aug0", "2015_2"):
        st = [rng.integers(0, 5, 30).astype(np.int64)]
        ac = [rng.integers(0, 9, 29).astype(np.int64)]
        pickle.dump(st, open(os.path.join(tmp, f"{uid}_{key}_states_abstract_env.pkl"), "wb"))
        pickle.dump(ac, open(os.path.join(tmp, f"{uid}_{key}_actions.pkl"), "wb"))
    yml = dict(actions=os.path.join(tmp, f"{uid}_*_actions.pkl"), positions="auto", df_dir=tmp, df_run_uid=uid,
               min_seq_len=10, seq_len=60, segment_policy="variable", out_dir=tmp)
    folds = [[f"{uid}_2015_1"], [f"{uid}_2015_2"]]
    json.dump(folds, open(os.path.join(tmp, "folds_2_seed0.json"), "w"))
    return yml


def test_mask_segments(tmp_path):
    from naturenet.environment.mask_segments import mask_run, subset_folds
    from naturenet.models.irl.swirl_data import build_dataset, load_segments
    tmp = str(tmp_path)
    yml = _write_run(tmp)
    out = os.path.join(tmp, "masked")
    rep = mask_run(yml, UNION, out)
    r = rep.set_index("file")
    # animal 1: Oct 17 .. Nov 15 at 36 N -> 15 Oct fixes kept, 15 Nov fixes masked; animal 2 is south of 32 N
    assert r.loc["RUN_2015_1_states_abstract_env.pkl", "masked"] == 15
    assert r.loc["RUN_2015_1__aug0_states_abstract_env.pkl", "masked"] == 15
    assert r.loc["RUN_2015_2_states_abstract_env.pkl", "sequences_after"] == 0
    y2 = dict(yml, actions=os.path.join(out, "RUN_*_actions.pkl"))
    segs = load_segments(y2)
    X = build_dataset(segs, 60, "variable", min_seq_len=10, verbose=False, return_meta=True)
    meta = X[-1]
    assert all(m["length"] == 15 and m["start"] == 0 for m in meta)
    subset_folds(rep, os.path.join(tmp, "folds_2_seed0.json"), os.path.join(tmp, "f2", "folds_2_seed0.json"))
    assert json.load(open(os.path.join(tmp, "f2", "folds_2_seed0.json"))) == [["RUN_2015_1"], []]


def test_derive_yaml(tmp_path):
    base = tmp_path / "b.yaml"
    base.write_text("a: 1\nr:\n  out_dir: null\ntools:\n  - {label: x, series_dir: /old/x}\n")
    filt = tmp_path / "f.yaml"
    yaml.safe_dump({"union": UNION}, open(filt, "w"))
    out = tmp_path / "o.yaml"
    subprocess.run([sys.executable, "-m", "naturenet.drivers.derive_yaml", "-i", str(base), "-o", str(out),
                    "--set", "r.out_dir=/new/", "--set", "tools.0.series_dir=/new/x", "--set", "act=/d/R_*_a.pkl",
                    "--set-file", f"r.step_filter={filt}:union", "--delete", "a"], check=True)
    d = yaml.safe_load(open(out))
    assert d["r"]["out_dir"] == "/new/" and d["tools"][0]["series_dir"] == "/new/x" and "a" not in d
    assert d["r"]["step_filter"] == UNION and d["act"] == "/d/R_*_a.pkl"


def _coefs(seed, flip=False, perm=None):
    rng = np.random.default_rng(seed)
    v = ["dist_200m_isobath_km", "depth_m", "strat_0_100m", "sst", "chl", "ssh"]
    base = np.array([[1.0, -0.8, 0.6, 0.1, -0.2, 0.05], [-1.0, 0.7, 0.5, 0.3, 0.1, -0.1],
                     [0.9, -0.9, 0.7, -0.2, 0.2, 0.0], [0.8, -0.6, 0.8, 0.0, -0.1, 0.2]])
    rows = []
    for k in range(4):
        kk = perm[k] if perm else k
        for j, n in enumerate(v):
            c = base[k, j] * (-1 if flip else 1) + rng.normal(0, 0.02)
            rows.append(dict(mode=kk, variable=n, coef=c, ci_low=c - 0.1, ci_high=c + 0.1,
                             ci_excludes_0=abs(c) > 0.1, spearman=0, alpha=1, cv_r2=0.3, n_states=50))
    return pd.DataFrame(rows)


def _series_dir(d, perm):
    os.makedirs(d, exist_ok=True)
    z = np.repeat(np.arange(4), 25)
    pd.DataFrame(dict(uid="a", segment=0, seg_pos=np.arange(100), latent=[perm[k] for k in z])).to_csv(
        os.path.join(d, "a_time_series_pd.csv"), index=False)


def test_compare(tmp_path):
    from naturenet.drivers.compare_reward_projection import compare
    ref, alt, bad = (tmp_path / n for n in ("ref", "alt", "bad"))
    for d in (ref, alt, bad):
        d.mkdir()
    _coefs(0).to_csv(ref / "reward_projection_coefficients.csv", index=False)
    perm = {0: 2, 1: 0, 2: 3, 3: 1}
    _coefs(1, perm=perm).to_csv(alt / "reward_projection_coefficients.csv", index=False)
    _coefs(2, flip=True).to_csv(bad / "reward_projection_coefficients.csv", index=False)
    _series_dir(str(tmp_path / "sr"), {k: k for k in range(4)})
    _series_dir(str(tmp_path / "sa"), perm)
    s = compare(str(ref), str(alt), str(tmp_path / "o"), "perm", ref_series=str(tmp_path / "sr"),
                alt_series=str(tmp_path / "sa"))
    mm = pd.read_csv(tmp_path / "o" / "mode_match_perm.csv")
    assert dict(zip(mm["ref_mode"], mm["alt_mode"])) == perm
    assert s.iloc[-1]["verdict"] == "robust"
    s2 = compare(str(ref), str(bad), str(tmp_path / "o"), "flip")
    assert s2.iloc[-1]["verdict"] == "not robust"
    assert os.path.exists(tmp_path / "o" / "sensitivity_coefficients_perm.png")


def test_projection_filter(tmp_path):
    from naturenet.models.irl.reward_env_projection import apply_step_filter
    s = _series().assign(env=[1, 2, 3, 4, 1, 2, 3])
    out = apply_step_filter({"a": s[s.uid == "a"], "b": s[s.uid == "b"]}, UNION, str(tmp_path), 5)
    assert len(out["a"]) == 2 and len(out["b"]) == 2
    rep = pd.read_csv(tmp_path / "step_filter_report.csv")
    assert rep["rows_before"].iloc[0] == 7 and rep["rows_after"].iloc[0] == 4


def test_design_filter():
    from naturenet.drivers.habitat_tests import Design
    s = _series().rename(columns={"uid": "animal", "segment": "seg", "seg_pos": "pos"})
    s["tpos"] = s["pos"] + 1
    s = s[s.groupby("animal")["pos"].transform("max") > s["pos"]].reset_index(drop=True)
    d = Design.__new__(Design)
    raw = _series()
    d.dfs = {a: [g[["timestamp", "latitude", "longitude"]].reset_index(drop=True)] for a, g in raw.groupby("uid")}
    d.steps = s
    d.apply_step_filter(UNION)
    # a: 0->1 kept, 1->2 enters Nov, 2->3 Nov; b: 0->1 enters 31.5 N, 1->2 starts there
    assert d.steps[["animal", "pos"]].values.tolist() == [["a", 0]]
    assert d.animals.tolist() == ["a"]
