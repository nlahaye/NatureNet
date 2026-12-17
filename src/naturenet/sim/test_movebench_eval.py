"""MoveBench secondary evaluation: protocol (no leakage), folds, previous actions, comparison table."""
import json
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("movebench")

from naturenet.sim import movebench_eval as M  # noqa: E402
from naturenet.sim.lattice import Lattice  # noqa: E402

STUDY = "toy_study"


def _fake_release(root):
    sd = os.path.join(root, "releases", "1.0.0", "studies", STUDY)
    os.makedirs(sd)
    t0 = pd.Timestamp("2010-01-01")
    rows = []
    pid = 0
    for ind, sets in [("A", ["train"] * 6 + ["test-temporal"] * 4), ("B", ["test-individual"] * 10),
                      ("C", ["train"] * 10)]:
        for i, s in enumerate(sets):
            rows.append({"timestamp": t0 + pd.Timedelta(hours=2 * i), "location-long": -116.0 + 0.01 * i,
                         "location-lat": 51.0, "individual-local-identifier": ind, "set": s, "point_id": pid})
            pid += 1
    pd.DataFrame(rows).to_csv(os.path.join(sd, "trajectories.csv"), index=False)
    pd.DataFrame([dict(run_key="k1", study_id=STUDY, timescale="12h", method="baseline_randomwalk",
                       covariate_set="none", split_key="test_individual", energy_score=10.0),
                  dict(run_key="k1", study_id=STUDY, timescale="12h", method="baseline_randomwalk",
                       covariate_set="none", split_key="test_individual", energy_score=10.0),
                  dict(run_key="k1", study_id=STUDY, timescale="12h", method="baseline_randomwalk",
                       covariate_set="none", split_key="test_temporal", energy_score=12.0),
                  dict(run_key="k2", study_id="other", timescale="12h", method="x", covariate_set="none",
                       split_key="test_individual", energy_score=1.0)]).to_csv(
        os.path.join(root, "releases", "1.0.0", "baseline_scores.csv"), index=False)
    return pd.DataFrame(rows)


def _cfg(tmp):
    return dict(movebench=dict(data_root=str(tmp / "mb"), release="1.0.0", study_id=STUDY),
                tracks=dict(movement_csv=str(tmp / "ours.csv"), out_csv=str(tmp / "ours_mb.csv"), step_h=2,
                            exclude_packmates=True, df_run_uid="w_mb", actions_glob=str(tmp / "acts" / "*_actions.pkl"),
                            folds_dir=str(tmp / "folds")),
                out_dir=str(tmp / "out"))


def _ours(mb, tmp):
    o = pd.DataFrame(dict(uid=mb["individual-local-identifier"], timestamp=mb["timestamp"],
                          latitude=mb["location-lat"], longitude=mb["location-long"]))
    o["group_id"] = o["uid"].map({"A": "p1", "B": "p2", "C": "p3"})
    pa = o[o.uid == "A"].assign(uid="PA")          # non-MoveBench packmate of a temporal-test animal
    pb = o[o.uid == "B"].assign(uid="PB")          # non-MoveBench packmate of a test individual
    ex = o[o.uid == "C"].assign(uid="EX", group_id="p9")   # unrelated extra animal
    o = pd.concat([o, pa, pb, ex], ignore_index=True)
    o.to_csv(tmp / "ours.csv", index=False)
    return o


def test_protocol_and_folds(tmp_path):
    mb = _fake_release(str(tmp_path / "mb"))
    _ours(mb, tmp_path)
    cfg = _cfg(tmp_path)
    p = M.build_protocol(cfg)
    assert p["fold0_uids"] == ["B", "PB"]
    assert set(p["temporal_cutoffs"]) == {"A", "PA"}
    out = pd.read_csv(cfg["tracks"]["out_csv"], parse_dates=["timestamp"])
    cut = pd.Timestamp(p["temporal_cutoffs"]["A"])
    assert not ((out.uid.isin(["A", "PA"])) & (out.timestamp >= cut)).any()
    assert (out.uid == "C").sum() == 10 and (out.uid == "EX").sum() == 10
    assert p["n_extra_train_animals"] == 2          # PA, EX (PB is held out)
    ov = pd.read_csv(tmp_path / "out" / "overlap.csv")
    assert (ov["frac_fixes_matched"] == 1.0).all()
    os.makedirs(tmp_path / "acts")
    for u in out.uid.unique():
        if u != "PB":                                # PB lost in preprocessing -> warning, still written
            open(tmp_path / "acts" / f"w_mb_{u}_actions.pkl", "w").close()
    f = M.build_folds(cfg)
    assert f[0] == ["w_mb_B"] and "w_mb_A" in f[1] and "w_mb_B" not in f[1]
    assert json.load(open(tmp_path / "folds" / "folds_2_seed0.json")) == f


def test_previous_actions():
    lat = Lattice(-117.0, 52.0, 0.01, 200, 200, np.zeros(40000, np.int64), np.zeros(40000, bool))
    mb = pd.DataFrame({"point_id": [0, 1, 2, 3], "individual-local-identifier": ["A", "A", "A", "B"],
                       "timestamp": pd.to_datetime(["2010-01-01 00:00", "2010-01-01 02:00", "2010-01-02 00:00",
                                                    "2010-01-02 02:00"]),
                       "location-lat": [51.5, 51.5, 51.5, 51.5], "location-long": [-116.5, -116.48, -116.5, -116.4]})
    st = pd.DataFrame({"point_id_start": [0, 1, 2, 3]})
    a = M.previous_actions(lat, st, mb, 2.0)
    assert a[0] == -1                  # no previous fix
    assert a[1] >= 0                   # eastward move
    assert a[2] == -1 and a[3] == -1   # gap too long / other animal


def test_compare_dedup_and_rank(tmp_path):
    _fake_release(str(tmp_path / "mb"))
    ours = pd.DataFrame([dict(study_id=STUDY, timescale="12h", split_key="test_individual",
                              method="naturenet_persistence_rw", energy_score=9.0)])
    c = M.compare(ours, dict(data_root=str(tmp_path / "mb"), release="1.0.0", study_id=STUDY))
    assert len(c) == 2                 # duplicate baseline row dropped; other split / study excluded
    assert c.iloc[0]["method"] == "naturenet_persistence_rw" and c.iloc[0]["rank"] == 1
    b = M._best(c)["12h__test_individual"]
    assert b["vs_movebench_randomwalk_m"] == pytest.approx(-1.0)
