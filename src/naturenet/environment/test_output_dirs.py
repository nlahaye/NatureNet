"""Movement preprocessing creates its output folders (fresh run_uid -> no FileNotFoundError on *_dfs.pkl)."""
import os
import pickle

import pandas as pd

from naturenet.environment.grid_utils import split_movement_streams, split_pre_split_streams


def _track(uid="a1", n=6):
    t = pd.date_range("2020-01-01", periods=n, freq="2h", tz="UTC")
    return pd.DataFrame({"uid": uid, "timestamp": t.astype(str), "longitude": -115.0 + 0.01 * pd.RangeIndex(n),
                         "latitude": 52.0})


def test_split_creates_missing_out_dir(tmp_path):
    out = tmp_path / "naturenet" / "wolves_2h"
    dfs = split_movement_streams(_track(), str(out), "wolves_2h", max_gap_days=0.25, max_len=None)
    assert (out / "wolves_2h_dfs.pkl").exists() and (out / "wolves_2h_dfs_params.json").exists()
    with open(out / "wolves_2h_dfs.pkl", "rb") as f:
        assert set(pickle.load(f)) == set(dfs) == {"a1"}


def test_pre_split_creates_missing_out_dir(tmp_path):
    out = tmp_path / "new" / "dir"
    split_pre_split_streams([_track()], ["a1"], str(out), "r", max_gap_days=0.25, max_len=None)
    assert os.path.exists(out / "r_dfs.pkl")
