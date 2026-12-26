"""fix_coverage counts fixes from years without scenes."""
import json

import numpy as np
import pandas as pd
import pytest

from naturenet.environment.fix_coverage import fix_coverage

zarr = pytest.importorskip("zarr")


def test_years_without_scenes_are_counted(tmp_path, capsys):
    p = str(tmp_path / "s.zarr")
    zarr.save_array(p, np.ones((1, 8, 8), "f4"))
    pd.DataFrame(dict(t=[0, 1], date=["2005-01-05", "2007-01-05"], path=[p, p], complete=[False, True])).to_csv(
        tmp_path / "x_scene_index.csv", index=False)
    (tmp_path / "x_env_meta.json").write_text(json.dumps(dict(
        channels=["a"], fill_value=-9.0, grid=dict(lon_bounds=[0, 8], lat_bounds=[0, 8], res_deg=1, shape=[8, 8]))))
    pd.DataFrame(dict(timestamp=["2005-01-05", "2005-02-05", "2007-01-05", "2007-01-05"], latitude=4.5,
                      longitude=4.5)).to_csv(tmp_path / "tr.csv", index=False)
    t = fix_coverage(str(tmp_path), "x", dict(seal=str(tmp_path / "tr.csv")), pad=1, max_days=1).set_index("month")
    assert t.loc[1, ["n_fixes", "n_all"]].tolist() == [2, 3] and t.loc[2, ["n_fixes", "n_all"]].tolist() == [0, 1]
    assert t.loc[1, "state_possible"] == 1 and "2005 (100% of 2)" in capsys.readouterr().out
