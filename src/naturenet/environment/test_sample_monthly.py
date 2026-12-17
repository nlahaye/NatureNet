"""sample_monthly: synthetic monthly grid + augmented tracks (no network)."""
import os

import numpy as np
import pandas as pd
import pytest

xr = pytest.importorskip("xarray")
from naturenet.environment import sample_monthly as sm  # noqa: E402


def _product(path):
    lat = 49.0 - 0.25 * np.arange(77)
    lon = -135.0 + 0.25 * np.arange(81)
    a = np.full((2, 77, 81), 0.2)
    a[1, :, :40] = 0.8                                # 2015-09: high west of 125 W
    a[:, :, -4:] = np.nan
    xr.Dataset({"fitmean": (("time", "lat", "lon"), a), "sdfit": (("time", "lat", "lon"), a / 10)},
               coords=dict(time=pd.to_datetime(["2015-08-01", "2015-09-01"]), lat=lat, lon=lon)).to_netcdf(path)


def test_sample_monthly(tmp_path):
    _product(tmp_path / "p.nc")
    rows = []
    for rep in range(3):
        for ts, la, lo in [("2015-08-10", 35.0, -121.0), ("2015-09-02", 35.0, -126.0), ("2015-09-03", 35.0, -115.1),
                           ("2015-10-01", 35.0, -121.0), ("2015-09-05", 20.0, -110.0)]:
            rows.append(dict(uid="825" if rep == 0 else f"825__aug{rep}", source_group=825 if rep == 0 else "('825',)",
                             augmentation_id=rep,
                             timestamp=f"{ts} 00:00:00+00:00", latitude=la + 0.01 * rep, longitude=lo))
    pd.DataFrame(rows).to_csv(tmp_path / "t.csv", index=False)
    cfg = dict(tracks=[{"path": str(tmp_path / "t.csv"), "label": "x"}, {"path": str(tmp_path / "none.csv")}],
               product=str(tmp_path / "p.nc"), variables=["fitmean", "sdfit"], out_prefix=str(tmp_path / "o" / "ww"),
               animal_prefix="year", trained_years=[1994, 2008])
    assert sm.run(cfg) == 0
    fx = pd.read_parquet(tmp_path / "o" / "ww_fixes.parquet")
    f0 = fx[fx.replica == 0].set_index("timestamp").sort_index()
    assert list(f0.status) == ["ok", "ok", "nan", "off_grid", "no_month"]
    assert f0.fitmean.iloc[0] == pytest.approx(0.2) and f0.fitmean.iloc[1] == pytest.approx(0.8)
    s = pd.read_csv(tmp_path / "o" / "ww_summary.csv").set_index("month")
    assert s.loc["2015-09", "animal"] == "2015_825" and s.loc["2015-09", "n_replicas"] == 3
    assert s.loc["2015-09", "fitmean_ratio"] > 1
    m = pd.read_csv(tmp_path / "o" / "ww_months.csv")
    assert not m.in_sample.any()
    before = os.path.getmtime(tmp_path / "o" / "ww_summary.csv")
    assert sm.run(cfg) == 0                           # up to date -> skipped
    assert os.path.getmtime(tmp_path / "o" / "ww_summary.csv") == before
    os.utime(tmp_path / "t.csv", (before + 10, before + 10))   # newer tracks -> rerun
    assert sm.run(cfg) == 0
    assert os.path.getmtime(tmp_path / "o" / "ww_summary.csv") > before
