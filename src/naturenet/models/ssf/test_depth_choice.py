import numpy as np
import pandas as pd

from naturenet.models.ssf import depth_choice as dc


def test_profile_interpolates_and_stops_at_the_deepest_value():
    V = [[10., 8., 4., 2.], [10., 8., np.nan, np.nan], [10., 8., 4., 2.], [np.nan] * 4, [5., np.nan, np.nan, np.nan]]
    v = dc.profile_at([0, 100, 200, 400], V, [150, 300, 900, 50, 50])
    assert np.allclose(v[:3], [6, 8, 2]) and np.isnan(v[3]) and v[4] == 5


def test_migrating_prey_changes_layer_between_day_and_night():
    b = {"mnkc_hmlmeso": np.ones(4)}                      # lower mesopelagic by day, surface by night
    v = dc.prey_density(b, np.full(4, 80.), np.array([500., 500., 50., 1200.]), np.array([False, True, True, False]))
    assert np.allclose(v, [1 / (840 - 360), 0, 1 / 120, 0])


def test_recent_dives_end_before_the_step():
    d = pd.DataFrame(dict(uid="a", dive_start=pd.date_range("2010-01-01", periods=10, freq="D"),
                          max_depth_m=np.arange(10.), night=False))
    s = pd.DataFrame(dict(uid=["a", "b"], time_start=pd.to_datetime(["2010-01-06"] * 2)))
    out = dc.recent(d, s, 3, lambda x, n: x.tolist())
    assert out == [[2., 3., 4.], None]


def test_raw_gps_with_separate_day_and_time(tmp_path):
    import netCDF4
    from naturenet.telemetry.marine_sources import read_nes_netcdf
    p = str(tmp_path / "2010001_TrackTDR_RawCurated.nc")
    with netCDF4.Dataset(p, "w") as ds:
        g = ds.createGroup("RAW_GPS")
        g.createDimension("a", 3)
        g.createDimension("g", 2)
        for n, dim, v in (("DATE", "a", ["02/01/2010", "02/02/2010", ""]), ("TIME", "g", ["12:30:00", "01:00:30"])):
            x = g.createVariable(n, str, (dim,))
            for i, s in enumerate(v):
                x[i] = s
        for n, v in (("LAT", [37.1, 37.2]), ("LON", [-122.3, -122.4])):
            g.createVariable(n, "f8", ("g",))[:] = v
    d = read_nes_netcdf(p, "RAW_GPS")
    assert d["timestamp"].tolist() == [pd.Timestamp("2010-02-01 12:30"), pd.Timestamp("2010-02-02 01:00:30")]
