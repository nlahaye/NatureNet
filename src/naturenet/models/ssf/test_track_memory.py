"""Memory split by age (plan 23) on made-up tracks and scenes with known answers."""
import json

import numpy as np
import pandas as pd
import pytest

from naturenet.models.ssf import track_memory as tm

RES, LAT_MAX, LON_MIN, N = 0.01, 54.2, -117.0, 40
DATES = [d for y in (2004, 2005, 2006) for d in pd.date_range(f"{y}-01-01", f"{y}-03-31", freq="8D")]


def lat_of(r):
    return LAT_MAX - (r + 0.5) * RES


def lon_of(c):
    return LON_MIN + (c + 0.5) * RES


@pytest.fixture
def setup(tmp_path):
    import zarr
    idx = []
    for j, d in enumerate(DATES):
        cols = np.mgrid[0:N, 0:N][1].astype(np.float32)
        a = np.stack([cols, np.full((N, N), {2004: 1.0, 2005: 100.0, 2006: 5.0}[d.year], np.float32)])      # elevation, ndvi
        p = str(tmp_path / f"s{j}.zarr")
        zarr.save_array(p, a)
        idx.append(dict(date=d.strftime("%Y-%m-%d"), path=p, complete=True))
    pd.DataFrame(idx).to_csv(tmp_path / "scenes.csv", index=False)
    json.dump(dict(channels=["elevation", "ndvi"], static_channels=["elevation"], fill_value=-9999.0,
                   grid=dict(lon_bounds=[LON_MIN, LON_MIN + N * RES], lat_bounds=[LAT_MAX - N * RES, LAT_MAX], res_deg=RES, shape=[N, N])),
              open(tmp_path / "meta.json", "w"))
    f = []

    def at(u, days, r, c):
        f.extend(dict(uid=u, timestamp=t, latitude=lat_of(r), longitude=lon_of(c)) for t in days)
    at("c1", pd.date_range("2004-03-01", periods=5, freq="8h", tz="UTC"), 5, 30)           # last year, same season: cell (5, 30)
    at("c1", pd.date_range("2004-08-01", periods=5, freq="8h", tz="UTC"), 30, 5)           # last year, summer: cell (30, 5)
    at("c1", pd.date_range("2005-01-05", "2005-02-10", freq="8h", tz="UTC"), 20, 10)       # this winter: at column 10
    for d in ("2005-02-12", "2005-02-15", "2005-02-18"):                                    # three visits to (20, 25)
        at("c1", pd.date_range(d, periods=2, freq="8h", tz="UTC"), 20, 25)
        at("c1", pd.date_range(pd.Timestamp(d) + pd.Timedelta(days=1), periods=5, freq="8h", tz="UTC"), 20, 12)
    at("c1", pd.date_range("2005-02-25", "2005-03-01", freq="8h", tz="UTC"), 20, 20)
    at("c2", pd.date_range("2004-03-05", periods=5, freq="8h", tz="UTC"), 10, 20)          # another animal, last year
    at("c2", pd.date_range("2005-02-01", periods=5, freq="8h", tz="UTC"), 20, 21)          # this year: does not count
    pd.DataFrame(f).to_csv(tmp_path / "tracks.csv", index=False)
    cells = [(20, 20), (20, 20), (5, 30), (30, 5), (10, 20), (20, 25), (20, 10)]
    rec = [dict(stratum_id=s, alt_id=a, row=r, col=c, time_start=pd.Timestamp(t, tz="UTC"), lat_start=lat_of(20), lon_start=lon_of(20), uid=u, seq_id=s)
           for s, (u, t) in enumerate([("c1", "2005-03-01 12:00"), ("c2", "2004-03-05 08:00")]) for a, (r, c) in enumerate(cells)]
    d = tmp_path / "canada_caribou_c250k400_rings_reward"
    d.mkdir()
    pd.DataFrame(rec).to_parquet(d / "choices.parquet")
    json.dump(dict(choices=str(d / "choices.parquet")), open(d / "canada_caribou_issf_manifest.json", "w"))
    return dict(manifests=[str(d / "canada_caribou_issf_manifest.json"), str(tmp_path / "none.json")],
                environment=dict(scene_index_csv=str(tmp_path / "scenes.csv"), env_meta_json=str(tmp_path / "meta.json"), max_age_days=32),
                memory=dict(tracks=dict(canada_caribou=str(tmp_path / "tracks.csv")),
                            conditions=dict(columns=["elevation", "fog"], half_life_h=8, month_days=30, max_gap_days=3, min_history_days=30),
                            average_year=dict(columns=["ndvi", "elevation"]))), d


def test_places_and_conditions_have_the_known_values(setup, capsys):
    cfg, d = setup
    tm.run(cfg)
    out = capsys.readouterr().out
    assert "fog" in out and "no choice table" in out
    t = pd.read_parquet(d / "layers_memory.parquet")
    a, b = (t[t["stratum_id"] == s].set_index("alt_id") for s in (0, 1))
    near = np.log(0.1)
    assert np.isclose(a.loc[2, "tm_yr_n"], np.log1p(5)) and np.isclose(a.loc[2, "tm_yr_d"], near, atol=1e-3) and a.loc[3, "tm_yr_n"] == 0
    assert np.isclose(a.loc[3, "tm_off_n"], np.log1p(5)) and a.loc[2, "tm_off_n"] == 0
    assert np.isclose(a.loc[4, "tm_oth_n"], np.log1p(2), atol=0.5) and a.loc[4, "tm_oth_n"] > 0 and a.loc[1, "tm_oth_n"] == 0
    assert a.loc[6, "tm_rec_n"] > 1 and a.loc[1, "tm_rec_n"] == 0                          # the last week is left to persistence
    assert (a[["tm_has_yr", "tm_has_site", "tm_has_month"]] == 1).all().all()
    # sites: (20, 25) and (20, 12) were visited three times; nearest site of cell (20, 25) is itself, moved copies are 11 km off
    assert a.loc[5, "tm_site_d"] < -0.5 and a.loc[5, "tm_xsite_d"] > 2 and np.isclose(a["tm_since"].iloc[0], a["tm_since"].iloc[-1])
    # a month before (30 January) it was at column 10; elevation = column
    assert np.isclose(a.loc[6, "mo_elevation"], 0, atol=1e-3) and np.isclose(a.loc[1, "mo_elevation"], -100, rtol=1e-3)
    assert a.loc[6, "mi_elevation"] > a.loc[5, "mi_elevation"]
    # the average year leaves this year (100) out: the mean of 1 and 5; elevation does not change and is left out
    assert np.allclose(a["ay_ndvi"], 3) and "ay_elevation" not in t
    # the first fixes of c2: nothing to remember, zeros and no flags, never missing
    assert (b[["tm_yr_n", "tm_yr_d", "tm_off_d", "tm_oth_d", "tm_rec_n", "tm_site_d", "tm_has_yr", "tm_has_month"]] == 0).all().all()
    s = json.load(open(d / "layers_memory.json"))
    assert s["steps_with"]["tm_has_yr"]["share_of_steps"] == 0.5 and s["steps_with"]["tm_has_yr"]["animals"] == 1
    tm.run(cfg)
    assert "kept" in capsys.readouterr().out


def test_nothing_from_after_the_step_is_used(setup):
    cfg, d = setup
    tm.run(cfg)
    a = pd.read_parquet(d / "layers_memory.parquet")
    p = cfg["memory"]["tracks"]["canada_caribou"]
    x = pd.read_csv(p)
    late = pd.DataFrame([dict(uid=u, timestamp=t, latitude=lat_of(20), longitude=lon_of(20)) for u in ("c1", "c2")
                         for t in pd.date_range("2005-03-02", periods=40, freq="8h", tz="UTC").astype(str)])
    pd.concat([x, late]).to_csv(p, index=False)
    tm.run(cfg, force=True)
    b = pd.read_parquet(d / "layers_memory.parquet")
    # the step of c1 is on 2005-03-01: later fixes change nothing but the common origin of the km (far below a cell)
    assert np.allclose(a.to_numpy(float), b.to_numpy(float), atol=2e-2, equal_nan=True)


def test_dates_around_the_year():
    assert tm.apart(3, 363) < 6 and np.isclose(tm.apart(100, 130), 30)
    t = pd.DatetimeIndex(["2004-02-29 10:00", "2004-06-01"])
    assert list(pd.DatetimeIndex(tm.shift_year(t, 2005)).strftime("%m-%d")) == ["02-28", "06-01"]
