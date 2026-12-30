"""Continuous views of the environment and decision context (plan 22) on made-up scenes with known answers."""
import json

import numpy as np
import pandas as pd
import pytest

from naturenet.models.ssf import step_views as sv

RES, LAT_MAX, LON_MIN, N = 0.01, 54.2, -117.0, 20
DATES = list(pd.date_range("2005-01-01", "2005-03-01", freq="8D")) + list(pd.date_range("2006-01-01", "2006-03-01", freq="8D"))


def lat_of(r):
    return LAT_MAX - (r + 0.5) * RES


def lon_of(c):
    return LON_MIN + (c + 0.5) * RES


@pytest.fixture
def setup(tmp_path):
    import zarr
    rows, cols = np.mgrid[0:N, 0:N].astype(np.float32)
    idx = []
    for j, d in enumerate(DATES):
        a = np.stack([1000 - 10 * rows,                                   # elevation: higher to the north, static
                      j + 0.1 * cols + (100 if d.year == 2006 else 0),    # ndvi: higher to the east; another year differs
                      np.full((N, N), 50.0 - j, np.float32)])             # snow: melting from scene to scene
        p = str(tmp_path / f"s{j}.zarr")
        zarr.save_array(p, a.astype(np.float32))
        idx.append(dict(date=d.strftime("%Y-%m-%d"), path=p, complete=True))
    pd.DataFrame(idx).to_csv(tmp_path / "scenes.csv", index=False)
    meta = dict(channels=["elevation", "ndvi", "snow"], static_channels=["elevation"], fill_value=-9999.0,
                grid=dict(lon_bounds=[LON_MIN, LON_MIN + N * RES], lat_bounds=[LAT_MAX - N * RES, LAT_MAX], res_deg=RES, shape=[N, N]))
    json.dump(meta, open(tmp_path / "meta.json", "w"))
    # two steps of one run from cell (10, 10): stay, 5 cells north, 5 cells east; the second step 8 h later
    rec = []
    for s, t in enumerate(["2005-01-20 12:00", "2005-01-20 20:00"]):
        for a, (r, c) in enumerate([(10, 10), (10, 10), (5, 10), (10, 15)]):
            rec.append(dict(stratum_id=s, alt_id=a, row=r, col=c, time_start=pd.Timestamp(t, tz="UTC"), lat_start=lat_of(10), lon_start=lon_of(10),
                            uid="c1", seq_id=0))
    d = tmp_path / "canada_caribou_c250k400_rings_reward"
    d.mkdir()
    pd.DataFrame(rec).to_parquet(d / "choices.parquet")
    json.dump(dict(choices=str(d / "choices.parquet")), open(d / "canada_caribou_issf_manifest.json", "w"))
    pd.DataFrame(dict(uid=["c1"], year=[2005], status=["migrant"], spring_departure=[10.0], spring_arrival=[30.0],
                      autumn_departure=[250.0], autumn_arrival=[270.0])).to_parquet(tmp_path / "seg.parquet")
    cfg = dict(manifests=[str(d / "canada_caribou_issf_manifest.json"), str(tmp_path / "none" / "m.json")],
               environment=dict(scene_index_csv=str(tmp_path / "scenes.csv"), env_meta_json=str(tmp_path / "meta.json"), max_age_days=32),
               views=dict(columns=["elevation", "ndvi", "fog"], path_points=5, memory=dict(columns=["ndvi"], half_life_h=8),
                          wrong_year=dict(columns=["ndvi", "elevation"], years=1), trend=dict(columns=["snow"], lag_days=16), harmonics=[2],
                          migration=dict(segments=dict(canada_caribou=str(tmp_path / "seg.parquet")), scale_days=10)))
    return cfg, d


def test_views_have_the_known_values(setup, capsys):
    cfg, d = setup
    sv.run(cfg)
    out = capsys.readouterr().out
    assert "fog" in out and "elevation] do not change" in out.replace("['elevation']", "elevation]") and "no choice table" in out
    v = pd.read_parquet(d / "layers_views.parquet")
    km = RES * sv.KM
    a = v[v["stratum_id"] == 0].set_index("alt_id")
    # uphill: elevation rises 10 per cell to the north, ndvi 0.1 per cell to the east; staying = 0
    assert np.isclose(a.loc[2, "up_elevation"], 10 / km, rtol=1e-3) and abs(a.loc[3, "up_elevation"]) < 1e-3 and a.loc[1, "up_elevation"] == 0
    assert np.isclose(a.loc[3, "up_ndvi"], 0.1 / (km * np.cos(np.deg2rad(lat_of(10)))), rtol=1e-2) and abs(a.loc[2, "up_ndvi"]) < 1e-4
    assert np.allclose(a["fr_elevation"], 10 / km, rtol=1e-3)
    # path: mean of the 5 cells passed to the east (scene 2: 2005-01-17); staying = the value in the cell
    j = 2
    assert np.isclose(a.loc[3, "pa_ndvi"], j + 0.1 * np.mean([11, 12, 13, 14, 15]), atol=1e-4) and np.isclose(a.loc[1, "pa_ndvi"], j + 1.0)
    assert np.isclose(a.loc[2, "pa_elevation"], 1000 - 10 * np.mean([9, 8, 7, 6, 5]))
    # wrong year: the same date one year later (scene 2 of 2006, after the 8 scenes of 2005)
    n05 = sum(x.year == 2005 for x in DATES)
    assert np.isclose(a.loc[3, "wy_ndvi"], 100 + n05 + j + 1.5, atol=1e-4) and "wy_elevation" not in v
    # memory: the start of step 1 (ndvi j + 1) and that of step 0 (same) -> m = j + 1
    b = v[v["stratum_id"] == 1].set_index("alt_id")
    assert np.isclose(b.loc[3, "mf_ndvi"], -(0.5) ** 2, atol=1e-4) and np.isclose(b.loc[1, "mf_ndvi"], 0)
    # context: the same for every cell of a step
    doy = (pd.Timestamp("2005-01-20").day_of_year - 1 + 0.5) / 365.25
    assert np.allclose(a["sm_s2"], np.sin(4 * np.pi * doy), atol=1e-5)
    assert np.allclose(a["pk_snow_d"], (50 - 2) - (50 - 0))                 # scene 2 now, scene 0 16 days before
    assert np.allclose(a["mg_spring"], np.tanh((20 - 20) / 10)) and np.allclose(a["mg_autumn"], np.tanh((20 - 260) / 10))
    assert (a["mg_migrant"] == 1).all()
    info = json.load(open(d / "layers_views.json"))
    assert info["n_steps"] == 2 and "retrospective" in info["future_information"]


def test_memory_resets_with_a_new_run_and_halves(setup):
    cfg, d = setup
    t = pd.DataFrame(dict(stratum_id=[0, 1, 2], alt_id=0, uid="a", seq_id=[0, 0, 1],
                          time_start=pd.to_datetime(["2005-01-01 00:00", "2005-01-01 08:00", "2005-01-01 16:00"])))
    m = sv.memory_means(t, dict(x=np.array([0.0, 2.0, 5.0], np.float32)), 8.0)["x"]
    assert np.allclose(m, [0, (2 + 0.5 * 0) / 1.5, 5])


def test_kept_unless_forced_and_no_segments(setup, capsys):
    cfg, d = setup
    sv.run(cfg)
    sv.run(cfg)
    assert "views done; kept" in capsys.readouterr().out
    cfg["views"]["migration"]["segments"]["canada_caribou"] = "/nowhere.parquet"
    sv.run(cfg, force=True)
    assert "no migration segments" in capsys.readouterr().out
    assert pd.read_parquet(d / "layers_views.parquet")["mg_spring"].isna().all()
