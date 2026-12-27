"""Cell-size comparison on synthetic steps, seafloor and scenes (no network)."""
import json

import numpy as np
import pandas as pd
import pytest

from naturenet.models.ssf import cell_features as cf


def test_steps_and_error(tmp_path):
    rng = np.random.default_rng(0)
    la, lo, a = rng.uniform(30, 50, 20000), rng.uniform(-160, -130, 20000), rng.uniform(0, 2 * np.pi, 20000)
    t = cf.step_metrics(la, lo, la + .25 * np.sin(a), lo + .25 * np.cos(a), [.05, .25, 5.0], 5, rng)
    assert np.allclose(t[["stay", "one_cell", "multi_cell"]].sum(axis=1), 1)
    assert t["multi_cell"][0] > .95 and t["stay"][2] > .9 and t["multi_cell"][1] == 0
    d = pd.DataFrame(dict(uid="a", timestamp=np.arange(20000), latitude=la, longitude=lo))
    j = d.assign(uid="a__aug3", latitude=la + rng.normal(0, .05, 20000), longitude=lo + rng.normal(0, .05, 20000))
    pd.concat([d, j]).to_csv(tmp_path / "a.csv", index=False)
    e = cf.error_metrics(tmp_path / "a.csv", [.25, 1.0], 5, rng)
    assert e["wrong_cell"][0] > 3 * e["wrong_cell"][1] > 0
    d.to_csv(tmp_path / "b.csv", index=False)
    assert cf.error_metrics(tmp_path / "b.csv", [.25], 5, rng) is None


def test_block_mean_ignores_missing_and_pads():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    a[0, 0] = np.nan
    m = cf.block_mean(a, 2)
    assert m.shape == (2, 2) and m[0, 0] == pytest.approx((1 + 4 + 5) / 3) and m[1, 1] == 10.5


def test_seafloor_cells(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    n = 60                                                         # two tiles, 1 arc-minute, deeper to the west
    for k, left in enumerate((-140, -135)):
        lon = left + (np.arange(5 * n) + .5) / n
        z = np.tile(-1000 - 100 * (-130 - lon), (5 * n, 1)).astype("float32")
        z[:n] = 50                                                 # northernmost degree is land
        with rasterio.open(tmp_path / f"z{k}.tif", "w", driver="GTiff", height=5 * n, width=5 * n, count=1, dtype="float32",
                           crs="EPSG:4326", transform=from_origin(left, 45, 1 / n, 1 / n)) as d:
            d.write(z, 1)
    lat, lon = np.array([42.2, 42.2, 44.5]), np.array([-137.3, -134.9, -137.3])
    o = cf.seafloor_at(lat, lon, [0.0, .25, 1.0], [str(tmp_path / "z*.tif")])
    assert np.allclose(10 ** o["log10_depth__c0"][:2], 1000 + 100 * (-130 - lon[:2]), atol=2)
    assert np.allclose(10 ** o["log10_depth__c1000"][:2], [1750, 1450], atol=1)
    assert np.isnan(o["log10_depth__c250"][2]) and np.all(o["slope_deg__c250"][:2] > 0)
    assert cf.seafloor_at(lat, lon, [.25], [str(tmp_path / "none*.tif")]) == {}
    with rasterio.open(tmp_path / "z0.tif") as d:                  # tile edges off the 5 degree blocks
        z = d.read(1)[2 * n:, n:]
    with rasterio.open(tmp_path / "part.tif", "w", driver="GTiff", height=3 * n, width=4 * n, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(-139, 43, 1 / n, 1 / n)) as d:
        d.write(z, 1)
    p = cf.seafloor_at(lat, lon, [.25], [str(tmp_path / "part.tif")])["log10_depth__c250"]
    assert p[0] == pytest.approx(o["log10_depth__c250"][0]) and np.isnan(p[1:]).all()


def test_scene_cells_match_scene_stack(tmp_path):
    zarr = pytest.importorskip("zarr")
    rng = np.random.default_rng(1)
    a = rng.normal(size=(2, 8, 12)).astype("float32")
    a[1, 0, 0] = -999
    idx = []
    for t in range(2):
        p = str(tmp_path / f"s{t}.zarr")
        z = zarr.open_array(p, mode="w", shape=a.shape, chunks=a.shape, dtype="f4")
        z[...] = a + t * (a != -999)
        idx.append(dict(t=t, date=f"2010-01-0{t + 1}", path=p, complete=True))
    pd.DataFrame(idx).to_csv(tmp_path / "i.csv", index=False)
    meta = dict(channels=["sst", "adt"], fill_value=-999, grid=dict(lon_bounds=[-140, -137], lat_bounds=[40, 42], res_deg=.25, shape=[8, 12]))
    (tmp_path / "m.json").write_text(json.dumps(meta))
    sc = dict(scene_index_csv=str(tmp_path / "i.csv"), env_meta_json=str(tmp_path / "m.json"), max_age_days=1, channels=["sst", "adt"],
              square=["sst"])
    lat, lon = np.array([41.9, 40.6, 10.0]), np.array([-139.9, -137.1, -139.0])
    times = pd.to_datetime(["2010-01-01 05:00", "2010-01-02 05:00", "2010-01-01 00:00"]).to_numpy()
    o = cf.scenes_at(lat, lon, times, [1 / 12, .25, 1.0], sc, workers=2)
    assert "sst__c83" not in o and np.isnan(o["sst__c250"][2])
    assert o["sst__c250"][0] == a[0, 0, 0] and o["sst__c250"][1] == pytest.approx(a[0, 5, 11] + 1)
    assert o["sst__c1000"][0] == pytest.approx(a[0, :4, :4].mean(), abs=1e-5) and np.isnan(o["adt__c250"][0])
    assert o["sst_sq__c250"][0] == pytest.approx(a[0, 0, 0] ** 2)
