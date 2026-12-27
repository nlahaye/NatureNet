"""Cell-size comparison on synthetic tracks and terrain (no network)."""
import numpy as np
import pandas as pd
import pytest

from naturenet.telemetry import cell_size as cs

rasterio = pytest.importorskip("rasterio")


@pytest.fixture()
def dem(tmp_path):
    """Two 0.5 degree tiles (3 arc-seconds) that rise to the north, with 600 m wide hills."""
    from rasterio.transform import from_origin
    r = 1 / 1200
    for k, lon0 in enumerate((-116.0, -115.5)):
        yy, xx = np.mgrid[0:600, 0:600] + 0.5
        lat, lon = 50.5 - yy * r, lon0 + xx * r
        z = (lat - 50) * cs.M_PER_DEG * 0.1 + 20 * np.sin(2 * np.pi * lon * cs.M_PER_DEG * np.cos(np.deg2rad(50.25)) / 600)
        with rasterio.open(tmp_path / f"dem{k}.tif", "w", driver="GTiff", height=600, width=600, count=1, dtype="float32",
                           crs="EPSG:4326", transform=from_origin(lon0, 50.5, r, r)) as d:
            d.write(z.astype("float32"), 1)
    return {"paths": [str(tmp_path / "dem*.tif")]}


def test_step_metrics_and_gps_error():
    rng = np.random.default_rng(0)
    n = 40000
    x0, y0, a = rng.uniform(0, 1e5, n), rng.uniform(0, 1e5, n), rng.uniform(0, 2 * np.pi, n)
    t = cs.step_metrics(x0, y0, x0 + 300 * np.cos(a), y0 + 300 * np.sin(a), [100, 300, 3000], 8.0, 5, rng).set_index("cell_m")
    assert np.allclose(t[["stay", "one_cell", "multi_cell"]].sum(axis=1), 1)
    assert t["multi_cell"].is_monotonic_decreasing and t["stay"].is_monotonic_increasing and t["false_move"].is_monotonic_decreasing
    assert t.loc[100, "multi_cell"] > 0.95 and t.loc[3000, "stay"] > 0.8 and t["action_bits"].max() < np.log2(9)
    rest = np.hypot(*rng.normal(0, 8 * np.sqrt(2), (2, 20000)))
    assert abs(cs.rest_sigma(np.r_[rest, rng.uniform(150, 3000, 5000)]) - 8) < 1


def test_terrain_values_across_tiles_and_missing(dem):
    lat, lon = np.array([50.25, 50.25, 50.30, 55.0]), np.array([-115.7, -115.5001, -115.4, -100.0])
    t = cs.terrain_at(lat, lon, [0, 600], dem)
    plane = (lat[:3] - 50) * cs.M_PER_DEG * 0.1
    assert np.all(np.abs(t[0][:3, 0] - plane) < 30) and np.all(np.abs(t[600][:3, 0] - plane) < 35)
    assert np.all(t[600][:3, 2] < 0)                       # rises to the north = faces south
    assert np.isnan(t[0][3]).all() and np.isnan(t[600][3]).all()


def test_no_terrain_is_a_warning(tmp_path, capsys):
    rng = np.random.default_rng(1)
    rows = [dict(uid=u, timestamp=d, latitude=50.2 + a, longitude=-115.6 + b) for u in ("a", "b") for d, a, b in
            zip(pd.date_range("2010-01-01", periods=60, freq="4h"), *rng.normal(0, .005, (2, 60)).cumsum(1))]
    pd.DataFrame(rows).to_csv(tmp_path / "m.csv", index=False)
    cfg = dict(out_dir=str(tmp_path / "o"), crs="EPSG:3979", cells_m=[250, 1000], n_offsets=2, n_alt=3,
               dem=dict(paths=[str(tmp_path / "none*.tif")]))
    cs.run_dataset(dict(id="x", movement_csv=str(tmp_path / "m.csv"), step_h=4, max_dt_h=4.8, gps_sigma_m=8), cfg)
    assert "WARNING" in capsys.readouterr().out
    assert (tmp_path / "o" / "x_steps.csv").exists() and not (tmp_path / "o" / "x_terrain.csv").exists()


def test_fine_terrain_features(dem):
    from naturenet.models.ssf.choice_features import fine_terrain
    tab = pd.DataFrame(dict(stratum_id=[0, 0, 1, 1], latitude=[50.2, 50.3, 50.1, 50.25], longitude=-115.6,
                            lat_start=[50.2, 50.2, 50.1, 50.1], lon_start=-115.6))
    out, info = fine_terrain(tab, dict(dem=dem, cells_m=[0, 250]))
    assert info["cells_m"] == [30, 250] and info["missing_share"] == 0
    assert np.allclose(out["climb_t30"], np.abs(out["latitude"] - out["lat_start"]) * cs.M_PER_DEG * 0.1 / 1000, atol=0.02)
    assert {"elevation_t250", "slope_t250", "north_t250", "tpi_t250"} <= set(out)


def test_terrain_summaries_per_scene_cell(tmp_path):
    """One cell is half flat, half a 30 degree slope that falls north; its neighbours are flat, or fall gently south."""
    from types import SimpleNamespace
    from rasterio.transform import from_origin
    from naturenet.models.ssf.choice_features import cell_terrain
    r, k = 1 / 3600, 9                                                         # 0.0025 degree cells of 9 x 9 pixels
    dy = r * cs.M_PER_DEG
    z = np.full((10 * k, 10 * k), 500.0)
    rows = np.arange(10 * k)[:, None]
    z[:, 4 * k:4 * k + 5] = (2000 - rows * -dy * np.tan(np.deg2rad(30)))       # height grows with the row = falls to the north
    z[:, 7 * k:8 * k] = 2000 - rows * dy * np.tan(np.deg2rad(10))
    with rasterio.open(tmp_path / "d.tif", "w", driver="GTiff", height=10 * k, width=10 * k, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(-116, 50.5, r, r)) as d:
        d.write(z.astype("float32"), 1)
    dem, grid = {"paths": [str(tmp_path / "d.tif")]}, dict(lon_min=-116.0, lat_max=50.5, res=0.0025)
    v = cs.terrain_in_cells([5, 5, 5, 5], [1, 4, 7, 900], grid, dem)
    assert np.allclose(v[0], 0, atol=1e-3) and np.isnan(v[3]).all()
    assert v[1, 1] >= 5 / 9 and 0.3 < v[1, 2] < 0.7 and v[1, 3] > 1000         # steep part plus the step beside it
    assert v[2, 2] == 0 and abs(v[2, 3] - 8 * dy * np.tan(np.deg2rad(10))) < 0.5
    # the same cells in another order and in other blocks give the same values
    w = cs.terrain_in_cells([5, 5, 5], [7, 4, 1], grid, dem, block_cells=2)
    assert np.allclose(w[::-1], v[:3], atol=1e-3)
    st = SimpleNamespace(lon_min=-116.0, lat_max=50.5, res=0.0025, nx=10, ny=10)
    st.rowcol = lambda la, lo: (np.floor((50.5 - la) / .0025).astype(int), np.floor((lo + 116) / .0025).astype(int),
                                (lo > -116) & (lo < -115.975) & (la < 50.5) & (la > 50.475))
    tab = pd.DataFrame(dict(latitude=[50.5 - .0025 * 5.2, 50.5 - .0025 * 5.8, 49.0], longitude=[-116 + .0025 * 4.1, -116 + .0025 * 4.9, -116.5]))
    out, info = cell_terrain(tab, st, dict(dem=dem, summary=dict(steep_deg=20)))
    c = ["sub_slope", "sub_steep", "sub_north", "sub_relief"]
    assert np.allclose(out.loc[0, c].astype(float), v[1], atol=1e-3) and np.allclose(out.loc[0, c].astype(float), out.loc[1, c].astype(float))
    assert out.loc[2, c].isna().all() and info["cells"] == 1
