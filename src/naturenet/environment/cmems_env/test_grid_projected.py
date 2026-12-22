"""Projected rasters about as coarse as the grid."""
import numpy as np


def test_aggregate_raster_coarse_projected(tmp_path):
    """A projected raster about as coarse as the grid goes through a WarpedVRT, which refuses boundless reads."""
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds
    from naturenet.environment.cmems_env.grid import Grid, aggregate_raster
    grid = Grid(-118.5, -118.3, 48.0, 48.2, 0.0025)
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", "EPSG:5070", -118.5, 48.0, -118.3, 48.2)
    p = str(tmp_path / "r.tif")
    w, h = int((x1 - x0) / 250) + 40, int((y1 - y0) / 250) + 40
    with rasterio.open(p, "w", driver="GTiff", height=h, width=w, count=1, dtype="float32", crs="EPSG:5070",
                       transform=from_origin(x0 - 5000, y1 + 5000, 250, 250)) as d:
        d.write(np.full((h, w), 3.0, np.float32), 1)
    v = aggregate_raster(p, grid)["mean"]
    assert v.shape == grid.shape and np.allclose(v, 3.0)


def test_aggregate_raster_coarse_count(tmp_path):
    """Interpolated (coarse) rasters report count > 0 where valid; an all-NaN count emptied NDVI and snow at 250 m."""
    import rasterio
    from rasterio.transform import from_origin
    from naturenet.environment.cmems_env.grid import Grid, aggregate_raster
    grid = Grid(-118.5, -118.3, 48.0, 48.2, 0.0025)
    for r in (1 / 480, 1 / 240):                       # AppEEARS MOD13Q1 and MOD10A1 pixel sizes
        n = int(0.24 / r)
        a = np.full((n, n), 7.0, np.float32)
        a[: n // 2] = -1
        p = str(tmp_path / "c.tif")
        with rasterio.open(p, "w", driver="GTiff", height=n, width=n, count=1, dtype="float32", crs="EPSG:4326",
                           nodata=-1, transform=from_origin(-118.52, 48.22, r, r)) as d:
            d.write(a, 1)
        s = aggregate_raster(p, grid, stats=("sum", "count"))
        ok = s["count"] > 0
        assert 0.45 < ok.mean() < 0.55 and np.allclose(s["sum"][ok] / s["count"][ok], 7.0)
        assert not np.isfinite(s["sum"][~ok]).any()
