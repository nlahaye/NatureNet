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
