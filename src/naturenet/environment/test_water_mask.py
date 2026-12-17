"""water_mask: GEBCO-style tiles -> uint8 water mask readable by WaterMask (synthetic; no network)."""
import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

from naturenet.environment import water_mask  # noqa: E402


def _tile(path, x0, y1, elev):
    with rasterio.open(path, "w", driver="GTiff", height=elev.shape[0], width=elev.shape[1], count=1, dtype="int16",
                       crs="EPSG:4326", transform=from_origin(x0, y1, 0.01, 0.01), nodata=-32768) as d:
        d.write(elev.astype(np.int16), 1)


def test_gebco_two_tiles(tmp_path):
    a = np.full((100, 100), -3000)
    a[:, 80:] = 200                                   # land in the east of tile 1
    _tile(str(tmp_path / "t1.tif"), -131.0, 37.0, a)
    _tile(str(tmp_path / "t2.tif"), -130.0, 37.0, np.full((100, 100), 50))   # all land
    out = str(tmp_path / "m.tif")
    water_mask.run(dict(out=out, bbox=[-131.0, -129.0, 36.0, 37.0], res_deg=0.05,
                        gebco_tiles=[str(tmp_path / "t*.tif")]))
    with rasterio.open(out) as s:
        m = s.read(1)
    assert m.shape == (20, 40)
    assert (m[:, :16] == 1).all() and (m[:, 16:] == 0).all()
    from naturenet.environment.jitter_bad_points import WaterMask
    with rasterio.open(out) as s:
        w = WaterMask(s, 1)
        assert list(w([-130.9, -129.5], [36.5, 36.5])) == [True, False]


def test_missing_tiles_warns(tmp_path, capsys):
    assert water_mask.run(dict(out=str(tmp_path / "m.tif"), bbox=[0, 1, 0, 1], gebco_tiles=[str(tmp_path / "x*")])) \
        is None
    assert "WARNING" in capsys.readouterr().out
