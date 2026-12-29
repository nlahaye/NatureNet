"""Forest, seismic-line and snow columns on small made-up maps with known answers."""
import gzip
import json

import numpy as np
import pandas as pd
import pytest

from naturenet.models.ssf import layer_features as lf

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("pyproj")
G = dict(lon_min=-117.0, lat_max=54.0, res=0.0025, ny=120, nx=160)


@pytest.fixture
def cfg(tmp_path):
    (tmp_path / "env.json").write_text(json.dumps(dict(grid=dict(lon_bounds=[-117.0, -116.6], lat_bounds=[53.7, 54.0], res_deg=0.0025, shape=[120, 160]))))
    d = tmp_path / "choice"
    d.mkdir()
    rows = [(s, a, 60 + a, 80 + 5 * a, t) for s, t in enumerate(["2004-06-01T03:00Z", "2005-01-10T12:00Z", "2005-07-01T12:00Z"]) for a in range(3)]
    t = pd.DataFrame(rows, columns=["stratum_id", "alt_id", "row", "col", "time_start"])
    t.loc[8, ["row", "col"]] = -1                                                  # outside the mapped area
    t["lat_start"], t["lon_start"] = 53.85, -116.8
    t["time_start"] = pd.to_datetime(t["time_start"], utc=True)
    t.to_parquet(d / "t.parquet")
    (d / "m.json").write_text(json.dumps(dict(choices=str(d / "t.parquet"))))
    return dict(manifests=[str(d / "m.json"), str(d / "none.json")], environment=dict(env_meta_json=str(tmp_path / "env.json")),
                out_dir=str(tmp_path / "layers"), area=dict(margin_deg=0.05, tile_deg=0.25))


def lambert(path, fun, crs="EPSG:3979", px=30.0):
    """Raster on a Lambert grid whose pixels hold fun(lat, lon)."""
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, y = tr.transform([-117.1, -116.5, -117.1, -116.5], [53.6, 53.6, 54.1, 54.1])
    w, h = int((max(x) - min(x)) / px), int((max(y) - min(y)) / px)
    T = rasterio.transform.from_origin(min(x), max(y), px, px)
    c, r = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    lon, lat = tr.transform(*(T * (c, r)), direction="INVERSE")
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=1, dtype="float32", crs=crs, transform=T, nodata=255) as ds:
        ds.write(fun(np.asarray(lat), np.asarray(lon)).astype("float32"), 1)


def test_map_year_is_before_the_step():
    assert lf.map_for([1995, 2000, 2005], [1995, 1996, 2005, 2006]).tolist() == [0, 1995, 2000, 2005]


def test_cell_means_and_spread(tmp_path):
    p = tmp_path / "a.tif"
    lambert(p, lambda la, lo: np.where(lo < -116.95, 255, (la - 53) * 100))
    cell = np.array([10 * 160 + 5, 60 * 160 + 80, 119 * 160 + 159])
    a, s, ok = lf.pixels_in_cells(str(p), cell, G)
    lat, _ = lf.centres(cell, G)
    assert np.isnan(a[0]) and ok[0] == 0 and np.allclose(a[1:], (lat[1:] - 53) * 100, atol=0.02)
    assert np.allclose(s[1:], 0.25 / np.sqrt(12), rtol=0.15)                       # 0.25 from edge to edge of a cell


def test_forest_uses_past_maps_placebo_and_deletes(cfg, tmp_path):
    for y in (2003, 2004):
        lambert(tmp_path / f"con_{y}_x_crop.tif", lambda la, lo, y=y: (la - 53) * 10 + (y - 2000))
    cfg["forest"] = dict(placebo_rows=40, delete_maps=True, maps=dict(cover=dict(years=[2003, 2005], spread=["conifer"],
                         files=dict(conifer=str(tmp_path / "con_{year}_*_crop.tif")))))
    (tmp_path / "c.yaml").write_text(json.dumps(cfg))
    lf.main(["-y", str(tmp_path / "c.yaml"), "--unused"])                          # only the map no step uses is settled without a file
    assert [p.name for p in (tmp_path / "layers" / "forest").iterdir()] == ["cover_2005.parquet"]
    lf.forest_maps(cfg, "cover", 2003)
    lf.forest_maps(cfg, "cover", 2004)
    lf.forest_maps(cfg, "cover", 2005)                                             # no step needs it: no file needed either
    assert not list(tmp_path.glob("con_*"))
    lf.forest_maps(cfg, "cover", 2003)                                             # stored: the raster is not asked for again
    lf.forest_group(cfg)
    d = pd.read_parquet(tmp_path / "choice" / "layers_forest.parquet")
    lat = 54 - (60 + 0.5) * 0.0025
    assert np.isclose(d["fo_conifer"][0], (lat - 53) * 10 + 3, atol=0.01) and np.isclose(d["fo_conifer"][3], (lat - 53) * 10 + 4, atol=0.01)
    assert np.allclose((d["fx_conifer"] - d["fo_conifer"])[:8], 1.0, atol=0.01) and d.iloc[8, 2:].isna().all()
    with pytest.raises(SystemExit):                                                # needed but not downloaded
        lf.forest_maps(dict(cfg, out_dir=str(tmp_path / "x")), "cover", 2004)


def test_seismic_length_distance_repeats_and_missing_tiles(cfg, tmp_path):
    ar = lf.area(cfg)
    assert ar["bbox"][0] < -116.8 < ar["bbox"][2] and ar["n_cells"] == 3
    lon = -117 + 80.5 * 0.0025                                                     # north-south line through the first column
    line = [7, dict(FEATURE_TYPE_DATE="20080101"), [[[lon, 53.7], [lon, 54.0]]]]
    cfg["seismic"] = dict(dir=str(tmp_path / "s"), sources=dict(ab=[-120, 49, -110, 60]), near_km=1, max_km=20, date_field="FEATURE_TYPE_DATE")
    d = tmp_path / "s" / "ab"
    d.mkdir(parents=True)

    def put(tiles):
        for k, b in enumerate(tiles):
            with gzip.open(d / f"tile_{k}.json.gz", "wt") as f:
                json.dump(dict(tile=b, features=[line]), f)                        # the same line in every tile: counted once
    put(ar["tiles"])
    lf.seismic_group(cfg)
    v = pd.read_parquet(tmp_path / "choice" / "layers_seismic.parquet")
    km_cell, km2 = 0.0025 * lf.KM, (0.0025 * lf.KM) ** 2 * np.cos(np.deg2rad(53.85))
    assert np.isclose(np.expm1(v["sl_cell_km"][0]), km_cell / km2, rtol=0.1) and v["sl_cell_km"][1] == 0
    assert np.isclose(np.exp(v["sl_dist_log"][2]) - 0.1, 10 * km_cell * np.cos(np.deg2rad(53.85)), rtol=0.01) and v.iloc[8, 2:].isna().all()
    assert 0 < v["sl_near_km"][0] < v["sl_cell_km"][0]
    i = json.load(open(tmp_path / "choice" / "layers_seismic.json"))
    assert i["n_lines"] == 1 and i["n_repeated"] == len(ar["tiles"]) - 1 and i["share_dated_after"]["2005"] == 1 and i["share_dated_after"]["2010"] == 0
    for p in d.glob("*"):
        p.unlink()
    put([b for b in ar["tiles"] if not (b[0] <= -116.8 < b[2] and b[1] <= 53.85 < b[3])])
    lf.seismic_group(cfg)                                                          # tile of the cells missing: unknown, not "no lines"
    assert pd.read_parquet(tmp_path / "choice" / "layers_seismic.parquet")["sl_dist_log"].isna().all()


def test_snow_is_the_day_before(cfg, tmp_path):
    T = rasterio.transform.from_origin(-117.1, 54.1, 0.01, 0.01)
    for doy, v in (("2005009", 40), ("2005010", 90), ("2005170", 0)):
        with rasterio.open(tmp_path / f"DAYMET.004_swe_doy{doy}_aid0001.tif", "w", driver="GTiff", width=60, height=60, count=1, dtype="float32",
                           crs="EPSG:4326", transform=T, nodata=-9999) as ds:
            ds.write(np.full((60, 60), v, "float32"), 1)
    cfg["snow"] = dict(files=str(tmp_path / "**" / "DAYMET*swe*.tif"), max_age_days=5)
    lf.snow_group(cfg)
    d = pd.read_parquet(tmp_path / "choice" / "layers_snow.parquet")
    assert np.allclose(d.loc[3:5, ["sn_log", "sn_here"]], np.log1p(40)) and d.loc[:2, "sn_log"].isna().all() and d.loc[6:, "sn_log"].isna().all()
