"""Terrestrial env pipeline + SceneStack + Rep_Taxonomy export on synthetic GeoTIFFs (no network)."""
import json
import os

import numpy as np
import pandas as pd
import pytest
import yaml

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("zarr")

from rasterio.transform import from_origin  # noqa: E402

from naturenet.environment import reptax_export  # noqa: E402
from naturenet.environment.scene_stack import SceneStack  # noqa: E402
from naturenet.environment.terrestrial_env import pipeline  # noqa: E402

LON0, LAT1, RES = -116.0, 52.0, 0.0025        # fine raster; target grid 0.01 deg


def _tif(path, a, nodata=None, dtype="float32"):
    prof = dict(driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype=dtype, crs="EPSG:4326",
                transform=from_origin(LON0, LAT1, RES, RES), nodata=nodata)
    with rasterio.open(path, "w", **prof) as d:
        d.write(a.astype(dtype), 1)


@pytest.fixture()
def env(tmp_path):
    H = W = 80                                   # 0.2 deg box -> 20 x 20 target cells
    yy, xx = np.mgrid[0:H, 0:W]
    _tif(tmp_path / "dem.tif", 1000 + 5.0 * xx)  # east-rising slope
    raw = tmp_path / "raw"
    raw.mkdir()
    for doy in (1, 17, 33):
        ndvi = np.full((H, W), 2000 + 100 * doy, np.int16)
        qa = np.zeros((H, W), np.int16)
        qa[:10] = 3                              # cloudy rows rejected
        _tif(raw / f"MOD13Q1.061__250m_16_days_NDVI_doy2010{doy:03d}_aid0001.tif", ndvi, -3000, "int16")
        _tif(raw / f"MOD13Q1.061__250m_16_days_pixel_reliability_doy2010{doy:03d}_aid0001.tif", qa, -1, "int16")
    for doy in range(1, 41):
        snow = np.where(xx < 40, 80, 0) if doy < 20 else np.zeros((H, W))
        _tif(raw / f"MOD10A1.061_NDSI_Snow_Cover_doy2010{doy:03d}_aid0001.tif", snow, 255, "uint8")
    lc = np.where(xx < 40, 111, 30)
    _tif(tmp_path / "lc2015.tif", lc, 0, "uint8")
    cfg = dict(tag="t", out_dir=str(tmp_path / "out"), work_dir=str(tmp_path / "work"),
               grid=dict(lon_bounds=[LON0, LON0 + 0.2], lat_bounds=[LAT1 - 0.2, LAT1], res_deg=0.01),
               time=dict(start="2010-01-05", end="2010-02-10", every_days=8), workers=2,
               static=dict(dem=dict(paths=[str(tmp_path / "dem.tif")])),
               dynamic=dict(ndvi=dict(paths=str(raw / "*NDVI_doy*.tif"), qa_paths=str(raw / "*pixel_reliability*.tif"),
                                      qa_good=[0, 1], scale=1e-4, valid_range=[-2000, 10000], window_days=16,
                                      max_age_days=32),
                            snow=dict(paths=str(raw / "*Snow_Cover*.tif"), scale=0.01, valid_range=[0, 100],
                                      window_days=1, max_age_days=4)),
               landcover=dict(paths={2015: str(tmp_path / "lc2015.tif")}, classes=dict(forest=[111], herb=[30])),
               features=dict(snow_persistence=dict(source="snow", days=10, threshold=0.1),
                             ndvi_anomaly=dict(source="ndvi")))
    p = tmp_path / "cfg.yaml"
    yaml.safe_dump(cfg, open(p, "w"))
    pipeline.main(["all", "--config", str(p)])
    return tmp_path, cfg


def test_pipeline_outputs(env):
    tmp, cfg = env
    meta = json.load(open(tmp / "out" / "t_env_meta.json"))
    idx = pd.read_csv(tmp / "out" / "t_scene_index.csv")
    assert list(idx.columns) == ["t", "date", "path", "complete"] and idx["complete"].all()
    for c in ("ndvi", "snow", "snow_persistence", "ndvi_anomaly", "lc_forest", "lc_epoch_gap_years", "elevation",
              "slope", "aspect_sin", "ruggedness"):
        assert c in meta["channels"], c
    assert meta["channel_info"]["ndvi"]["future_information"] == "within_window"
    assert meta["channel_info"]["ndvi_anomaly"]["future_information"] == "retrospective"
    import zarr
    sc = np.asarray(zarr.open_array(idx["path"].iat[0], mode="r"))
    ch = meta["channels"]
    ndvi = sc[ch.index("ndvi")]
    assert (ndvi[:2] == meta["fill_value"]).all()          # QA-rejected rows
    assert np.allclose(ndvi[5], 0.2 + 0.01 * 1, atol=1e-4)  # doy 1 composite, scaled
    assert np.allclose(sc[ch.index("lc_forest")][:, :10], 1) and np.allclose(sc[ch.index("lc_forest")][:, 10:], 0)
    slope = sc[ch.index("slope")][5, 5]
    assert 0.1 < slope < 3                                  # 5 m per 250 m pixel ~ 1.1 deg
    blk = yaml.safe_load(open(tmp / "out" / "t_sitfuse_data_block.yaml"))
    assert blk["data"]["number_channels"] == len(ch) and blk["data"]["reader_type"] == "zarr_to_numpy"
    # rerun is a no-op for cached rasters
    assert pipeline.build_dynamic(cfg) == 0


def test_scene_stack_modes(env):
    tmp, cfg = env
    idx, meta = tmp / "out" / "t_scene_index.csv", tmp / "out" / "t_env_meta.json"
    t = pd.to_datetime(["2010-01-12", "2010-01-04", "2010-01-20"])
    lat, lon = np.full(3, 51.9), np.full(3, -115.95)
    past = SceneStack(idx, meta, mode="past_only").sample(lat, lon, t, ["ndvi", "elevation"])
    rep = SceneStack(idx, meta, mode="historical_replay").sample(lat, lon, t, ["ndvi", "elevation"])
    assert np.isnan(past["ndvi"][1]) and np.isfinite(rep["ndvi"][1])    # before the first scene
    assert rep["_future_info"][1]                                       # replay used a later scene
    assert np.isfinite(past["elevation"]).all()                        # static: always available
    assert past["_future_info"][0]                                      # 16-day composite window
    strict = SceneStack(idx, meta, mode="past_only", strict_composites=True).sample(lat, lon, t, ["ndvi"])
    assert not strict["_future_info"].any()
    p = SceneStack(idx, meta).patch(51.9, -115.95, t[0], 5, ["elevation"])
    assert p.shape == (1, 5, 5) and np.isfinite(p[0, 2, 2])


def test_reptax_export(env, tmp_path):
    tmp, cfg = env
    mv = tmp / "mv.csv"
    pd.DataFrame(dict(uid=["a"] * 5, timestamp=pd.date_range("2010-01-14", periods=5, freq="2h"),
                      latitude=np.linspace(51.85, 51.9, 5), longitude=np.linspace(-115.95, -115.9, 5))).to_csv(mv, index=False)
    root = tmp / "reptax"
    model = dict(scene_index_csv=str(tmp / "out" / "t_scene_index.csv"), env_meta_json=str(tmp / "out" / "t_env_meta.json"),
                 patch=3, channels=["elevation", "ndvi"])
    s = reptax_export.run(dict(root=str(root), conditions=dict(used=dict(movement_csv=str(mv), kind="used"),
                                                                avail=dict(movement_csv=str(mv), kind="available",
                                                                           buffer_km=2)),
                               models=dict(raw_env=model)))
    assert s["conditions"]["used"]["models"]["raw_env"] == 5
    man = json.load(open(root / "work" / "manifests" / "avail.json"))
    assert len(man["stems"]) == len(man["lats"]) == 5 and man["point_tags"]["kind"][0] == "available"
    a = np.load(root / "embeddings" / "used" / "raw_env" / "test" / f"embd_{man['stems'][0].replace('available', 'used')}.npy")
    assert a.shape == (2, 3, 3)
    s2 = reptax_export.run(dict(root=str(root), conditions=dict(used=dict(movement_csv=str(mv), kind="used")),
                                models=dict(raw_env=model)))
    assert s2["conditions"]["used"]["models"]["raw_env"] == 0


# ------------------------------------------------------------------------------------- human-footprint layers
LCC = "+proj=lcc +lat_0=49 +lon_0=-95 +lat_1=49 +lat_2=77 +x_0=0 +y_0=0 +ellps=GRS80 +units=m +no_defs"


@pytest.fixture()
def footprint(tmp_path):
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("pyogrio")
    pytest.importorskip("scipy")
    from shapely.geometry import LineString
    H = W = 80
    yy, xx = np.mgrid[0:H, 0:W]
    _tif(tmp_path / "dem.tif", 1000 + 0 * xx)
    # GHSL-like built-up m2 per pixel; two tiles split east / west; 2000 empty, 2015 west half 50% built
    px_area = (RES * pipeline.KM_PER_DEG * 1000) ** 2 * np.cos(np.deg2rad(LAT1 - (yy + 0.5) * RES))
    for e, frac in ((2000, 0.0), (2015, 0.5)):
        a = np.where(xx < 40, frac * px_area, 0.0)
        a[0, 0] = 65535                                  # NoData value, outside valid_range
        _tif(tmp_path / f"ghs_E{e}_A.tif", a, None, "uint16")
    # CanLaD-like annual categorical rasters in Lambert, 100 m: harvest (2) in 2005 on the west half, fire 2008
    from rasterio.warp import transform as wtrans
    xs, ys = wtrans("EPSG:4326", LCC, [LON0 - 0.05, LON0 + 0.25], [LAT1 - 0.25, LAT1 + 0.05])
    x0, y1 = min(xs), max(ys)
    nx, ny = int((max(xs) - x0) / 100) + 1, int((y1 - min(ys)) / 100) + 1
    X, Y = np.meshgrid(x0 + (np.arange(nx) + 0.5) * 100, y1 - (np.arange(ny) + 0.5) * 100)
    lons, _ = wtrans(LCC, "EPSG:4326", X.ravel(), Y.ravel())
    west = (np.array(lons) < LON0 + 0.1).reshape(ny, nx)
    cd = tmp_path / "canlad"
    cd.mkdir()
    for y in range(2000, 2011):
        a = np.zeros((ny, nx), np.uint8)
        if y == 2005:
            a[west] = 2
        if y == 2008:
            a[~west] = 1
        a[:, -1] = 255                                   # nodata column
        prof = dict(driver="GTiff", height=ny, width=nx, count=1, dtype="uint8", crs=LCC,
                    transform=from_origin(x0, y1, 100, 100), nodata=255)
        if y != 2003:                                    # a missing year: warn and continue
            with rasterio.open(cd / f"canlad_annual_{y}_v1_1.tif", "w", **prof) as d:
                d.write(a, 1)
    # roads: one north-south line at lon LON0 + 0.05
    g = gpd.GeoDataFrame(dict(ROADCLASS=["Local", "Freeway"]),
                         geometry=[LineString([(LON0 + 0.05, LAT1 - 0.3), (LON0 + 0.05, LAT1 + 0.1)]),
                                   LineString([(LON0 + 0.15, LAT1 - 0.3), (LON0 + 0.15, LAT1 + 0.1)])],
                         crs="EPSG:4326")
    g.to_file(tmp_path / "nrn_test_GPKG.gpkg", layer="NRN_TEST_1_0_ROADSEG", driver="GPKG")
    cfg = dict(tag="f", out_dir=str(tmp_path / "out"), work_dir=str(tmp_path / "work"),
               grid=dict(lon_bounds=[LON0, LON0 + 0.2], lat_bounds=[LAT1 - 0.2, LAT1], res_deg=0.01),
               time=dict(start="2004-01-01", end="2016-01-01", every_days=365), workers=2,
               static=dict(dem=dict(paths=[str(tmp_path / "dem.tif")])),
               epochs=dict(built_s=dict(paths={2000: [str(tmp_path / "ghs_E2000_*.tif")],
                                               2015: [str(tmp_path / "ghs_E2015_*.tif")]},
                                        value="area_m2", valid_range=[0, 60000])),   # coarse test pixels
               disturbance=dict(paths=str(cd / "canlad_annual_{year}_v1_1.tif"), years=[2000, 2010],
                                classes=dict(harvest=[2, 5], fire=[1]), valid_codes=list(range(9)),
                                windows=dict(harvest=[[1, 5]], fire=[[1, 10]]), years_since=dict(harvest=10)),
               roads=dict(sets=dict(all=dict(paths=[str(tmp_path / "nrn_*.gpkg")], layer_pattern="ROADSEG"),
                                    major=dict(paths=[str(tmp_path / "nrn_*.gpkg")], layer_pattern="ROADSEG",
                                               where="ROADCLASS = 'Freeway'")),
                          crs="EPSG:3978", res_m=100, buffer_km=5))
    p = tmp_path / "cfg.yaml"
    yaml.safe_dump(cfg, open(p, "w"))
    pipeline.main(["all", "--config", str(p)])
    return tmp_path, cfg


def _scene(tmp, date):
    import zarr
    idx = pd.read_csv(tmp / "out" / "f_scene_index.csv")
    meta = json.load(open(tmp / "out" / "f_env_meta.json"))
    p = idx.loc[idx["date"] == date, "path"].iat[0]
    return np.asarray(zarr.open_array(p, mode="r")), meta["channels"], meta


def test_footprint_epochs(footprint):
    tmp, cfg = footprint
    sc, ch, meta = _scene(tmp, "2015-12-29")
    b = sc[ch.index("built_s")]
    assert np.allclose(b[1:, :8], 0.5, atol=0.02) and np.allclose(b[:, 12:], 0, atol=1e-6)
    assert np.allclose(sc[ch.index("built_s_epoch_gap_years")], 0)
    sc4, _, _ = _scene(tmp, "2004-01-01")
    assert np.allclose(sc4[ch.index("built_s")][1:], 0) and np.allclose(sc4[ch.index("built_s_epoch_gap_years")], 4)
    assert meta["channel_info"]["built_s"]["future_information"] == "epoch"
    assert pipeline.select_epoch([2000, 2015], 1998) == 2000 and pipeline.select_epoch([2000, 2015], 2014) == 2000
    assert pipeline.select_epoch([2000, 2015], 2014, "nearest") == 2015


def test_footprint_disturbance_past_only(footprint):
    tmp, cfg = footprint
    # scene in 2005: the 2005 harvest is not yet visible (strictly earlier years only)
    sc, ch, meta = _scene(tmp, "2004-12-31")
    assert np.allclose(sc[ch.index("harvest_frac_1_5y")], 0)
    sc6, _, _ = _scene(tmp, "2006-12-31")
    h = sc6[ch.index("harvest_frac_1_5y")]
    assert h[:, :8].mean() > 0.95 and h[:, 12:].mean() < 0.05
    ys = sc6[ch.index("years_since_harvest")]
    assert np.allclose(ys[:, :8], 1) and np.allclose(ys[:, 12:], 10)
    sc11, _, _ = _scene(tmp, "2011-12-30")
    assert np.allclose(sc11[ch.index("harvest_frac_1_5y")][:, :8], 0)           # 2005 left the 1-5 y window in 2011
    assert sc11[ch.index("fire_frac_1_10y")][:, 12:].mean() > 0.95
    assert meta["channel_info"]["harvest_frac_1_5y"]["future_information"] == "none"
    assert sc6[ch.index("dist_missing_years")][0, 0] == 1                        # 2003 missing (within 10 y)
    assert pipeline.build_disturbance(cfg) == []                                 # cached: nothing to do


def test_footprint_roads(footprint):
    tmp, cfg = footprint
    sc, ch, meta = _scene(tmp, "2010-12-30")
    d = sc[ch.index("road_dist_km_all")]
    col = int(round(0.05 / 0.01 - 0.5))                     # cell column containing the road
    assert d[10, col] < 0.5 and d[10, 19] > 2.0             # ~3 km from the nearest road at the east edge
    km_per_cell = 0.01 * pipeline.KM_PER_DEG * np.cos(np.deg2rad(LAT1 - 0.1))
    assert abs(d[10, 10] - 5 * km_per_cell) < 0.5           # midway between the two roads (5 cells)
    f = sc[ch.index("road_frac_all")]
    assert f[10, col] > 0.05 and f[10, 10] == 0
    dm = sc[ch.index("road_dist_km_major")]
    assert dm[10, col] > 4.0                                # the local road is filtered out of 'major'
    assert meta["channel_info"]["road_dist_km_all"]["future_information"] == "snapshot"


def test_channel_change_rewrites_scenes(env):
    tmp, cfg = env
    import zarr
    idx = pd.read_csv(tmp / "out" / "t_scene_index.csv")
    n0 = np.asarray(zarr.open_array(idx["path"].iat[0], mode="r")).shape[0]
    cfg2 = dict(cfg, features=dict(cfg["features"], age_channels=True))
    pipeline.assemble(cfg2)
    n1 = np.asarray(zarr.open_array(idx["path"].iat[0], mode="r")).shape[0]
    assert n1 == n0 + 2                                     # ndvi_age_days, snow_age_days


def test_new_inputs_rewrite_scenes(env):
    tmp, cfg = env
    import zarr
    idx = pd.read_csv(tmp / "out" / "t_scene_index.csv")
    pipeline.assemble(cfg)                                     # nothing changed: scenes kept
    meta = json.load(open(tmp / "out" / "t_env_meta.json"))
    fp0 = meta["inputs_fingerprint"]
    cp = pipeline.cache_path(cfg, "snow", idx["date"].iat[0])     # cache used by the first scene
    pipeline._save_npy(cp, np.zeros_like(np.load(cp)))
    os.utime(cp, (1, 1))                                       # a "new" input
    pipeline.assemble(cfg)
    assert json.load(open(tmp / "out" / "t_env_meta.json"))["inputs_fingerprint"] != fp0
    ch = meta["channels"]
    sc = np.asarray(zarr.open_array(idx["path"].iat[0], mode="r"))
    assert np.allclose(sc[ch.index("snow")], 0)                # rewritten from the new cache


def test_landcover_product_template_nodata(tmp_path):
    """MCD12Q1-style config: {year} glob template, per-product cache dir, fractions over valid pixels."""
    H = W = 80
    yy, xx = np.mgrid[0:H, 0:W]
    lcd = tmp_path / "landcover"
    lcd.mkdir()
    for y in (2001, 2003):
        a = np.where(xx < 40, 1, 10).astype(np.uint8)
        a[:, 40:42] = 255                                            # fill inside a herb cell
        _tif(lcd / f"MCD12Q1.061_LC_Type1_doy{y}001_aid0001.tif", a, None, "uint8")
    cfg = dict(work_dir=str(tmp_path / "work"),
               grid=dict(lon_bounds=[LON0, LON0 + 0.2], lat_bounds=[LAT1 - 0.2, LAT1], res_deg=0.01),
               landcover=dict(product="MCD12Q1.061_LC_Type1", years=[2001, 2003], nodata=[255],
                              paths=str(lcd / "MCD12Q1.061_LC_Type1_doy{year}001_aid*.tif"),
                              classes=dict(forest=[1, 2, 3, 4, 5, 8, 9], herb=[10])))
    assert pipeline.build_landcover(cfg) == [2001, 2003]             # 2002 missing: warned and skipped
    assert os.path.exists(tmp_path / "work" / "landcover" / "MCD12Q1.061_LC_Type1" / "lc_2001.npz")
    lcs = pipeline._load_landcover(cfg)
    assert sorted(lcs) == [2001, 2003]
    h = lcs[2001]["lc_herb"]
    assert np.allclose(h[:, 10], 1.0) and np.allclose(lcs[2001]["lc_forest"][:, :10], 1.0)   # fill not counted
    legacy = dict(cfg, landcover=dict(cfg["landcover"], product=None))
    assert pipeline._load_landcover(legacy) == {}                    # flat legacy dir is separate
    assert pipeline.select_epoch([2001, 2003], 2002, "latest_before") == 2001


def test_road_sources_projected(tmp_path):
    """Several sources per road set, each with its own filter; a projected (BC Albers) file is clipped correctly."""
    import geopandas as gpd
    from shapely.geometry import LineString
    from naturenet.environment.terrestrial_env.pipeline import _road_frames, road_sources
    a = gpd.GeoDataFrame({"MTFCC": ["S1400", "S1710"]}, geometry=[LineString([(-118, 48.5), (-118, 48.9)]),
                         LineString([(-118.2, 48.5), (-118.2, 48.9)])], crs="EPSG:4269")
    b = gpd.GeoDataFrame({"RD_CLASS": ["local", "trail"]}, geometry=[LineString([(-118, 49.05), (-117.9, 49.15)]),
                         LineString([(-118.1, 49.05), (-118.1, 49.15)])], crs="EPSG:4326").to_crs("EPSG:3005")
    a.to_file(tmp_path / "tl_roads.shp")
    b.to_file(tmp_path / "dra.gpkg", layer="DGTL_ROAD_ATLAS_MPAR_SP")
    rs = dict(sources=[dict(paths=[str(tmp_path / "tl_*.shp")], where="MTFCC <> 'S1710'"),
                       dict(paths=[str(tmp_path / "dra.gpkg")], layer_pattern="MPAR", where="RD_CLASS <> 'trail'")],
              _crs="EPSG:5070")
    assert len(road_sources(rs)) == 2 and len(road_sources(dict(paths=["x"]))) == 1
    frames = _road_frames(rs, (-118.5, 48.4, -117.5, 49.3))
    assert [len(f) for f in frames] == [1, 1]
    assert sum(len(f) for f in _road_frames(rs, (-120.5, 48.4, -120.0, 49.3))) == 0   # bbox excludes both



def test_roads_rebuild_on_config_change(footprint):
    """roads.npz is reused while the road config and files are unchanged and rebuilt when a filter changes; the
    signature is never a scene channel."""
    import copy
    import time
    tmp, cfg = footprint
    cfg = copy.deepcopy(cfg)
    out = os.path.join(cfg["work_dir"], "roads.npz")
    t0 = os.path.getmtime(out)
    assert "_signature" not in pipeline.build_roads(cfg)
    assert os.path.getmtime(out) == t0                       # unchanged: reused
    time.sleep(1.1)
    cfg["roads"]["sets"]["major"]["where"] = "ROADCLASS = 'Local'"
    pipeline.build_roads(cfg)
    assert os.path.getmtime(out) > t0                        # filter changed: rebuilt
    _, ch, _ = _scene(tmp, "2010-12-30")
    assert not any(c.startswith("_") for c in ch)


def test_fine_grid_keeps_coarse_dynamic_channels(env):
    """Target cells about as small as the source pixels (Washington): NDVI and snow must not come out empty."""
    tmp, cfg = env
    c = json.loads(json.dumps(cfg))
    c.update(out_dir=str(tmp / "o2"), work_dir=str(tmp / "w2"))
    c["grid"]["res_deg"] = RES
    p = tmp / "c2.yaml"
    yaml.safe_dump(c, open(p, "w"))
    pipeline.main(["all", "--config", str(p)])
    cv = pd.read_csv(tmp / "o2" / "t_channel_coverage.csv")
    assert (cv["ndvi"] > 0.8).all() and (cv["snow"] > 0.9).all()
    empty = [k for k in cv.columns[1:-1] if (cv[k] == 0).all()]
    assert empty == ["ruggedness"]                          # needs > 1 DEM pixel per cell; this DEM has exactly one


def test_gap_fill_and_empty_channel(env, caplog):
    tmp, cfg = env
    d = pd.DatetimeIndex(["2010-01-01", "2010-01-03", "2010-01-05"])
    fs = []
    for k, v in enumerate(([1, 1, 1], [np.nan, 2, 2], [np.nan, np.nan, 3])):
        fs.append(str(tmp / f"g{k}.npy"))
        np.save(fs[-1], np.array(v, np.float32))
    assert np.allclose(pipeline._latest_valid(d, fs, pd.Timestamp("2010-01-05"), 8), [1, 2, 3])
    r = pipeline._latest_valid(d, fs, pd.Timestamp("2010-01-05"), 3)
    assert np.isnan(r[0]) and r[1] == 2                     # older than max_age_days: stays missing
    assert np.allclose(pipeline._latest_valid(d, fs, pd.Timestamp("2010-01-02"), 8), 1)   # never a later date
    for f in (tmp / "work" / "cache" / "snow").glob("*.npy"):
        np.save(f, np.full_like(np.load(f), np.nan))
    pipeline.assemble(cfg, force=True)
    assert "EMPTY" in caplog.text and "snow" in caplog.text
    assert not pd.read_csv(tmp / "out" / "t_scene_index.csv")["complete"].any()


def test_dynamic_rebuilds_empty_cache_and_fails_loudly(env, capsys, monkeypatch):
    _, env = env
    pipeline.build_dynamic(env)
    fs = pipeline._cached_dates(env, "ndvi")[1]
    good = np.load(fs[0])
    for f in fs:
        np.save(f, np.full(good.shape, np.nan, np.float32))          # what the unfixed code left behind
    # an unpatched grid.py (count all NaN for coarse rasters) must not empty the channel either
    real = pipeline.aggregate_raster
    monkeypatch.setattr(pipeline, "aggregate_raster", lambda *a, **k: {
        s: (np.full_like(v, np.nan) if s == "count" else np.where(v == v, v, np.nan))
        for s, v in real(*a, **k).items()})
    pipeline.build_dynamic(env, channel="ndvi")
    assert np.isfinite(np.load(fs[0])).any()
    pipeline.check_dynamic(env)
    assert "on the grid" in capsys.readouterr().out

    def boom(*a, **k):
        raise OSError("cannot read")
    monkeypatch.setattr(pipeline, "aggregate_raster", boom)
    with pytest.raises(SystemExit, match="failed to read"):
        pipeline.build_dynamic(env, channel="ndvi", force=True)
    assert not os.path.exists(fs[0])                                  # not cached as an empty raster


def test_scene_stack_without_complete_scenes(tmp_path):
    pd.DataFrame(dict(t=[0], date=["2017-01-01"], path=["x"], complete=[False])).to_csv(tmp_path / "i.csv", index=False)
    (tmp_path / "m.json").write_text("{}")
    with pytest.raises(ValueError, match="none of the 1 scenes"):
        SceneStack(tmp_path / "i.csv", tmp_path / "m.json")


def test_gap_filled_anomaly_and_fix_coverage(env, capsys):
    """NDVI missing all winter: value, anomaly and state stay available, and fix_coverage shows the difference."""
    from naturenet.environment import fix_coverage
    tmp, cfg = env
    nd = tmp / "work" / "cache" / "ndvi"
    good = np.load(nd / "20100101.npy")
    good = np.where(np.isfinite(good), good, 0.3).astype(np.float32)
    for f in nd.glob("*.npy"):
        np.save(f, np.full_like(good, np.nan))
    np.save(nd / "20091001.npy", good)                                  # last clear date, 96+ days before the scenes
    np.save(nd / "20081001.npy", good - 0.2)
    pd.DataFrame(dict(timestamp=["2010-01-13 04:00:00", "2010-02-06 00:00:00", "2012-01-01 00:00:00"], latitude=LAT1 - 0.1,
                      longitude=LON0 + 0.1)).to_csv(tmp / "mv.csv", index=False)
    yaml.safe_dump(cfg, open(tmp / "cfg.yaml", "w"))
    pipeline.assemble(cfg, force=True)
    assert not pd.read_csv(tmp / "out" / "t_scene_index.csv")["complete"].any()
    cfg["dynamic"]["ndvi"].update(gap_fill=True, max_age_days=270)
    cfg["dynamic"]["snow"].update(gap_fill=True, max_age_days=30)
    yaml.safe_dump(cfg, open(tmp / "cfg.yaml", "w"))
    pipeline.assemble(cfg)                                              # changed settings rewrite the scenes
    import zarr
    a = np.asarray(zarr.open_array(str(tmp / "out" / "scenes" / "t_t8.zarr"), mode="r"))
    ch = json.load(open(tmp / "out" / "t_env_meta.json"))["channels"]
    assert np.allclose(a[ch.index("ndvi")], good)
    assert np.allclose(a[ch.index("ndvi_anomaly")], 0.1, atol=1e-5)     # vs the October mean, not a January one
    cv = pd.read_csv(tmp / "out" / "t_channel_coverage.csv")
    assert cv["ndvi_mean_age_days"].iloc[1] == 104 and (cv["all_channels"] == 1).all()
    fix_coverage.main(["-y", str(tmp / "cfg.yaml"), "--tracks", f"w={tmp / 'mv.csv'}", "none=/missing.csv"])
    out = capsys.readouterr().out
    assert "OK: at least" in out and "w: 2 of 3 fixes" in out and "none: /missing.csv not found" in out
    ok = np.ones((5, 5), bool)
    ok[0, 0] = False
    w = fix_coverage.window_valid(ok, 1)
    assert not w[1, 1] and w[2, 2] and not w[0].any() and w.sum() == 8


def test_track_mask_keeps_only_near_cells(env, tmp_path):
    """Masked run: same values near the tracks, fill elsewhere, small caches; other settings are refused."""
    import zarr
    tmp, cfg = env
    full = SceneStack(str(tmp / "out" / "t_scene_index.csv"), str(tmp / "out" / "t_env_meta.json"))
    csv = tmp_path / "trk.csv"
    pd.DataFrame(dict(latitude=[LAT1 - 0.105], longitude=[LON0 + 0.105])).to_csv(csv, index=False)
    c2 = dict(cfg, out_dir=str(tmp_path / "out2"), work_dir=str(tmp_path / "work2"),
              mask=dict(tracks=[str(csv)], buffer_km=3))
    for f in (pipeline.build_static, pipeline.build_dynamic, pipeline.build_landcover, pipeline.assemble):
        f(c2)
    m = pipeline.near_tracks(c2)
    assert m[10, 10] and not m[0, 0] and 0 < m.sum() < m.size / 2
    st = SceneStack(str(tmp_path / "out2" / "t_scene_index.csv"), str(tmp_path / "out2" / "t_env_meta.json"))
    a, b = full.scene(1), st.scene(1)
    assert st.channels == full.channels and np.array_equal(a[:, m], b[:, m]) and (b[:, ~m] == st.meta["fill_value"]).all()
    assert np.load(pipeline._cached_dates(c2, "ndvi")[1][0]).shape == (m.sum(),)
    assert np.asarray(zarr.open_array(st.index["path"].iat[0], mode="r")).shape[1:] == m.shape
    with pytest.raises(ValueError, match="other grid"):
        pipeline.near_tracks(dict(c2, mask=dict(tracks=[str(csv)], buffer_km=5)))
