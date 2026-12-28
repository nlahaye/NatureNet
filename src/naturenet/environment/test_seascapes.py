"""Synthetic checks for naturenet.environment.seascapes and the categorical environment level (no network).

    PYTHONPATH=.. python -m naturenet.environment.test_seascapes
"""
import json
import os
import tempfile

import numpy as np
import pandas as pd
import yaml

from naturenet.environment import seascapes as S
from naturenet.environment.cmems_env.grid import Grid
from naturenet.models.feature_rep import env_data_format as EDF

GRID = Grid(-100.0, -99.0, 20.0, 20.5, 1.0 / 12)        # 12 x 6 scene cells
STAMPS = pd.to_datetime(["2021-01-01T12:00", "2021-01-09T12:00", "2021-01-25T12:00"])   # gap: 01-17 missing


def _source():
    """5 km source grid with a +0.1 deg margin; class = 3 west of -99.5, 14 east; one coastal gap."""
    lon = np.round(np.arange(-100.1 + 0.025, -98.9, 0.05), 4)
    lat = np.round(np.arange(19.9 + 0.025, 20.6, 0.05), 4)
    cls = np.where(lon[None, :] < -99.5, 3, 14) * np.ones((len(lat), 1), int)
    cls = np.repeat(cls[None], len(STAMPS), 0).astype(np.int8)
    cls[1] = np.where(cls[1] == 3, 7, cls[1])            # second composite: west becomes class 7
    cls[:, lat > 20.4, :] = 0                            # no class along the northern rows
    p = np.full(cls.shape, 0.9, np.float32)
    p[2, :, lon > -99.25] = 0.2                          # low probability in the east of composite 3
    return lon, lat, cls, p


def _setup(tmp):
    import xarray as xr
    meta = dict(grid=GRID.to_dict())
    with open(os.path.join(tmp, "meta.json"), "w") as f:
        json.dump(meta, f)
    days = pd.date_range("2021-01-01", "2021-01-28")
    pd.DataFrame(dict(t=np.arange(len(days)), date=days.strftime("%Y-%m-%d"), path="x",
                      complete=[d.day != 3 for d in days])).to_csv(os.path.join(tmp, "idx.csv"), index=False)
    lon, lat, cls, p = _source()

    def fetch(url, path, timeout, retries):
        import re
        from urllib.parse import unquote
        u = unquote(url)
        assert "/griddap/noaa_aoml_seascapes_8day.nc?CLASS[(" in u and ",P[(" in u, u
        t0, t1 = [pd.Timestamp(x).tz_localize(None) for x in re.search(r"\[\(([^)]+)\):1:\(([^)]+)\)\]", u).groups()]
        sel = (STAMPS >= t0) & (STAMPS <= t1)
        if not sel.any():
            return None                         # ERDDAP 404 "no matching results"
        xr.Dataset(dict(CLASS=(("time", "latitude", "longitude"), cls[sel]),
                        P=(("time", "latitude", "longitude"), p[sel])),
                   coords=dict(time=STAMPS[sel].values, latitude=lat, longitude=lon)).to_netcdf(path)
        return path

    mask = np.ones(GRID.shape, np.uint8)
    mask[:, 0] = 0                                       # land column
    import rasterio
    from rasterio.transform import Affine
    with rasterio.open(os.path.join(tmp, "mask.tif"), "w", driver="GTiff", height=GRID.ny, width=GRID.nx, count=1,
                       dtype="uint8", crs="EPSG:4326", transform=Affine(*GRID.transform())) as d:
        d.write(mask, 1)
    pd.DataFrame(dict(timestamp=["2021-01-02 10:00:00+00:00", "2021-01-12 10:00:00+00:00",
                                 "2021-01-20 10:00:00+00:00"],
                      longitude=[-99.8, -99.2, -99.8], latitude=[20.2, 20.2, 20.2])).to_csv(
        os.path.join(tmp, "tracks.csv"), index=False)
    conf = dict(S.DEFAULTS, tag="test", env_meta_json=os.path.join(tmp, "meta.json"),
                scene_index_csv=os.path.join(tmp, "idx.csv"), raw_dir=os.path.join(tmp, "raw"),
                out_dir=os.path.join(tmp, "out"), mask_path=os.path.join(tmp, "mask.tif"), land_value=0,
                tracks=[dict(path=os.path.join(tmp, "tracks.csv"), time_col="timestamp", lon_col="longitude",
                             lat_col="latitude")])
    os.makedirs(conf["raw_dir"]), os.makedirs(conf["out_dir"])
    return conf, fetch


def test_s1_composite_lookup():
    f = lambda d, m="start": S.composite_for(pd.DatetimeIndex(STAMPS), d, m, 8)
    assert f("2020-12-31") == -1
    assert f("2021-01-01") == 0 and f("2021-01-08") == 0
    assert f("2021-01-09") == 1 and f("2021-01-16") == 1
    assert f("2021-01-17") == -1 and f("2021-01-24") == -1      # missing composite is not borrowed
    assert f("2021-01-25") == 2 and f("2021-02-01") == 2 and f("2021-02-02") == -1
    assert f("2021-01-12", "centre") == 1 and f("2021-01-20", "centre") == -1
    print("PASS test_s1_composite_lookup")


def test_s2_download_regrid_report():
    import rasterio
    with tempfile.TemporaryDirectory() as tmp:
        conf, fetch = _setup(tmp)
        files = S.download(conf, fetch=fetch)
        assert len(files) == 1, files          # lookback reaches into 2020, which has no composites
        rows = S.regrid(conf)
        assert len(rows) == 27                 # day 3 incomplete -> skipped
        rd = lambda t: rasterio.open(S.out_path(conf, t)).read(1)
        a0, a10, a17, a24 = rd(0), rd(10), rd(16), rd(24)
        assert a0.shape == GRID.shape and a0.dtype == np.int16
        west, east = GRID.lon < -99.5, GRID.lon > -99.5
        assert (a0[1:, west] == 3).all() and (a0[1:, east] == 14).all(), a0
        assert (a0[0] == -1).all()                                   # northern row has no class
        assert (a10[1:, west] == 7).all()
        assert (a17 == -1).all()                                     # 2021-01-17: no covering composite
        assert (a24[1:, west] == 3).all()
        conf2 = dict(conf, min_prob=0.5, overwrite=True)
        S.regrid(conf2)
        b = rd(24)
        assert (b[1:, GRID.lon > -99.2] == -1).all() and (b[1:, west] == 3).all()
        S.regrid(dict(conf, overwrite=True))
        with rasterio.open(S.out_path(conf, 0)) as ds:
            assert np.allclose(ds.transform[2], GRID.lon_min) and np.allclose(ds.transform[5], GRID.lat_max)
        rep = S.report(conf)
        r = rep.set_index("id")
        # fixes: 01-02 west -> 3, 01-12 east -> 14, 01-20 no composite -> no class; land column excluded from water
        assert r.loc[3, "fixes"] == 1 and r.loc[14, "fixes"] == 1 and r.loc[0, "fixes"] == 1
        assert r.loc[0, "water_px"] > 0 and r.water_px.sum() == 27 * GRID.ny * (GRID.nx - 1)
        cls_names = pd.read_csv(os.path.join(conf["out_dir"], "seascape_classes.csv"))
        assert len(cls_names) == 33 and cls_names.name[13] == "TEMPERATE_BLOOMS_UPWELLING"
    print("PASS test_s2_download_regrid_report")


def test_s2c_scenes_added_later():
    """Scene dates that grow after the first download: the year is fetched again and only changed rasters are redone."""
    import rasterio
    with tempfile.TemporaryDirectory() as tmp:
        conf, fetch = _setup(tmp)
        idx = pd.read_csv(conf["scene_index_csv"])
        idx[idx["t"] < 8].to_csv(conf["scene_index_csv"], index=False)
        S.download(conf, fetch=fetch)
        idx.to_csv(conf["scene_index_csv"], index=False)
        S.regrid(conf)                                       # the later scenes find no composite
        rd = lambda t: rasterio.open(S.out_path(conf, t)).read(1)
        assert (rd(24) == -1).all()
        kept = os.stat(S.out_path(conf, 0)).st_mtime_ns
        S.download(conf, fetch=fetch)
        S.regrid(conf)
        assert (rd(24) > 0).any() and (rd(10) > 0).any()
        assert os.stat(S.out_path(conf, 0)).st_mtime_ns == kept
    print("PASS test_s2c_scenes_added_later")


def test_s2b_coast_fill():
    a = np.array([[3, -1, -1, -1], [3, -1, -1, 14]], np.int16)
    assert S.coast_fill(a, 0).tolist() == a.tolist()
    assert S.coast_fill(a, 1).tolist() == [[3, 3, -1, 14], [3, 3, 14, 14]]
    print("PASS test_s2b_coast_fill")


def test_s3_categorical_level():
    arr = np.array([[-1, 0, 3], [14, 7, 3]], np.int16)
    spec = EDF.level_spec(dict(cluster_level="categorical", cluster_scale=1, zero_label_valid=False,
                               exclude_classes=[7]))
    assert EDF.level_ids(arr, spec).tolist() == [[-1, -1, 3], [14, -1, 3]]
    keys = EDF.build_class_mapper([arr], spec)
    assert keys.tolist() == [3, 14]
    assert EDF.remap_clusters(arr, keys, spec).tolist() == [[-1, -1, 0], [1, -1, 0]]
    for bad in (dict(cluster_level="categorical", label_input="parent"), dict(cluster_level="fine",
                                                                               exclude_classes=[1])):
        try:
            EDF.level_spec(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    print("PASS test_s3_categorical_level")


def test_s4_level_configs():
    from naturenet.environment import make_level_configs as M
    pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for sp in ("sharks", "whales"):
        with open(os.path.join(pkg, "config", "v2", "levels", f"{sp}_levels_v2.yaml")) as f:
            spec = yaml.safe_load(f)
        w = M.generate(spec, f"{sp}_levels_v2.yaml", pkg, dry_run=True)
        ef = yaml.safe_load(w[os.path.join(pkg, spec["out_config_dir"], "seascape", "env_format.yaml")])
        assert ef["cluster_level"] == "categorical" and ef["cluster_scale"] == 1 and ef["zero_label_valid"] is False
        assert ef["scene_file_template"].endswith(f"seascape_{sp}_t{{i}}.tif")
        assert "hierarchy_json" not in ef and ef["out_dir"].endswith("levels/seascape/env_clusters/")
        EDF.level_spec(ef)
        pr = yaml.safe_load(w[os.path.join(pkg, spec["out_config_dir"], "seascape",
                                           "reward_env_projection_hiql.yaml")])["reward_env_projection"]
        assert pr["cluster_scale"] == 1 and pr["profiles_csv"].endswith("xai/interpret_seascape/cluster_profiles_wide.csv")
        k20 = yaml.safe_load(w[os.path.join(pkg, spec["out_config_dir"], "k20", "reward_env_projection_hiql.yaml")])
        assert k20["reward_env_projection"]["cluster_scale"] == 1000
        ll = yaml.safe_load(w[os.path.join(pkg, spec["out_config_dir"], "ll_comparison_levels.yaml")])
        assert any(m.get("alias") == "hiql_seascape" for m in ll["methods"])
    print("PASS test_s4_level_configs")


if __name__ == "__main__":
    test_s1_composite_lookup()
    test_s2_download_regrid_report()
    test_s2b_coast_fill()
    test_s2c_scenes_added_later()
    test_s3_categorical_level()
    test_s4_level_configs()
