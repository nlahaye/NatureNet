"""Plan 19 migration timing on simulated animals, made-up snow rasters and scenes with known answers."""
import json

import numpy as np
import pandas as pd
import pytest

from naturenet.telemetry import migration_timing as mt


def test_snow_runs_and_green_up():
    swe = np.r_[np.full(120, 50.0), np.full(100, 0.0), np.full(146, 30.0)]
    swe[125] = np.nan                                                    # a missing day breaks the run
    off, first, winter = mt.snow_dates(swe, 10, 7)
    assert off == 127 and first == 221 and winter == 50
    assert np.isnan(mt.snow_dates(np.zeros(365), 10, 7)[0])              # no snow in winter: no snow-off
    t = np.arange(60, 250, 16.0)
    assert abs(mt.logistic_rise(t, 0.2 + 0.5 / (1 + np.exp(-(t - 150) / 8))) - 150) < 1


def test_segment_and_models_known(tmp_path):
    rng = np.random.default_rng(3)
    tr, truth = mt.simulate(16, 3, 1.0, rng)
    tr.to_csv(tmp_path / "t.csv", index=False)
    cfg = dict(out_dir=str(tmp_path / "o"), species=dict(sim=dict(tracks=str(tmp_path / "t.csv")), gone=dict(tracks=str(tmp_path / "no.csv"))),
               segment=dict(n_boot=20))
    s = mt.segment(cfg, "sim")
    assert mt.segment(cfg, "gone") is None
    s = s.merge(truth, on=["uid", "year"], suffixes=("", "_true"))
    assert ((s["status"] == "migrant") == s["migrant"]).all()
    m = s[s["migrant"]]
    assert (m["spring_departure"] - m["spring_departure_true"]).abs().median() < 3
    assert (m["spring_departure_low"] <= m["spring_departure"]).all() and m["route_2_lat"].notna().all()
    # covariates as the snow stage writes them
    cov = truth.assign(species="sim", point="winter").rename(columns=dict(snow_off="snow_off"))[["species", "uid", "year", "point", "snow_off"]]
    cov = cov.assign(first_snow=250.0, winter_swe=np.where(truth["migrant"], 80.0, 20.0) + rng.normal(0, 5, len(truth)), lat=55.0, lon=-118.0)
    (tmp_path / "o" / "covariates").mkdir()
    cov.to_parquet(tmp_path / "o" / "covariates" / "snow_2005.parquet")
    cfg["models"] = dict(events=dict(spring_departure=dict(snow=["snow_off_winter"], greenup=["greenup_route"])), n_boot=200, caribou="sim", wolves="sim")
    out = mt.models(cfg)
    assert out["kept"]["sim spring_departure"] == "snow"
    tm = pd.read_csv(tmp_path / "o" / "timing_models.csv")
    assert set(tm["model"]) == {"calendar", "snow"}                        # no green-up files: that model is left out
    tk = pd.read_csv(tmp_path / "o" / "tracking.csv")
    w = tk[tk["level"] == "within"].iloc[0]
    assert w["low"] < 1 < w["high"] or abs(w["slope"] - 1) < 0.15
    pm = out["partial_migration"]["sim"]
    assert pm["migrant_share"] > 0.5 and pm["migrant_vs_winter_swe"]["slope_per_sd"] > 0


def test_snow_stage_reads_daymet_days(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    d = tmp_path / "daymet"
    d.mkdir()
    for doy in range(1, 366):
        v = 40.0 if doy < 130 or doy > 300 else 0.0
        with rasterio.open(d / f"DAYMET_swe_doy2008{doy:03d}.tif", "w", driver="GTiff", width=20, height=20, count=1, dtype="float32",
                           crs="EPSG:4326", transform=from_origin(-119, 56, 0.1, 0.1), nodata=-9999) as ds:
            ds.write(np.full((1, 20, 20), v, np.float32))
    seg = pd.DataFrame(dict(species="sim", uid=["a", "b"], year=2008, status="migrant", winter_lat=[55.5, 50.0], winter_lon=[-118.5, -118.5],
                            summer_lat=55.2, summer_lon=-118.2))
    (tmp_path / "o" / "sim").mkdir(parents=True)
    seg.to_parquet(tmp_path / "o" / "sim" / "segments.parquet")
    cfg = dict(out_dir=str(tmp_path / "o"), species=dict(sim={}), snow=dict(files=str(d / "*.tif"), threshold_mm=10, run_days=7))
    mt.snow(cfg, 2008)
    p = pd.read_parquet(tmp_path / "o" / "covariates" / "snow_2008.parquet")
    a = p[(p["uid"] == "a") & (p["point"] == "winter")].iloc[0]
    assert a["snow_off"] == 130 and a["first_snow"] == 301 and a["winter_swe"] == 40
    assert np.isnan(p[(p["uid"] == "b") & (p["point"] == "winter")]["snow_off"].iloc[0])      # outside the rasters
    mt.snow(cfg, 2009)                                                                       # no files that year: warns, no output
    assert not (tmp_path / "o" / "covariates" / "snow_2009.parquet").exists()


def test_greenup_stage_with_scenes(tmp_path, monkeypatch):
    import naturenet.environment.scene_stack as ss
    dates = pd.to_datetime([f"2008-{m:02d}-01" for m in range(3, 10)] + ["2008-05-15", "2008-04-15"])

    class Fake:
        def __init__(self, *a, **k):
            self.index = pd.DataFrame(dict(date=dates))

        def sample(self, lat, lon, times, channels):
            t = pd.to_datetime(times[0]).day_of_year
            return {channels[0]: np.full(len(lat), 0.2 + 0.5 / (1 + np.exp(-(t - 140) / 10)), np.float32)}
    monkeypatch.setattr(ss, "SceneStack", Fake)
    seg = pd.DataFrame(dict(species="sim", uid=["a"], year=2008, winter_lat=55.5, winter_lon=-118.5, summer_lat=55.2, summer_lon=-118.2))
    (tmp_path / "o" / "sim").mkdir(parents=True)
    seg.to_parquet(tmp_path / "o" / "sim" / "segments.parquet")
    (tmp_path / "idx.csv").write_text("date\n")
    cfg = dict(out_dir=str(tmp_path / "o"), species=dict(sim={}), greenup=dict(scene_index=str(tmp_path / "idx.csv"), env_meta="x", min_scenes=5))
    mt.greenup(cfg, 2008)
    p = pd.read_parquet(tmp_path / "o" / "covariates" / "greenup_2008.parquet")
    assert len(p) == 2 and (abs(p["greenup"] - 140) < 3).all() and (p["n_june_july"] == 2).all()
