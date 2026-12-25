"""Tests for the marine telemetry path (synthetic NES netCDF, Movebank Argos, SMRU diag; no network)."""
import json
import math
import os

import numpy as np
import pandas as pd
import pytest

from naturenet.telemetry import augment, dives, ingest, location_error as le
from naturenet.telemetry.schema import require


# --------------------------------------------------------------------------- location-error model
def test_sigma_and_ellipse_roundtrip():
    s = le.radial_quantile_to_sigma(1000.0, 0.68)
    # P(R <= r) for a circular normal with that sigma is 0.68
    assert abs((1 - math.exp(-1000.0 ** 2 / (2 * s ** 2))) - 0.68) < 1e-9
    a, b, o = le.sd_to_ellipse([300.0], [100.0])
    assert o[0] == 90.0 and a[0] == pytest.approx(300 * 2 ** 0.5)
    sde, sdn = le.ellipse_to_sd(a, b, o)
    assert sde[0] == pytest.approx(300.0) and sdn[0] == pytest.approx(100.0)


def test_ellipse_matches_jitter_covariance():
    from naturenet.environment.jitter_from_argos import sample_argos_ellipse_offsets
    a, b, o = le.sd_to_ellipse([2000.0], [500.0])
    rng = np.random.default_rng(0)
    off = sample_argos_ellipse_offsets(np.repeat(a, 40000), np.repeat(b, 40000), np.repeat(o, 40000), rng=rng)
    dx, dy = off[:, 0], off[:, 1]
    assert np.std(dx) == pytest.approx(2000.0, rel=0.03) and np.std(dy) == pytest.approx(500.0, rel=0.03)


def test_normalize_lc_schemes():
    got = le.normalize_lc(["3", "A", "b", "Z", "x", 1.0], "argos")
    assert list(got.fillna("-")) == ["3", "A", "B", "Z", "-", "1"]
    assert list(le.normalize_lc([3, -1, -2, -9], "smru")) == ["3", "A", "B", "Z"]
    lc = le.normalize_lc(["B", None], "argos", sensor_type=["argos-doppler-shift", "gps"])
    assert list(lc) == ["B", "G"]


def test_assign_priority_and_drop():
    df = pd.DataFrame(dict(uid="a", latitude=[36.0] * 5, longitude=[-122.0] * 5,
                           lc_raw=["B", "B", None, "Z", "3"],
                           sensor_type=["argos-doppler-shift", "argos-doppler-shift", "gps", "argos-doppler-shift",
                                        "argos-doppler-shift"],
                           semi_major_src=[5000.0, np.nan, np.nan, np.nan, np.nan],
                           semi_minor_src=[1000.0, np.nan, np.nan, np.nan, np.nan],
                           err_orient_src=[45.0, np.nan, np.nan, np.nan, np.nan]))
    out, s = le.assign_location_error(df, {})
    assert list(out["err_source"]) == ["ellipse", "lc_table", "gps", "lc_table"]
    assert s["dropped_no_error"] == 1                               # Z dropped
    b = out.iloc[1]
    assert b["err_orient"] == 90.0 and b["semi_major"] > b["semi_minor"]   # emf: east-west major axis for B
    geo = math.sqrt(b["sd_east_m"] * b["sd_north_m"])
    assert geo == pytest.approx(le.radial_quantile_to_sigma(10280.0, 0.68), rel=1e-6)


def test_ssm_se_in_mercator_km():
    df = pd.DataFrame(dict(uid="a", latitude=[60.0], longitude=[0.0], x_se_km=[2.0], y_se_km=[1.0]))
    out, _ = le.assign_location_error(df, dict(ssm_se=dict(x="x_se_km", y="y_se_km")))
    assert out["err_source"].iloc[0] == "ssm_se"
    assert out["sd_east_m"].iloc[0] == pytest.approx(1000.0)        # 2 km * cos 60
    assert out["sd_north_m"].iloc[0] == pytest.approx(500.0)


def test_calibration_recovers_scale():
    rng = np.random.default_rng(1)
    t = pd.date_range("2010-01-01", periods=4000, freq="10min")
    lat = 35 + np.cumsum(rng.normal(0, 1e-4, len(t)))
    lon = -125 + np.cumsum(rng.normal(0, 1e-4, len(t)))
    gps = pd.DataFrame(dict(uid="s1", timestamp=t, latitude=lat, longitude=lon, lc="G"))
    k = np.arange(5, len(t) - 5, 3)
    sd = 3000.0
    dy, dx = rng.normal(0, sd, len(k)), rng.normal(0, sd, len(k))
    ta = t[k] + pd.Timedelta(minutes=2)
    w = 0.2
    alat = lat[k] + w * (lat[k + 1] - lat[k]) + dy / 111195.0
    alon = lon[k] + w * (lon[k + 1] - lon[k]) + dx / (111195.0 * np.cos(np.deg2rad(alat)))
    arg = pd.DataFrame(dict(uid="s1", timestamp=ta, latitude=alat, longitude=alon, lc="A"))
    pairs, table = le.calibrate_lc_table(pd.concat([gps, arg]), max_dt_min=5)
    row = table[table["lc"] == "A"].iloc[0]
    assert row["n"] == len(k)
    assert row["sd_east_m"] == pytest.approx(sd, rel=0.1) and row["sd_north_m"] == pytest.approx(sd, rel=0.1)
    assert row["r68_m"] == pytest.approx(sd * math.sqrt(-2 * math.log(0.32)), rel=0.1)


# --------------------------------------------------------------------------- sources
def _nes_nc(path, n=60, seed=0):
    netCDF4 = pytest.importorskip("netCDF4")
    rng = np.random.default_rng(seed)
    t0 = 732313.0                                        # MATLAB datenum 2005-01-01
    with netCDF4.Dataset(path, "w") as ds:
        ds.TOPPID = "2005001"
        g = ds.createGroup("CURATED_LOCATIONS")
        g.createDimension("n", n)
        g.createDimension("c", 1)
        for v, vals in dict(DATE=t0 + np.arange(n) / 24.0, LAT=36.5 + np.cumsum(rng.normal(0, .02, n)),
                            LON=-130 + np.cumsum(rng.normal(0, .02, n)),
                            SEMI_MAJ_AXIS=np.where(np.arange(n) % 3 == 0, 3000.0, np.nan),
                            SEMI_MIN_AXIS=np.where(np.arange(n) % 3 == 0, 800.0, np.nan),
                            ELLIPSE_ORIENTATION=np.where(np.arange(n) % 3 == 0, 30.0, np.nan)).items():
            x = g.createVariable(v, "f8", ("n",))
            x[:] = vals
        lc = g.createVariable("LOC_CLASS", "S1", ("n", "c"))
        cls = np.array([["G"] if i % 5 == 1 else [["1", "A", "B", "0"][i % 4]] for i in range(n)], dtype="S1")
        lc[:] = cls
        tdr = ds.createGroup("TDR1")
        tdr.createDimension("m", 40)
        for v, vals in dict(DATE=t0 + np.arange(40) / 48.0, MAXDEPTH=rng.uniform(200, 700, 40),
                            DURATION=rng.uniform(900, 1500, 40), BOTT_TIME=rng.uniform(100, 400, 40),
                            PDI=rng.uniform(60, 180, 40)).items():
            x = tdr.createVariable(v, "f8", ("m",))
            x[:] = vals
    return path


def test_nes_netcdf_ingest_and_augment(tmp_path):
    nc = _nes_nc(str(tmp_path / "2005001_TrackTDR_RawCurated.nc"))
    from naturenet.telemetry.marine_sources import read_nes_netcdf
    d = read_nes_netcdf(nc)
    assert d["timestamp"].iloc[0] == pd.Timestamp("2005-01-01") and d["uid"].iloc[0] == "2005001"
    cfg = dict(dataset_id="nes", species="Mirounga angustirostris",
               source=dict(paths=[str(tmp_path / "*_RawCurated.nc")], format="nes_netcdf"),
               location_error=dict(lc_scheme="argos"), out_dir=str(tmp_path / "tele"))
    m = ingest.run(cfg)
    assert m["capabilities"]["location_error"]
    require(m, "augment_location_error")
    tr = ingest.read_tracks(m["tracks"])
    assert set(tr["err_source"]) == {"ellipse", "gps", "lc_table"}
    assert (tr.loc[tr["lc"] == "G", "semi_major"] == 50.0).all()
    # config change -> rerun (not "up to date")
    cfg2 = dict(cfg, location_error=dict(lc_scheme="argos", anisotropy="none"))
    m2 = ingest.run(cfg2)
    assert m2["config_sha"] != m["config_sha"]

    acfg = dict(manifest=os.path.join(cfg["out_dir"], "nes_manifest.json"), out_csv=str(tmp_path / "aug.csv"),
                n_augmented=3, land_rejitter=dict(mask=str(tmp_path / "missing.tif")))
    augment.run(acfg)
    a = pd.read_csv(acfg["out_csv"])
    assert len(a) == 4 * len(tr) and set(a["augmentation_id"]) == {0, 1, 2, 3}
    assert (a["land_jitter_status"] == -1).all()                  # mask missing -> warned, kept
    assert a["uid"].str.endswith("__aug2").sum() == len(tr)
    assert augment.run(acfg) == acfg["out_csv"] + ".json"          # skip when up to date


def test_land_rejitter_skips_gps(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    mask = str(tmp_path / "mask.tif")
    arr = np.ones((100, 100), dtype=np.uint8)
    arr[:, 60:] = 0                                               # land east of lon -129.4
    with rasterio.open(mask, "w", driver="GTiff", height=100, width=100, count=1, dtype="uint8", crs="EPSG:4326",
                       transform=from_origin(-130.0, 37.0, 0.01, 0.01)) as dst:
        dst.write(arr, 1)
    df = pd.DataFrame(dict(uid="a", timestamp=pd.date_range("2010-01-01", periods=4, freq="h"),
                           latitude=36.5, longitude=[-129.6, -129.38, -129.38, -129.6], lc=["1", "A", "G", "1"],
                           semi_major=[8000.0, 8000.0, 50.0, 8000.0], semi_minor=[8000.0, 8000.0, 50.0, 8000.0],
                           err_orient=0.0))
    out, s = augment.land_rejitter(df, dict(mask=mask, water_value=1, skip_lc=["G"]))
    assert out.loc[2, "land_jitter_status"] == -2 and out.loc[2, "longitude"] == -129.38
    assert out.loc[1, "land_jitter_status"] in (1, 2) and out.loc[0, "land_jitter_status"] == 0


def test_movebank_argos_and_species_filter(tmp_path):
    p = tmp_path / "bw.csv"
    n = 30
    pd.DataFrame({"event-id": range(n), "visible": "true",
                  "timestamp": pd.date_range("1999-08-01", periods=n, freq="6h").strftime("%Y-%m-%d %H:%M:%S.000"),
                  "location-long": -122 + np.arange(n) * 0.05, "location-lat": 35.0,
                  "argos:lc": (["B", "0", "A", "1", "Z", "2"] * 5), "sensor-type": "argos-doppler-shift",
                  "individual-taxon-canonical-name": ["Balaenoptera musculus"] * 20 + ["Balaenoptera physalus"] * 10,
                  "tag-local-identifier": "t1", "individual-local-identifier": ["w1"] * 20 + ["f1"] * 10}).to_csv(
        p, index=False)
    cfg = dict(dataset_id="bw", source=dict(paths=[str(p)]), filters=dict(species=["Balaenoptera musculus"]),
               location_error={}, out_dir=str(tmp_path / "t"))
    m = ingest.run(cfg)
    tr = ingest.read_tracks(m["tracks"])
    assert set(tr["uid"]) == {"w1"} and "Z" not in set(tr["lc"]) and (tr["err_source"] == "lc_table").all()


def test_smru_and_dives(tmp_path):
    p = tmp_path / "loc.txt"
    pd.DataFrame(dict(ref="ct1-1-05", d_date=pd.date_range("2016-01-01", periods=10, freq="4h").strftime(
        "%Y-%m-%dT%H:%M:%SZ"), lq=[3, 2, 1, 0, -1, -2, -9, 1, 0, -1], lat=-49.3, lon=70.0 + np.arange(10) * .1,
        semi_major_axis=np.nan, semi_minor_axis=np.nan, ellipse_orientation=np.nan)).to_csv(p, index=False)
    m = ingest.run(dict(dataset_id="ses", source=dict(paths=[str(p)], format="smru_diag"),
                        location_error=dict(lc_scheme="smru"), out_dir=str(tmp_path / "t")))
    tr = ingest.read_tracks(m["tracks"])
    assert len(tr) == 9 and set(tr["lc"]) == {"3", "2", "1", "0", "A", "B"}

    dv = tmp_path / "dive_metrics.csv"
    dd = pd.DataFrame(dict(id="ct1-1-05", date=pd.date_range("2016-01-01", periods=200, freq="30min").strftime(
        "%Y-%m-%d %H:%M:%S"), dive_dur=1200, max_dep=500, dr=np.r_[np.full(100, -0.20), np.full(100, -0.10)]))
    dd.to_csv(dv, index=False)
    man = dives.run(dict(dataset_id="ses_dives", source=dict(paths=[str(dv)], format="smru_dives"),
                         tracks_manifest=os.path.join(str(tmp_path / "t"), "ses_manifest.json"),
                         drift=dict(window_days=1), out_dir=str(tmp_path / "d")))
    dl = pd.read_parquet(man["daily"])
    assert dl["dr_median"].iloc[0] == pytest.approx(-0.2) and dl["dr_median"].iloc[-1] == pytest.approx(-0.1)
    dvs = pd.read_parquet(man["dives"])
    assert dvs["latitude"].notna().sum() > 0 and dvs["duration_s"].iloc[0] == 1200
    assert json.load(open(os.path.join(str(tmp_path / "d"), "ses_dives_dives_manifest.json")))["n_dives"] == 200


def test_nes_tdr_dives(tmp_path):
    nc = _nes_nc(str(tmp_path / "2005001_TrackTDR_Processed.nc"))
    man = dives.run(dict(dataset_id="nesd", source=dict(paths=[nc], format="nes_tdr", group="TDR1"),
                         keep_columns=["PDI"], out_dir=str(tmp_path / "d")))
    d = pd.read_parquet(man["dives"])
    assert len(d) == 40 and d["dive_end"].notna().all() and d["uid"].iloc[0] == "2005001"


def test_smru_drift_columns_rename(tmp_path):
    """slimmingDive drift dives: source.columns renames (ref, Date, NDE) before the SMRU mapping."""
    import pandas as pd
    from naturenet.telemetry import dives
    p = tmp_path / "drift.csv"
    pd.DataFrame(dict(ref=["s1"] * 4, Date=pd.date_range("2016-02-01", periods=4, freq="12h").strftime("%Y-%m-%dT%H:%M:%SZ"),
                      NDE=[-0.1, -0.2, 0.05, 0.1], DIVE_DUR=[600] * 4, MAX_DEP=[300] * 4,
                      lat=[-49.0] * 4, lon=[70.0] * 4)).to_csv(p, index=False)
    m = dives.run(dict(dataset_id="d", out_dir=str(tmp_path / "o"),
                       source=dict(paths=[str(p)], format="smru_dives",
                                   columns=dict(ref="id", Date="date", NDE="dr", DIVE_DUR="dive_dur", MAX_DEP="max_dep")),
                       drift=dict(window_days=1)))
    d = pd.read_parquet(m["dives"])
    assert d["drift_rate"].tolist() == [-0.1, -0.2, 0.05, 0.1]
    daily = pd.read_parquet(m["daily"])
    assert len(daily) == 2 and abs(daily["dr_median"].iloc[0] + 0.15) < 1e-9


def test_nes_animal_table_and_audit_groups(tmp_path):
    netCDF4 = pytest.importorskip("netCDF4")
    from naturenet.telemetry import audit
    from naturenet.telemetry.marine_sources import main as ms_main
    spec = {"2005001": dict(Animal_ID="A1", Animal_OtherDeployments="2005001, 2006010", Deployment_Trip="PB"),
            "2006010": dict(Animal_ID="A1", Animal_OtherDeployments="2005001, 2006010", Deployment_Trip="PM"),
            "2007003": dict(Animal_ID=77.0, Deployment_Trip="PB"),
            "2008004": {"Animal_ID": 77.0, "Deployment_Trip": "PB", "Deployment_Manipulation?": "Y"},
            "2009005": {}}
    for u, at in spec.items():
        with netCDF4.Dataset(str(tmp_path / f"{u}_TrackTDR_Processed.nc"), "w") as ds:
            for k, v in at.items():
                ds.setncattr(k, v)
    out = str(tmp_path / "animals.csv")
    ms_main(["animals", str(tmp_path / "*_Processed.nc"), "--out", out])
    d = pd.read_csv(out, dtype=str).set_index("uid")
    assert d["group_id"].to_dict() == {"2005001": "nes2005001", "2006010": "nes2005001", "2007003": "nes2007003",
                                       "2008004": "nes2007003", "2009005": "nes2009005"}
    assert d.loc["2006010", "trip"] == "PM" and d.loc["2008004", "manipulated"] == "Y"
    tr = pd.DataFrame(dict(uid=list(spec) + ["2010001"], group_id=pd.NA, latitude=1.0))
    g = audit.apply_group_map(tr, dict(map_csv=out, exclude=dict(manipulated=["Y"])))
    assert "2008004" not in set(g["uid"]) and g.set_index("uid").loc["2010001", "group_id"] == "2010001"
    with pytest.raises(SystemExit):
        ms_main(["animals", str(tmp_path / "none*.nc"), "--out", out])
