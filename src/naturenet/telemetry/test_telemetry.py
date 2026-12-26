"""Unit / contract tests for naturenet.telemetry (synthetic Movebank-style data; no network)."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from naturenet.telemetry import audit, env_coverage, ingest, overlap, splits
from naturenet.telemetry.schema import CapabilityError, require


def _movebank_csv(path, n_ind=6, n=200, seed=0, lon0=-116.0, lat0=52.0, species="Canis lupus"):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_ind):
        t = pd.Timestamp("2010-01-01") + pd.to_timedelta(np.cumsum(rng.choice([2, 2, 2, 4], n)), unit="h")
        lat = lat0 + np.cumsum(rng.normal(0, 0.01, n))
        lon = lon0 + np.cumsum(rng.normal(0, 0.01, n))
        for k in range(n):
            rows.append({"event-id": len(rows), "visible": "true", "timestamp": t[k].strftime("%Y-%m-%d %H:%M:%S.000"),
                         "location-long": lon[k], "location-lat": lat[k], "sensor-type": "gps",
                         "individual-taxon-canonical-name": species, "tag-local-identifier": f"t{i}",
                         "individual-local-identifier": f"ind{i}", "manually-marked-outlier": ""})
    df = pd.DataFrame(rows)
    df.loc[5, "visible"] = "false"
    df.loc[7, "location-lat"] = np.nan
    df.loc[9, "location-lat"] = df.loc[9, "location-lat"] + 5     # speed spike
    df.to_csv(path, index=False)
    return path


@pytest.fixture()
def wolves(tmp_path):
    src = _movebank_csv(tmp_path / "wolves.csv")
    cfg = dict(dataset_id="wolves", species="Canis lupus", source=dict(paths=[str(src), str(tmp_path / "nope.csv")]),
               groups=dict(column="tag-local-identifier"),
               capabilities=dict(georeferenced_locations=True, timestamps=True, ordered_trajectories=True,
                                 group_ids=True),
               out_dir=str(tmp_path / "tele"))
    m = ingest.run(cfg)
    return tmp_path, cfg, m


def test_ingest_manifest_and_skip(wolves, capsys):
    tmp, cfg, m = wolves
    assert m["summary"]["n_individuals"] == 6
    assert m["capabilities"]["ordered_trajectories"]
    assert m["missing_sources"] == [str(tmp / "nope.csv")]
    rep = json.load(open(os.path.join(cfg["out_dir"], "wolves_ingest_report.json")))
    steps = {s["step"]: s["dropped"] for s in rep["filters"]}
    assert steps["movebank_invisible"] == 1 and steps["missing_time_or_coords"] == 1
    ingest.run(cfg)
    assert "up to date" in capsys.readouterr().out


def test_capability_gate(wolves):
    _, _, m = wolves
    require(m, "fit_trajectory_irl")
    with pytest.raises(CapabilityError):
        require(m, "fit_choice_model")
    with pytest.raises(CapabilityError):
        require(dict(dataset_id="wa", capabilities=dict(choice_sets=True)), "evaluate_spatial_rollouts")


def test_audit_outputs(wolves):
    tmp, cfg, m = wolves
    out = tmp / "audit"
    acfg = dict(manifest=os.path.join(cfg["out_dir"], "wolves_manifest.json"), out_dir=str(out),
                qc=dict(max_speed_kmh=30), timesteps_h=[2, 4], grid_res_deg=[0.005, 0.02], plots=False,
                export=dict(timestep_h=2, path=str(tmp / "mv.csv")))
    s = audit.run(acfg)
    assert s["n_speed_outliers"] >= 1
    feas = pd.read_csv(out / "timestep_feasibility.csv")
    assert feas.loc[feas.timestep_h == 2, "on_schedule_frac"].iloc[0] > 0.5
    gs = pd.read_csv(out / "grid_steps.csv")
    fine, coarse = gs[gs.grid_res_deg == 0.005], gs[gs.grid_res_deg == 0.02]
    assert fine["multi_cell_frac"].iloc[0] >= coarse["multi_cell_frac"].iloc[0]
    mv = pd.read_csv(tmp / "mv.csv")
    assert list(mv.columns[:4]) == ["uid", "timestamp", "latitude", "longitude"]
    mv["timestamp"] = pd.to_datetime(mv["timestamp"])
    dt = mv.groupby("uid")["timestamp"].diff().dropna()
    assert (dt >= pd.Timedelta(hours=2)).all()
    assert m["capabilities"]["group_ids"]


def test_overlap_and_splits(wolves):
    tmp, cfg, m = wolves
    src_b = _movebank_csv(tmp / "caribou.csv", n_ind=4, seed=3, lon0=-116.02, species="Rangifer tarandus")
    cb = dict(cfg, dataset_id="caribou", source=dict(paths=[str(src_b)]), out_dir=str(tmp / "tele_b"))
    ingest.run(cb)
    s = overlap.run(dict(manifests=dict(w=os.path.join(cfg["out_dir"], "wolves_manifest.json"),
                                        c=os.path.join(cb["out_dir"], "caribou_manifest.json")),
                         pairs=[["w", "c"]], grid_res_deg=0.05, encounter=dict(max_km=[1, 5], max_dt_h=2),
                         out_dir=str(tmp / "ov")))
    p = s["pairs"]["w__c"]
    assert p["periods_both_tracked"] >= 1
    assert p["encounters_by_radius_km"]["5"]["n"] >= p["encounters_by_radius_km"]["1"]["n"]
    # splits: packs kept together and NatureNet fold id format
    mv = tmp / "mv_all.csv"
    tr = ingest.read_tracks(m["tracks"])
    tr = tr.assign(group_id=tr["uid"].map(lambda u: "packA" if u in ("ind0", "ind1") else u))
    tr.to_csv(mv, index=False)
    man = splits.run(dict(movement_csv=str(mv), df_run_uid="w2h", n_folds=3, fold_seeds=[0, 1],
                          folds_dir=str(tmp / "folds"), temporal=dict(n_blocks=3)))
    folds = json.load(open(man["folds"]["0"]["path"]))
    assert sorted(sum(folds, [])) == sorted(f"w2h_ind{i}" for i in range(6))
    assert any({"w2h_ind0", "w2h_ind1"} <= set(f) for f in folds)
    from naturenet.models.irl.swirl_data import fold_indices
    groups = np.array([f"w2h_ind{i}" for i in range(6)])
    assert len(fold_indices(groups, folds)) == 3


def test_env_coverage(wolves):
    tmp, cfg, m = wolves
    pm = tmp / "pm.csv"
    pd.DataFrame([dict(product="NDVI", granule_id="g1", time_start="2009-12-20", time_end="2010-01-05", lon_min=-120,
                       lon_max=-110, lat_min=50, lat_max=55, path="x", status="ok"),
                  dict(product="NDVI", granule_id="g2", time_start="2010-01-05", time_end="2010-01-21", lon_min=-120,
                       lon_max=-110, lat_min=50, lat_max=55, path="x", status="failed")]).to_csv(pm, index=False)
    s = env_coverage.run(dict(telemetry=dict(w=os.path.join(cfg["out_dir"], "wolves_manifest.json")),
                              product_manifests=[str(pm)],
                              products=dict(NDVI=dict(kind="composite", window_days=16),
                                            LC=dict(kind="epoch", epoch_years=[2015], max_epoch_gap_years=2),
                                            DEM=dict(kind="static")),
                              out_dir=str(tmp / "cov")))
    cov = pd.read_csv(tmp / "cov" / "coverage_w.csv").set_index("product")
    assert 0 < cov.loc["NDVI", "both_frac"] < 1
    assert cov.loc["LC", "time_frac"] == 0
    assert s["products"]["NDVI"]["future_information"] == "within_window"


def test_env_coverage_snapshot_and_latest_before():
    from naturenet.telemetry import env_coverage as ec
    fixes = pd.DataFrame(dict(latitude=[52.0, 52.0], longitude=[-116.0, -116.0],
                              timestamp=pd.to_datetime(["2003-06-01", "2014-06-01"])))
    g = pd.DataFrame(dict(status=["ok", "ok"], time_start=pd.to_datetime(["2000-01-01", "2015-01-01"]),
                          time_end=pd.to_datetime(["2000-12-31", "2015-12-31"]), lon_min=-125.0, lon_max=-110.0,
                          lat_min=49.0, lat_max=60.0))
    nearest = dict(kind="epoch", epoch_years=[2000, 2015], max_epoch_gap_years=2)
    latest = dict(nearest, select="latest_before", max_epoch_gap_years=5)
    assert ec.fix_coverage(fixes, g, nearest)[0].tolist() == [False, True]
    assert ec.fix_coverage(fixes, g, latest)[0].tolist() == [True, False]       # 2014 -> 2000 epoch: 14 y gap
    snap = dict(kind="snapshot")
    assert ec.fix_coverage(fixes, g.iloc[:1], snap)[2].all() and ec.future_information(snap) == "snapshot"
    assert ec.future_information(dict(kind="epoch", future_information="none")) == "none"


def test_missing_manifest_warns_and_writes_nothing(tmp_path, capsys):
    from naturenet.telemetry import audit
    od = tmp_path / "audit"
    assert audit.run(dict(manifest=str(tmp_path / "none_manifest.json"), out_dir=str(od))) is None
    assert "manifest not found, skipping" in capsys.readouterr().out
    assert not od.exists()


def test_missing_source_lists_folder(tmp_path, capsys):
    from naturenet.telemetry import ingest
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "Mountain_caribou_in_British_Columbia-gps.csv").write_text("x")
    want = str(tmp_path / "raw" / "Mountain caribou in British Columbia-gps.csv")
    assert ingest.run(dict(dataset_id="c", out_dir=str(tmp_path / "o"), source=dict(paths=[want]))) is None
    out = capsys.readouterr().out
    assert "Mountain_caribou_in_British_Columbia-gps.csv" in out and "telemetry source not found" in out


def test_env_coverage_date_only_end_and_vector_bbox(tmp_path):
    """Daily granules end at midnight of their date (whole day counts); vector granules get a bbox from the file."""
    from naturenet.telemetry import env_coverage as ec
    import geopandas as gpd
    from shapely.geometry import LineString
    roads = tmp_path / "NRN_AB_17_0_en.gpkg"
    gpd.GeoDataFrame(geometry=[LineString([(-118, 51), (-114, 53)])], crs="EPSG:4326").to_file(roads, layer="ROADSEG")
    pm = tmp_path / "pm.csv"
    pd.DataFrame([dict(product="SNOW", granule_id="d1", time_start="2005-03-17", time_end="2005-03-17",
                       lon_min=-125, lon_max=-110, lat_min=49, lat_max=60, path="x", status="ok"),
                  dict(product="NRN", granule_id="r", time_start=None, time_end=None, lon_min=None, lon_max=None,
                       lat_min=None, lat_max=None, path=str(roads), status="exists")]).to_csv(pm, index=False)
    g = ec.load_product_manifests([str(pm)])
    fixes = pd.DataFrame(dict(latitude=[52.0, 52.0], longitude=[-116.0, -116.0],
                              timestamp=pd.to_datetime(["2005-03-17 14:00", "2005-03-18 01:00"])))
    assert ec.fix_coverage(fixes, g[g["product"] == "SNOW"], dict(kind="daily"))[2].tolist() == [True, False]
    r = g[g["product"] == "NRN"].iloc[0]
    assert (r.lon_min, r.lon_max, r.lat_min, r.lat_max) == (-118.0, -114.0, 51.0, 53.0)
    assert ec.fix_coverage(fixes, g[g["product"] == "NRN"], dict(kind="snapshot"))[2].all()


def test_splits_wait_for_preprocessing(tmp_path, capsys):
    """No action files yet (preprocessing unfinished) -> warning, no folds file, so the launcher retries."""
    import pandas as pd
    from naturenet.telemetry import splits
    mv = tmp_path / "mv.csv"
    pd.DataFrame(dict(uid=["a", "a", "b", "b", "c", "c"], timestamp=pd.date_range("2010-01-01", periods=6, freq="8h"),
                      latitude=55.0, longitude=-120.0)).to_csv(mv, index=False)
    cfg = dict(movement_csv=str(mv), df_run_uid="car_8h", n_folds=5, fold_seeds=[0], group_by="group_id",
               actions_glob=str(tmp_path / "pp" / "car_8h_*_actions.pkl"), folds_dir=str(tmp_path / "folds"))
    assert splits.run(cfg) is None
    assert "preprocessing has not finished" in capsys.readouterr().out
    assert not list((tmp_path / "folds").glob("*.json"))
    (tmp_path / "pp").mkdir()
    for u in "abc":
        (tmp_path / "pp" / f"car_8h_{u}_actions.pkl").write_bytes(b"x")
    splits.run(cfg)
    assert list((tmp_path / "folds").glob("folds_3_seed0.json"))


def test_chain_schedule_keeps_collars_on_another_schedule():
    t0 = pd.Timestamp("2010-01-01T01:00Z")
    rows = [("c7", t0 + pd.Timedelta(hours=7 * k)) for k in range(60)]                   # 7 h collar, 8 h export
    rows += [("c24", t0 + pd.Timedelta(hours=24 * k)) for k in range(20)]                # daily: no 8 h steps
    rows += [("c05", t0 + pd.Timedelta(minutes=30 * k)) for k in range(16 * 10 + 1)]     # sub-sampled to 8 h
    rows += [("gap", t0 + pd.Timedelta(hours=8 * k + (3 if k >= 10 else 0))) for k in range(20)]   # 11 h hole
    df = pd.DataFrame(rows, columns=["uid", "timestamp"]).assign(latitude=55.0, longitude=-121.0)
    out = audit.chain_schedule(df, 8, 0.2)
    dt = out.groupby("uid")["timestamp"].diff().dt.total_seconds().div(3600)
    assert (out["uid"] == "c7").sum() == 60 and "c24" not in set(out["uid"])
    assert (out["uid"] == "c05").sum() == 11
    assert dt[out["uid"] == "gap"].max() == 11 and (dt.dropna().between(6.4, 9.6) | (dt.dropna() == 11)).all()
    c7 = df[df["uid"] == "c7"].assign(timestamp=lambda d: d["timestamp"].dt.tz_localize(None))
    slots = audit.regularize(c7, 8, 0.2)["timestamp"].diff().dt.total_seconds().div(3600)
    assert slots.max() > 9.6                                                             # what fixed slots did


def test_chain_runs_are_never_closer_than_a_step():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 3000, 900))
    runs = audit._chains(t, 8, 0.2)
    ends = [(t[a[-1]], t[b[0]]) for a, b in zip(runs, runs[1:])]
    assert runs and all(b - a > 9.6 for a, b in ends)
    assert all(((np.diff(t[r]) >= 6.4 - 1e-5) & (np.diff(t[r]) <= 9.6 + 1e-5)).all() for r in runs)
