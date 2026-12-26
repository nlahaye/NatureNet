"""Known-answer checks for the reward features, state diagnostics and clustering levels (synthetic scenes)."""
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rasterio")
zarr = pytest.importorskip("zarr")
pytest.importorskip("sklearn")

from naturenet.environment import state_cube, state_diagnostics as sd  # noqa: E402
from naturenet.models.ssf import build_issf, choice_features as cf, cluster_levels, run_choice_benchmark as rb  # noqa: E402

CH = ["ndvi", "snow", "elevation", "slope", "road_dist_km_all"]


def test_sun_and_familiarity():
    t = pd.to_datetime(["2010-06-21 20:00", "2010-06-21 08:00", "2010-12-21 20:00"])
    e = cf.sun_elevation([55.0] * 3, [-120.0] * 3, t)                      # solar noon / midnight at 120 W
    assert abs(e[0] - 58.4) < 1 and e[1] < -9 and abs(e[2] - 11.6) < 1
    assert cf.dark_fraction([55.0], [-120.0], ["2010-12-21 04:00"], ["2010-12-21 12:00"])[0] == 1
    fixes = pd.DataFrame(dict(uid="a", timestamp=pd.date_range("2010-01-01", periods=100, freq="D"), latitude=50.0,
                              longitude=-115 + 0.001 * np.arange(100)))
    tab = pd.DataFrame(dict(stratum_id=[0, 0, 1, 1, 2, 2], uid="a", latitude=[50, 51] * 3, longitude=-115.0,
                            time_start=pd.to_datetime(["2010-01-20"] * 2 + ["2010-03-01"] * 2 + ["2010-04-09"] * 2)))
    n, d = cf.familiarity(tab, fixes, radius_km=1.0, lag_days=7, min_history_days=30)
    assert n[0] == n[1] == d[0] == d[1] == 0                               # not enough history: no information
    assert np.isclose(n[2], np.log1p(14)) and n[3] == 0 and d[2] < d[3]    # 14 daily fixes within 1 km (0.0715 km apart)
    before = cf.familiarity(tab, fixes[fixes["timestamp"] <= "2010-02-22"], 1.0, 7, 30)
    assert np.array_equal(n[2:4], before[0][2:4])                          # later fixes never enter


def test_variance_parts_and_eta():
    c, m, y = (v.ravel() for v in np.meshgrid(np.arange(20), np.arange(1, 13), np.arange(2000, 2005), indexing="ij"))
    d = pd.DataFrame(dict(cell=c, month=m, year=y, t=m * 100 + y, elevation=c * 1.0, snow=np.cos(m / 2.0), gap=y * 1.0,
                          state=c // 5 + 10 * (y > 2002)))
    v = sd.variance_parts(d, ["elevation", "snow", "gap"]).set_index("variable")
    assert np.isclose(v.loc["elevation", "place"], 1) and np.isclose(v.loc["snow", "season"], 1)
    assert np.isclose(v.loc["gap", "year"], 1)
    assert v.loc["STATE", "season"] < 1e-9 and v.loc["STATE", ["place", "year", "place_year"]].min() > 0.05
    assert np.allclose(v.drop(columns=[]).sum(axis=1), 1)
    assert np.isclose(sd.eta2(d[["elevation"]], d["cell"])[0], 1)
    row, _ = sd.turnover(d.assign(t=(d.year - 2000) * 12 + d.month), ["elevation"])
    assert np.isclose(row["change_rate_new_year"], 0.25) and row["change_rate_other"] == 0


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Animals that prefer 900 m; states that only know NDVI and snow, so they carry nothing about the preference."""
    import rasterio
    tmp = tmp_path_factory.mktemp("w")
    rng = np.random.default_rng(0)
    H, W, res = 60, 80, 0.01
    yy, xx = np.mgrid[0:H, 0:W]
    elev = 1000 + 700 * np.sin(xx / 5) * np.cos(yy / 6)
    rows = []
    for t, day in enumerate(pd.date_range("2009-12-01", "2011-06-01", freq="8D")):
        snow = np.full((H, W), 0.5 + 0.5 * np.cos(2 * np.pi * day.day_of_year / 365), np.float32)
        ndvi = (0.5 + 0.3 * np.sin(yy / 9) - 0.3 * snow).astype(np.float32)
        a = np.stack([ndvi, snow, elev, np.abs(np.cos(xx / 5)), xx * 0.7]).astype(np.float32)
        p = str(tmp / f"s_t{t}.zarr")
        z = zarr.open_array(p, mode="w", shape=a.shape, chunks=a.shape, dtype="f4")
        z[...] = a
        lab = (np.digitize(ndvi, [0.2, 0.4, 0.6]) * 3 + np.digitize(snow, [0.3, 0.7])).astype(np.float32) / 1000
        with rasterio.open(tmp / f"s_t{t}.zarr.lab.tif", "w", driver="GTiff", height=H, width=W, count=1, dtype="float32") as d:
            d.write(lab, 1)
        rows.append(dict(t=t, date=day, path=p, complete=True))
    pd.DataFrame(rows).to_csv(tmp / "idx.csv", index=False)
    json.dump(dict(channels=CH, static_channels=["elevation", "slope", "road_dist_km_all"], fill_value=-9999.0,
                   grid=dict(lon_bounds=[-115, -115 + W * res], lat_bounds=[50, 50 + H * res], res_deg=res, shape=[H, W])),
              open(tmp / "meta.json", "w"))
    tr = []
    for u in range(8):
        la, lo = 50.3 + rng.normal(0, .05), -114.6 + rng.normal(0, .05)
        for k, tt in enumerate(pd.date_range("2010-01-01", periods=500, freq="8h")):
            tr.append((f"a{u}", f"g{u}", tt, la, lo))
            ca, co = la + rng.normal(0, .012, 12), lo + rng.normal(0, .02, 12)
            ca, co = np.clip(ca, 50.02, 50.58), np.clip(co, -114.98, -114.22)
            e = elev[((50.6 - ca) / res).astype(int), ((co + 115) / res).astype(int)]
            w = np.exp(-((e - 900) / 250) ** 2)
            j = rng.choice(12, p=w / w.sum()) if w.sum() > 1e-6 else 0
            la, lo = ca[j], co[j]
    pd.DataFrame(tr, columns=["uid", "group_id", "timestamp", "latitude", "longitude"]).to_csv(tmp / "mv.csv", index=False)
    json.dump(dict(dataset_id="syn", capabilities=dict(georeferenced_locations=True, timestamps=True,
                   ordered_trajectories=True)), open(tmp / "m.json", "w"))
    env = dict(scene_index_csv=str(tmp / "idx.csv"), env_meta_json=str(tmp / "meta.json"), mode="past_only", max_age_days=32)
    states = dict(template=str(tmp / "s_t{t}.zarr.lab.tif"), scale=1000)
    m = build_issf.run(dict(manifest=str(tmp / "m.json"), movement_csv=str(tmp / "mv.csv"), n_alt=8, max_dt_h=9.6,
                            environment=dict(env, channels=["ndvi", "snow", "elevation"], states=states), out_dir=str(tmp / "c")))
    assert m["n_strata"] > 3000
    man = cf.run(dict(manifest=str(tmp / "c" / "syn_issf_manifest.json"), environment=env,
                      channels=["slope", "road_dist_km_all", "nope"], square=["elevation"], log=["road_dist_km_all"], tpi_km=3,
                      familiarity=dict(movement_csv=str(tmp / "mv.csv"), lag_days=3, min_history_days=20),
                      out_dir=str(tmp / "r")))
    cube = state_cube.run(dict(env, states=states, tables=[man["choices"]], n_random=300, n_used=300, every=2, workers=2,
                               out=str(tmp / "cube.parquet")))
    return tmp, man, cube, states


def test_features_and_benchmark(world):
    tmp, man, _, _ = world
    d = pd.read_parquet(man["choices"])
    assert {"slope", "elevation_sq", "tpi", "climb_abs", "dark", "fam_log_n", "road_dist_km_all_log", "t"} <= set(d)
    assert d.groupby("stratum_id")[["dark", "season_sin"]].nunique().max().max() == 1
    assert man["reward_features"]["unknown_channels"] == ["nope"]
    s = rb.run(dict(manifest=str(tmp / "r" / "syn_issf_manifest.json"), group_col="uid", n_folds=4, l2=1.0,
                    groups=dict(move=["sl", "log_sl", "cos_ta"], env=["ndvi", "snow", "elevation"], curve=["elevation_sq"],
                                gone=["harvest"], season=dict(features=["elevation"], context=["season_sin"],
                                                              interactions={"elevation": ["season_sin"]})),
                    models=dict(move=dict(groups=["move"]), base=dict(groups=["move", "env"]),
                                curve=dict(groups=["move", "env", "curve"]), season=dict(groups=["move", "env", "season"]),
                                gone=dict(groups=["move", "env", "gone"])),
                    baseline="move", comparisons=[["curve", "base"], ["season", "base"]], bootstrap=dict(n=200),
                    out_dir=str(tmp / "b")))
    assert "gone" not in s["models"]                                        # identical to base without its group
    c = s["comparisons"]
    assert c["curve_vs_base"]["ci95"][0] > 0.02                              # a preferred elevation, not a trend
    assert abs(c["season_vs_base"]["gain"]) < 0.005


def test_diagnostics_and_levels(world):
    tmp, man, cube, states = world
    r = sd.run(dict(cube=cube, states=states, env_meta_json=str(tmp / "meta.json"), tables={"syn": man["choices"]},
                    n_patch_scenes=3, out_dir=str(tmp / "d")))
    assert r["states_used"] <= 12 and r["share_with_state"] == 1
    r2 = pd.read_csv(tmp / "d" / "channel_r2.csv").query("group == 'all'").set_index("variable")["r2"]
    k = pd.read_csv(tmp / "d" / "choice_r2.csv").set_index("variable")["kept_by_state"]
    assert r2["snow"] > 0.8 and r2["elevation"] < 0.2 and k["elevation"] < 0.1
    v = pd.read_csv(tmp / "d" / "variance_parts.csv").query("group == 'random'").set_index("variable")
    assert v.loc["elevation", "place"] > 0.999 and v.loc["snow", "season"] > 0.8
    assert (pd.read_csv(tmp / "d" / "patches.csv").query("cells == 1")["same_state"] > 0.5).all()
    cfg = dict(cube=cube, tables={"syn": dict(choices=man["choices"])}, targets=["elevation", "ndvi", "snow"],
               blocks=dict(raw="all_channels", core=["elevation"], emb="emb_*"), k=dict(active="active", k60=60), sub=5,
               out_dir=str(tmp / "l"))
    kc = pd.read_csv(cluster_levels.run(cfg)).set_index(["labelling", "variable"])["r2"]
    assert kc["core_k60", "elevation"] > 0.98 > kc["raw_k60", "elevation"] > kc["state", "elevation"]
    assert kc["raw_sub", "elevation"] > kc["state", "elevation"] + 0.2      # an extra layer recovers part of it
    lv = pd.read_parquet(tmp / "l" / "syn_levels.parquet")
    assert not [c for c in lv if "emb" in c] and lv["elevation__state"].notna().mean() > 0.9
    s = rb.run(dict(manifest=str(tmp / "r" / "syn_issf_manifest.json"), group_col="uid", n_folds=4, l2=1.0,
                    join=[dict(path=str(tmp / "l" / "syn_levels.parquet"), keys=["stratum_id", "alt_id"])],
                    models=dict(move=["sl"], lv=["sl", "elevation__core_k60"], st=["sl", "elevation__state"],
                                env=["sl", "elevation"]), baseline="move", bootstrap=dict(n=50), out_dir=str(tmp / "b2")))
    g = {m: s["models"][m]["vs_move"]["gain"] for m in ("lv", "st", "env")}
    assert abs(g["lv"] - g["env"]) < 0.004 and g["st"] < g["env"] / 2 + 0.002


def test_trained_child_labels(world):
    """Child labels from a second feature file are one more labelling; feature files can be a list."""
    tmp, man, cube, _ = world
    rng = np.random.default_rng(0)
    cut = pd.read_parquet(cube)["elevation"].median()

    def features(src, name):
        d = pd.read_parquet(src).drop_duplicates(["t", "row", "col"])
        k = d[["t", "row", "col"]]
        e = k.assign(state_check=d["state"], **{f"emb_{i}": rng.normal(size=len(d)) for i in range(3)})
        c = k.assign(state_check=d["state"], child=(d["state"].fillna(0) * 5 + (d["elevation"] > cut)).astype(int))
        for n, f in (("emb", e), ("child", c)):
            f.to_parquet(tmp / f"{name}_{n}.parquet", index=False)
        return [str(tmp / f"{name}_{n}.parquet") for n in ("emb", "child")]

    cfg = dict(cube=cube, cube_features=features(cube, "cube"), labels=dict(child="child", gone="nope"),
               tables={"syn": dict(choices=man["choices"], features=features(man["choices"], "syn"))},
               targets=["elevation", "snow"], blocks=dict(raw="all_channels", emb="emb_*"), k={}, sub=5,
               out_dir=str(tmp / "lc"))
    kc = pd.read_csv(cluster_levels.run(cfg)).set_index(["labelling", "variable"])["r2"]
    assert set(kc.index.get_level_values(0)) == {"state", "child", "raw_sub", "emb_sub"}
    assert kc["child", "elevation"] > kc["state", "elevation"] + 0.2 > kc["emb_sub", "elevation"]
    assert kc["raw_sub", "snow"] > 0.5                                   # the label column is not a clustered channel
    lv = pd.read_parquet(tmp / "lc" / "syn_levels.parquet")
    assert {"elevation__child", "elevation__emb_sub"} <= set(lv) and lv["elevation__child"].notna().mean() > 0.9
    import json
    assert "child" not in json.load(open(tmp / "lc" / "levels.json"))["blocks"]["raw"]
