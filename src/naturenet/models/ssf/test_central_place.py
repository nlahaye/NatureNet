"""iSSF for central-place foragers: land alternatives, homing terms, null-year control, purged folds, replicas."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from naturenet.models.ssf import build_issf, pool_replicas, run_choice_benchmark
from naturenet.models.ssf.candidates import bearings_and_steps, destination
from naturenet.models.ssf.choice_sets import drop_unavailable_alternatives, validate

zarr = pytest.importorskip("zarr")
LON, LAT, RES, NY, NX = -140.0, 50.0, 0.25, 80, 80        # 20 x 20 deg; land east of -122
YEARS = (2005, 2006, 2007)


def _world(d, seed=0):
    """Yearly eddy fields: same geography, different ocean each year."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:NY, 0:NX]
    land = xx >= 72
    rows, fields = [], {}
    t = 0
    for y in YEARS:
        ph = rng.uniform(0, 2 * np.pi, 4)
        f = sum(np.sin(2 * np.pi * (yy * np.cos(a) + xx * np.sin(a)) / w + p)
                for a, w, p in zip((0.3, 1.2, 2.1, 2.9), (9, 11, 13, 10), ph)).astype(np.float32)
        for day in pd.date_range(f"{y}-03-01", periods=70):
            a = np.stack([f, (xx / 10).astype(np.float32)])
            a[:, land] = -9999.0
            p = os.path.join(d, f"s_t{t}.zarr")
            zarr.save_array(p, a)
            rows.append(dict(t=t, date=str(day.date()), path=p, complete=True))
            t += 1
        fields[y] = f
    pd.DataFrame(rows).to_csv(os.path.join(d, "idx.csv"), index=False)
    json.dump(dict(channels=["sst", "depth"], static_channels=["depth"], fill_value=-9999.0,
                   grid=dict(lon_bounds=[LON, LON + NX * RES], lat_bounds=[LAT - NY * RES, LAT], res_deg=RES,
                             shape=[NY, NX])), open(os.path.join(d, "meta.json"), "w"))
    return fields, land


def _tracks(fields, land, n_seals=24, beta=1.5, home=0.03, seed=1):
    """Daily steps chosen among 60 proposals by sst (beta) and, after day 30, by closeness to home."""
    rng = np.random.default_rng(seed)
    out = []
    for s in range(n_seals):
        y = YEARS[s % len(YEARS)]
        la, lo = 40.0 + rng.uniform(-3, 3), -123.0
        h0, brg = (la, lo), rng.uniform(np.pi, 2 * np.pi)
        for k, day in enumerate(pd.date_range(f"{y}-03-02", periods=60)):
            out.append(dict(uid=f"{y}{s:03d}", timestamp=day, latitude=la, longitude=lo, group_id=f"g{s // 2}"))
            sl, ta = rng.gamma(4, 15, 60), rng.vonmises(0, 1.0, 60)
            a, b = destination(la, lo, brg + ta, sl)
            r, c = np.floor((LAT - a) / RES).astype(int), np.floor((b - LON) / RES).astype(int)
            ok = (r >= 0) & (r < NY) & (c >= 0) & (c < NX)
            ok[ok] &= ~land[r[ok], c[ok]]
            u = np.full(60, -np.inf)
            dh = np.array([bearings_and_steps(np.array([h0[0], q]), np.array([h0[1], w]))[0][0] for q, w in zip(a, b)])
            u[ok] = beta * fields[y][r[ok], c[ok]] - (home * dh[ok] if k > 30 else 0)
            if not ok.any():
                break
            j = int(np.argmax(u + rng.gumbel(size=60)))
            brg = bearings_and_steps(np.array([la, a[j]]), np.array([lo, b[j]]))[1][0]
            la, lo = a[j], b[j]
    return pd.DataFrame(out)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("w"))
    fields, land = _world(d)
    tr = _tracks(fields, land)
    rng = np.random.default_rng(5)
    aug = [tr]
    for k in (1, 2, 3):
        a = tr.copy()
        a["uid"] = a["uid"] + f"__aug{k}"
        a[["latitude", "longitude"]] += rng.normal(0, 0.03, (len(a), 2))
        aug.append(a)
    pd.concat(aug).to_csv(os.path.join(d, "mv.csv"), index=False)
    m = dict(dataset_id="toy", capabilities=dict(georeferenced_locations=True, timestamps=True,
                                                 ordered_trajectories=True))
    json.dump(m, open(os.path.join(d, "man.json"), "w"))
    uids = tr["uid"].unique()
    pd.DataFrame(dict(uid=uids, trip=["PM" if i % 2 else "PB" for i in range(len(uids))])).to_csv(
        os.path.join(d, "animals.csv"), index=False)
    cfg = dict(manifest=os.path.join(d, "man.json"), movement_csv=os.path.join(d, "mv.csv"), n_alt=15, max_dt_h=30,
               central_place=True, out_dir=os.path.join(d, "issf"),
               environment=dict(scene_index_csv=os.path.join(d, "idx.csv"), env_meta_json=os.path.join(d, "meta.json"),
                                mode="past_only", max_age_days=1, sample_time="start",
                                channels=["sst", "depth", "nope"], null_year=dict(max_age_days=2)),
               context=dict(pm=dict(uid_csv=os.path.join(d, "animals.csv"), column="trip", values=["PM"]),
                            pm_day=dict(product=["pm", "trip_day"])))
    return d, cfg, build_issf.run(cfg), tr


def test_table_columns(built):
    d, cfg, man, tr = built
    t = pd.read_csv(man["choices"], dtype={"uid": str})
    assert man["dropped_columns"] == ["nope"] and "sst__nullyr" in t and "depth__nullyr" not in t
    assert not t["uid"].str.contains("__aug").any() and t["uid"].nunique() == tr["uid"].nunique()
    assert (t["trip_day"] >= 0).all() and t.groupby("stratum_id")["trip_day"].nunique().max() == 1
    first = tr.groupby("uid").first()
    r = t[(t["chosen"] == 1)].iloc[10]
    f = first.loc[r["uid"]]
    assert r["d_home_km"] == pytest.approx(bearings_and_steps(np.array([f["latitude"], r["latitude"]]),
                                                             np.array([f["longitude"], r["longitude"]]))[0][0])
    assert set(t["pm"]) == {0.0, 1.0} and np.allclose(t["pm_day"], t["pm"] * t["trip_day"])
    assert all(s != 0 for s in man["null_year"]["year_shift"].values())


def test_land_alternatives_keep_coastal_strata(built):
    t = pd.read_csv(built[2]["choices"])
    feats = ["sl", "d_home_km", "sst", "depth"]
    bad = ~np.isfinite(t[feats]).all(axis=1)
    assert bad.any() and not (bad & (t["chosen"] == 1)).any()
    k, rep = drop_unavailable_alternatives(t, feats)
    validate(k, feats)
    assert rep["n_strata_kept"] == t["stratum_id"].nunique() > t.loc[~t["stratum_id"].isin(
        t.loc[bad, "stratum_id"]), "stratum_id"].nunique()
    # chosen row missing -> the whole stratum goes
    t2 = t.copy()
    t2.loc[(t2["stratum_id"] == 0) & (t2["chosen"] == 1), "sst"] = np.nan
    assert 0 not in set(drop_unavailable_alternatives(t2, feats)[0]["stratum_id"])


def test_benchmark_recovers_selection_and_null_year(built):
    d, cfg, man, _ = built
    mv = ["sl", "log_sl", "cos_ta"]
    b = dict(manifest=os.path.join(cfg["out_dir"], "toy_issf_manifest.json"), group_col="trip_year",
             purge_col="group_id", n_folds=3, incomplete="alternative", baseline="move",
             models=dict(move=mv, home=dict(features=mv + ["d_home_km"], context=["trip_day"],
                                            interactions=dict(d_home_km=["trip_day"])),
                         real=dict(features=mv + ["d_home_km", "sst"], context=["trip_day"],
                                   interactions=dict(d_home_km=["trip_day"])),
                         wrong_year=dict(features=mv + ["d_home_km", "sst__nullyr"], context=["trip_day"],
                                         interactions=dict(d_home_km=["trip_day"]))),
             comparisons=[["real", "home"], ["real", "wrong_year"], ["wrong_year", "home"], ["real", "absent"]],
             bootstrap=dict(n=200), out_dir=os.path.join(d, "bench"))
    s = run_choice_benchmark.run(b)
    c = s["comparisons"]
    assert c["real_vs_home"]["ci95"][0] > 0 and c["real_vs_wrong_year"]["ci95"][0] > 0
    assert abs(c["wrong_year_vs_home"]["gain"]) < 0.1 * c["real_vs_home"]["gain"]
    assert s["models"]["home"]["vs_move"]["gain"] > 0 and len(c) == 3
    co = pd.read_csv(os.path.join(d, "bench", "coefficients.csv")).set_index(["model", "feature"])["beta"]
    t = pd.read_csv(man["choices"])
    assert co["real", "sst"] / t["sst"].std() == pytest.approx(1.5, rel=0.15)      # simulated beta
    assert co["real", "d_home_km__x__trip_day"] < 0                                # turns home late in the trip


def test_purge_removes_shared_animals(built, capsys):
    t = pd.read_csv(built[2]["choices"])
    k, _ = drop_unavailable_alternatives(t, ["sst"])
    run_choice_benchmark.cross_validate(k, dict(m=["sl"]), "trip_year", 3, 0, 1e-3, None, True, "group_id")
    out = capsys.readouterr().out
    assert out.count("training strata purged") == 3 and "0/" not in out.split("purged")[0].split(": ")[-1][:2]


def test_replicas_and_pooling(built):
    d, cfg, man, _ = built
    n0 = pd.read_csv(man["choices"])["uid"].nunique()
    for k in (0, 1, 2, 3):
        c = dict(cfg, out_dir=os.path.join(d, f"rep{k}"), regularize_h=24, replica=k or None,
                 uids_csv=os.path.join(d, "mv.csv"), environment=dict(cfg["environment"], null_year=None))
        m = build_issf.run(c)
        assert pd.read_csv(m["choices"])["uid"].nunique() == n0
        run_choice_benchmark.run(dict(manifest=os.path.join(d, f"rep{k}", "toy_issf_manifest.json"),
                                      incomplete="alternative", n_folds=2, models=dict(m=["sl", "sst"]),
                                      out_dir=os.path.join(d, f"rep{k}", "benchmark")))
    pool_replicas.main(["--main", os.path.join(d, "rep0", "benchmark"), "--replicas",
                        os.path.join(d, "rep[1-9]*", "benchmark"), "--out", os.path.join(d, "pooled.csv")])
    p = pd.read_csv(os.path.join(d, "pooled.csv")).set_index("feature")
    assert (p["n_replicas"] == 3).all() and 0 < p.loc["sst", "beta_pooled"] < p.loc["sst", "beta"] * 1.05
    assert build_issf.run(dict(cfg, out_dir=os.path.join(d, "rep9"), replica=9)) is None


def test_states_as_feature(built):
    """States sampled from rasters match the field, and the benchmark uses them as categories."""
    rasterio = pytest.importorskip("rasterio")
    d, cfg, _, _ = built
    sd = os.path.join(d, "states")
    os.makedirs(sd, exist_ok=True)
    idx = pd.read_csv(os.path.join(d, "idx.csv"))
    for t, p in zip(idx["t"], idx["path"]):
        a = np.asarray(zarr.load(p))[0]
        s = np.where(a < -100, -1, np.clip(np.floor(a + 4), 0, 7) / 1000).astype("f4")[:, :78]
        with rasterio.open(os.path.join(sd, f"s_t{t}_8clusters.tif"), "w", driver="GTiff", height=s.shape[0],
                           width=s.shape[1], count=1, dtype="float32") as f:
            f.write(s, 1)
    env = dict(cfg["environment"], states=dict(template=os.path.join(sd, "s_t{t}_*clusters.tif")))
    man = build_issf.run(dict(cfg, environment=env, out_dir=os.path.join(d, "st")))
    t = pd.read_csv(man["choices"])
    ok = t["sst"].notna() & t["state"].notna()
    assert ok.mean() > 0.8 and t.loc[t["sst"].isna(), "state"].isna().all() and "state__nullyr" in t
    assert np.array_equal(t.loc[ok, "state"], np.clip(np.floor(t.loc[ok, "sst"] + 4), 0, 7))
    assert t.groupby("stratum_id")["log_sl_prev"].nunique().max() == 1
    s = run_choice_benchmark.run(dict(
        manifest=os.path.join(d, "st", "toy_issf_manifest.json"), group_col="trip_year", n_folds=3,
        incomplete="alternative", categorical=dict(state={}, state__nullyr={}), baseline="m",
        models=dict(m=["sl"], states=["sl", "state"], wrong=["sl", "state__nullyr"]),
        comparisons=[["states", "wrong"]], bootstrap=dict(n=200), out_dir=os.path.join(d, "bst")))
    assert s["models"]["states"]["vs_m"]["ci95"][0] > 0 and s["comparisons"]["states_vs_wrong"]["ci95"][0] > 0


def test_fit_converges_with_collinear_features():
    from naturenet.models.ssf import clogit
    rng = np.random.default_rng(0)
    n, a = 800, 10
    x = rng.normal(size=(n * a, 2))
    df = pd.DataFrame(dict(stratum_id=np.repeat(np.arange(n), a), alt_id=np.tile(np.arange(a), n),
                           x=x[:, 0], y=x[:, 0] + 1e-3 * x[:, 1]))
    u = (0.7 * df["x"] + rng.gumbel(size=len(df))).to_numpy().reshape(n, a)
    df["chosen"] = (np.arange(a) == u.argmax(1)[:, None]).ravel().astype(int)
    f = clogit.fit(df, ["x", "y"], l2=1e-3)
    assert f.converged and f.beta.sum() == pytest.approx(clogit.fit(df, ["x"]).beta[0], abs=0.02)
