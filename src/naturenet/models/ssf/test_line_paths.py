"""Lines along straight step paths (plan 20) on one made-up north-south line with known answers."""
import gzip
import json

import numpy as np
import pandas as pd
import pytest

from naturenet.models.ssf import layer_features as lf
from naturenet.models.ssf import line_paths as lp
from naturenet.models.ssf.test_layer_features import cfg  # noqa: F401  (fixture)

LON = -117 + 80.5 * 0.0025
LINE = [7, dict(FEATURE_TYPE_DATE="20080101"), [[[LON, 53.7], [LON, 54.0]]]]


def _put(cfg, tmp_path, tiles):
    cfg["seismic"] = dict(dir=str(tmp_path / "s"), sources=dict(ab=[-120, 49, -110, 60]), near_km=1, max_km=20, date_field="FEATURE_TYPE_DATE")
    d = tmp_path / "s" / "ab"
    d.mkdir(parents=True, exist_ok=True)
    for k, b in enumerate(tiles):
        with gzip.open(d / f"tile_{k}.json.gz", "wt") as f:
            json.dump(dict(tile=b, features=[LINE]), f)


def test_along_across_away_dated_and_placebo(cfg, tmp_path):  # noqa: F811
    ar = lf.area(cfg)
    _put(cfg, tmp_path, ar["tiles"])
    lines, _, info = lp.line_index(cfg)
    assert info["n_lines"] == 1
    a = np.array
    lat0, lon0 = a([53.80, 53.85, 53.85, 53.71]), a([LON, LON - 0.01, LON + 0.05, LON])
    lat1, lon1 = a([53.82, 53.85, 53.86, 53.73]), a([LON, LON + 0.01, LON + 0.05, LON])
    yr = a([2010, 2010, 2010, 2010])
    o = dict(buffer_km=0.05, step_km=0.01, along_deg=30, k=4)
    v = lp.path_features(lat0, lon0, lat1, lon1, yr, lines, o)
    L = lp.path_km(lat0, lon0, lat1, lon1)
    assert np.isclose(v[0, 0], 1) and np.isclose(v[0, 1], 1) and np.isclose(v[0, 2], 1 / L[0], rtol=0.01)     # along the line
    assert np.isclose(v[1, 0], 0.1 / L[1], atol=0.02) and v[1, 1] == 0 and np.isclose(v[1, 2], 1 / L[1], rtol=0.01)  # across it
    assert v[2, :3].sum() == 0 and np.allclose(v[:, 3], np.log(L + 0.05))                                     # away from it
    x = lp.path_features(lat0, lon0, lat1, lon1, yr, lines, o, shift_km=11)                                   # lines 11 km north
    assert np.isclose(x[0, 0], 1) and x[3, 0] == 0 and np.isclose(v[3, 0], 1)
    old = lp.path_features(lat0, lon0, lat1, lon1, a([2005] * 4), lines, dict(o, dated=True))                 # cut in 2008: not yet
    new = lp.path_features(lat0, lon0, lat1, lon1, yr, lines, dict(o, dated=True))
    assert old[:, :3].sum() == 0 and np.allclose(new, v)


def test_group_beside_tables_and_missing_tiles(cfg, tmp_path):  # noqa: F811
    ar = lf.area(cfg)
    _put(cfg, tmp_path, ar["tiles"])
    t = pd.read_parquet(tmp_path / "choice" / "t.parquet")
    t["lon_start"] = LON                                                 # starts on the line
    t.to_parquet(tmp_path / "choice" / "t.parquet")
    cfg["paths"] = dict(step_km=0.01, placebo_km=11)
    lp.path_group(cfg)
    v = pd.read_parquet(tmp_path / "choice" / "layers_paths.parquet")
    assert len(v) == 9 and {"lp_on", "lp_along", "lp_cross", "lp_logkm", "lpd_on", "lpx_on"} <= set(v) and "lpx_logkm" not in v
    assert v.loc[8, "lp_on"] != v.loc[8, "lp_on"] and np.isfinite(v.loc[8, "lp_logkm"])  # outside the map: unknown
    assert (v["lpd_on"].iloc[:8] == 0).all()                                             # 2004-05 steps cannot see a line cut in 2008
    assert (v["lp_on"].iloc[:8] > 0).all()                                               # each path starts on the line
    i = json.load(open(tmp_path / "choice" / "layers_paths.json"))
    assert i["n_paths"] <= 9 and "straight_path" in i
    lp.path_group(cfg)                                                                    # done: kept
    for p in (tmp_path / "s" / "ab").glob("*"):
        p.unlink()
    _put(cfg, tmp_path, [b for b in ar["tiles"] if not (b[0] <= -116.8 < b[2] and b[1] <= 53.85 < b[3])])
    cfg["force"] = True
    lp.path_group(cfg)
    assert pd.read_parquet(tmp_path / "choice" / "layers_paths.parquet")["lp_on"].isna().all()


def test_speed_by_mode_and_line_share(tmp_path):
    rng = np.random.default_rng(0)
    n = 400
    on = rng.uniform(size=n) < 0.5
    t0 = pd.Timestamp("2010-01-01", tz="UTC") + pd.to_timedelta(np.arange(n) * 2, "h")
    km = np.where(on, 3.0, 1.0) * rng.uniform(0.8, 1.2, n)                 # twice as far on lines
    t = pd.DataFrame(dict(stratum_id=np.arange(n), alt_id=0, role=0, uid=np.repeat([f"a{i}" for i in range(8)], n // 8), time=t0 + pd.Timedelta("2h"),
                          time_start=t0, lat_start=54.0, lon_start=-117.0, latitude=54.0 + km / lf.KM, longitude=-117.0))
    d = tmp_path / "c"
    d.mkdir()
    t.to_parquet(d / "t.parquet")
    (d / "m.json").write_text(json.dumps(dict(choices=str(d / "t.parquet"))))
    pd.DataFrame(dict(stratum_id=np.arange(n), alt_id=0, lp_on=np.where(on, 0.8, 0.0))).to_parquet(d / "layers_paths.parquet")
    f = tmp_path / "fits"
    f.mkdir()
    np.savez(f / "m_k2_f0.npz", stratum_id=np.arange(n), test=np.ones(n, bool), modes=np.c_[on, ~on].astype(float))
    s = lp.speeds(dict(out_dir=str(tmp_path / "o"), species=dict(w=dict(manifest=str(d / "m.json"), fits=str(f), model="m", k=2)), n_boot=50))
    a = s[(s["season"] == "all") & (s["mode"] == 0) & (s["on_line"] == "0.5-1.01")].iloc[0]
    assert np.isclose(a["median_kmh"], 1.5, rtol=0.1) and s[(s["mode"] == 1) & (s["on_line"] == "0.5-1.01")]["n_steps"].sum() == 0
    assert set(s["season"]) == {"winter", "all"}
