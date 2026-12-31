"""Own route, line and dates of land migrants (plan 23) on simulated animals."""
import json

import numpy as np
import pandas as pd
import yaml

from naturenet.telemetry import route_memory as rm

CFG = dict(species="canada_caribou", views=["distance", "elevation"], n_bootstrap=200, seed=0,
           trip=dict(pad_days=2, min_days=5, max_days=120, min_km=15, max_gap_days=2),
           route=dict(ahead_km=8, smooth_km=10, max_off_km=25, min_goal_km=5, min_move_km=1, match_km=30, min_others=3, n_other=60, min_animals=8),
           line=dict(blocks=[1, 3], n_orders=60, rings_km=[5, 30, 100]), dates=dict(min_animals=8, n_permutations=200),
           known=dict(n_runs=4, n_animals=16, max_false=0.3, min_power=0.6))


def test_geometry():
    x = np.array([[54.0, -120.0], [54.1, -119.9], [54.0, -119.5]])
    m = rm.mirrored(x)
    assert np.allclose(m[[0, 2]], x[[0, 2]]) and np.isclose(m[1, 0], 53.9, atol=1e-6) and np.isclose(m[1, 1], -119.9)
    a = rm.aligned(rm.dense(x), [55.0, -118.0], [55.0, -117.0])
    assert np.allclose(a[0], [55, -118]) and np.allclose(a[-1], [55, -117]) and a[:, 0].max() > 55.1
    s = rm.smooth(rm.dense(x), 10)
    assert np.allclose(s[[0, -1]], x[[0, -1]])
    v = np.array([[1.0, 0], [1, 0], [1, 0], [1, 0]])
    assert np.isclose(rm.off_line(v), 0) and rm.off_line(np.array([[0, 2.0], [2, 0], [2, 0], [0, -2]])) > 1.9
    o = rm.orders(7, 3, 20, np.random.default_rng(0))
    assert all(sorted(k) == list(range(7)) for k in o)


def frames(T, date):
    """The tables of plan 19 for simulated trips that start on day ``date[uid, year]``."""
    D, S = [], []
    for (u, y), (t, x) in T.items():
        t0 = date[u, y]
        D.append(pd.DataFrame(dict(uid=u, year=y, doy=t.astype(int) + t0, group_id="h", lat=x[:, 0], lon=x[:, 1])))
        S.append(dict(uid=u, group_id="h", year=y, status="migrant", spring_departure=t0, spring_arrival=t0 + len(t) - 1.0, autumn_departure=np.nan,
                      autumn_arrival=np.nan, elev_status="resident", elev_spring_departure=np.nan, elev_spring_arrival=np.nan,
                      elev_autumn_departure=np.nan, elev_autumn_arrival=np.nan))
    return pd.concat(D, ignore_index=True), pd.DataFrame(S)


def test_steps_end_to_end(tmp_path, capsys):
    rng = np.random.default_rng(3)
    T = rm.simulate("own", 16, rng)
    habit = {u: int(rng.integers(100, 160)) for u in {k[0] for k in T}}
    D, S = frames(T, {k: habit[k[0]] + int(rng.integers(-3, 4)) for k in T})
    d = tmp_path / "migration" / "canada_caribou"
    d.mkdir(parents=True)
    D.to_parquet(d / "daily.parquet"), S.to_parquet(d / "segments.parquet")
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({**CFG, "migration_dir": str(tmp_path / "migration"), "out_dir": str(tmp_path / "out")}))
    for s in ("known", "route", "line", "dates", "summary"):
        rm.main([s, "-y", str(p)])
    out = capsys.readouterr().out
    assert "WARNING: route, autumn, distance: 0 animals" in out
    v = pd.DataFrame(json.load(open(tmp_path / "out" / "route_memory_summary.json"))["readings"])
    r = v.set_index(["test", "travel"])["reading"]
    assert r["route_distance", "spring, distance"].startswith("passes closer") and r["dates", "spring_departure, distance"] == "has its own dates"
    assert r["route", "spring, distance"].startswith("follows its own")
    rm.main(["route", "-y", str(p)])
    assert "exists" in capsys.readouterr().out


def test_no_animals_leaves_an_empty_table(tmp_path, capsys):
    T = rm.simulate("goal", 4, np.random.default_rng(0))
    D, S = frames(T, {k: 120 for k in T})
    d = tmp_path / "migration" / "canada_caribou"
    d.mkdir(parents=True)
    D.to_parquet(d / "daily.parquet"), S.to_parquet(d / "segments.parquet")
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({**CFG, "migration_dir": str(tmp_path / "migration"), "out_dir": str(tmp_path / "out")}))
    for s in ("route", "line", "dates", "summary"):
        rm.main([s, "-y", str(p)])
    assert "too few animals" in capsys.readouterr().out and json.load(open(tmp_path / "out" / "route_memory_summary.json"))["readings"] == []
