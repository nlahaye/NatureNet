"""Ring candidates and the small SWIRL cases on simulated tracks (no network)."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from naturenet.models.irl import map_swirl as ms
from naturenet.models.irl import map_swirl_known as mk
from naturenet.models.ssf.ring_candidates import KM_PER_DEG, RingGeometry, build

SMALL = dict(size=90, n_animals=8, n_steps=120, n_classes=12, ring_edges_km=[0, 0.5, 1, 2], n_folds=2, l2_grid=[1, 10], n_starts=1,
             max_iter=80)


def test_bins_follow_true_distance_and_direction():
    g = SimpleNamespace(res=0.0025, lat_max=52.5, lon_min=-116.0, ny=200, nx=200)
    geo = RingGeometry(g, [0, 0.5, 1, 2])
    assert geo.n_bins == 25 and geo.bin_of(52.0, 0, 0) == 0
    assert geo.bin_of(52.0, -1, 0) == 1 and geo.bin_of(52.0, 0, 1) == 3          # north, east (171 m)
    assert geo.bin_of(52.0, 1, 0) == 5 and geo.bin_of(52.0, 0, -1) == 7
    assert geo.bin_of(52.0, 0, 3) == 8 + 3 and geo.bin_of(52.0, 40, 0) == -1      # 513 m east, beyond the last ring
    x = geo.draw(52.0, 100, 100, 4, np.random.default_rng(0))
    d = np.hypot((x[:, 2] - 100) * 0.0025 * KM_PER_DEG, (x[:, 3] - 100) * 0.0025 * KM_PER_DEG * np.cos(np.deg2rad(52.0)))
    ring = (x[:, 0] - 1) // 8
    assert set(x[:, 0]) == set(range(25)) and np.all(d[ring == 1] >= 0.5) and np.all(d[ring == 1] < 1)
    assert not pd.DataFrame(x[:, [0, 2, 3]]).duplicated().any()
    assert (geo.draw(52.0, 0, 0, 4, np.random.default_rng(0))[:, 2:] >= 0).all()   # nothing outside the grid


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(1)
    o = {**mk.DEFAULT, **SMALL}
    tr, lay, rewards, modes, grid, walk = mk.simulate("measured", o, rng)
    return o, tr, lay, rewards, grid


def test_gaps_start_new_sequences_and_subset(world):
    o, tr, lay, _, grid = world
    t2 = tr.drop(tr.index[60]).reset_index(drop=True)                             # one missed fix
    tab, info = build(t2, grid, o["ring_edges_km"], 2.5, 4)
    a = tab[(tab["uid"] == "a00") & (tab["role"] == 0)]
    assert a["seq_id"].nunique() == 2 and info["n_animals"] == 8
    assert (tab[tab["role"] == 1]["cell"] == tab[tab["role"] == 1].groupby("stratum_id")["cell"].transform("first")).all()
    # the used cell of one step is the current cell of the next
    s = tab.set_index(["stratum_id", "role"])["cell"]
    assert s[(0, 0)] == s[(1, 1)]
    sub, info = build(tr, grid, o["ring_edges_km"], 2.5, 4, dict(n_animals=3, min_steps=50, n_blocks=2, block_steps=20))
    assert info["n_animals"] == 3 and info["n_strata"] <= 120 and info["n_sequences"] >= 3


def test_likelihood_matches_direct_sum_and_no_future(world):
    """Bin probabilities sum to 1; a step's score does not change when later steps change."""
    o, tr, lay, _, grid = world
    ch = mk.choices(tr, lay, grid, o)
    cfg = dict(groups=dict(env=["hill", "forest"]), switching=["hill"])
    pr = ms.Problem(ch, dict(move=["ring", "persistence"], reward=["env"], classes=["state"]), cfg, np.ones(ch.n, bool), 2)
    th = np.random.default_rng(0).normal(0, 0.3, ms.n_params(pr.sh))
    tot = 0
    for b in range(ch.B):
        q = ms.Problem.__new__(ms.Problem)
        q.__dict__ = dict(pr.__dict__, d=dict(pr.d, bin=np.full(ch.n, b)))
        tot = tot + np.exp(np.asarray(ms._value_grad()["m"](th, q.d, q.sh)[0]))
    assert np.allclose(tot[ch.open.all(1)], 1, atol=1e-4)
    b0, t0, _ = pr.score(th)
    cut = 50
    q = ms.Problem.__new__(ms.Problem)
    q.__dict__ = dict(pr.__dict__, d=dict(pr.d, bin=np.where(np.arange(ch.n) > cut, 0, ch.bin)))
    b1, t1, _ = q.score(th)
    assert np.allclose(b0[:cut + 1], b1[:cut + 1]) and not np.allclose(b0[cut + 1:cut + 40], b1[cut + 1:cut + 40])
    # one direct check of a bin and a cell probability
    p, _ = ms._parts(th, pr.sh)
    r = np.asarray(pr.d["X"])[7] @ p["w"][0] + np.r_[0, p["c0"][0]][np.asarray(pr.d["cls"][0])[7]]
    alt = np.where(ch.mask[7], r[1:], -np.inf).reshape(ch.B, ch.m)
    n = ch.mask[7].reshape(ch.B, ch.m).sum(1)
    u = np.asarray(pr.d["M"])[7] @ p["move"][0] + np.log(np.exp(alt).sum(1) / n)
    eb, ec = ms._value_grad()["m"](th, pr.d, pr.sh)
    assert np.isclose(eb[7, 0], u[ch.bin[7]] - np.log(np.exp(u).sum()), atol=1e-4)
    assert np.isclose(ec[7, 0], r[0] - np.log(np.exp(r[0]) + np.exp(r[1:][ch.rival[7]]).sum()), atol=1e-4)


def test_known_cases_small(tmp_path):
    s = mk.run_case("measured", SMALL, str(tmp_path))
    assert s["checks"]["measured_kept"] and s["reward_correlation"]["measured"] > 0.9
    with open(tmp_path / "g.yaml", "w") as f:
        f.write(f"out_dir: {tmp_path}\n")
    with pytest.raises(SystemExit):                                              # the other cases have not run
        mk.main(["-y", str(tmp_path / "g.yaml"), "--gate"])
    assert not (tmp_path / "PASSED").exists()


def test_run_end_to_end(world, tmp_path, capsys):
    o, tr, lay, _, grid = world
    tab, info = build(tr, grid, o["ring_edges_km"], 2.5, 4)
    r, c = tab["cell"].to_numpy() // grid.nx, tab["cell"].to_numpy() % grid.nx
    for k, v in lay.items():
        tab[k] = v[r, c]
    tab["dark"], tab["season_sin"], tab["season_cos"] = 0.5, 0.0, 1.0
    tab["t"], tab["row"], tab["col"] = 0, r, c
    tab.loc[(tab["role"] == 1) & (tab["stratum_id"] == 5), "state"] = np.nan       # current cell outside the mapped area; one more step ends at the map edge
    tab.to_parquet(tmp_path / "t.parquet", index=False)
    tab[["t", "row", "col"]].drop_duplicates().assign(child=lambda d: (d["row"] % 3).astype(int)).to_parquet(tmp_path / "c.parquet")
    (tmp_path / "m.json").write_text(json.dumps(dict(choices=str(tmp_path / "t.parquet"), ring_candidates=info)))
    mv = ["ring", "persistence", "time"]
    cfg = dict(manifest=str(tmp_path / "m.json"), join=[dict(path=str(tmp_path / "c.parquet"), keys=["t", "row", "col"])],
               require=["state", "nope"], groups=dict(env=["hill", "forest"], cross={"hill": ["season_sin"]}, gone=["snow"]),
               models=dict(stay_rate=dict(move=["ring"]), movement=dict(move=mv), measured=dict(move=mv, reward=["env", "cross", "gone"]),
                           child=dict(move=mv, classes=["state", "child"]), lost=dict(move=mv, classes=["nope"])),
               switching=["dark", "hill"], k=[1, 2], n_folds=2, l2_grid=[1, 10], n_starts=1, max_iter=40,
               published=dict(classes="state", k=[1], em_iters=2, mstep_iters=20), bootstrap=dict(n=100), out_dir=str(tmp_path / "o"))
    p = tmp_path / "c.yaml"
    import yaml
    p.write_text(yaml.safe_dump(cfg))
    ms.main(["-y", str(p), "--k", "1", "--k", "2", "--published", "--summary"])
    out = capsys.readouterr().out
    assert "group gone dropped" in out and "model lost skipped" in out
    s = json.load(open(tmp_path / "o" / "small_swirl_summary.json"))
    assert s["n_steps_left_out"] == 2 and "published_swirl_k1" in s["models"]
    k = s["comparisons"]
    assert k["measured_k1_vs_movement_k1"]["passes"] and k["measured_k1_vs_stay_rate_k1"]["gain_bin"] > 0.03
    assert k["published_swirl_k1_vs_stay_rate_k1"]["gain_bin"] < k["measured_k1_vs_stay_rate_k1"]["gain_bin"]
    assert np.isclose(sum(s["models"]["measured_k2"]["mode_share"]), 1)
    assert {"movement", "reward", "switch_into"} == set(pd.read_csv(tmp_path / "o" / "coefficients.csv")["part"])
    import os
    f = tmp_path / "o" / "fits" / "measured_k1_f0.npz"
    before = os.path.getmtime(f)
    ms.main(["-y", str(p), "--k", "1"])                                          # finished fits are kept
    assert os.path.getmtime(f) == before


def test_slow_modes_hold_inside_windows_and_cross_gaps():
    from naturenet.models.irl import social_known as sk
    from naturenet.models.ssf import social_features as sf
    from naturenet.models.ssf.ring_candidates import build
    o = {**sk.DEFAULT, "n_animals": 3, "n_steps": 420}
    tr, _, _, grid = sk.simulate("ranging", o, np.random.default_rng(0))
    tab, _ = build(tr, grid, o["ring_edges_km"], 4.8, 4, dict(n_animals=3, min_steps=50, n_blocks=3, block_steps=60), 0)
    tab = sf.add_home(sf.add_clock(tab), tr)
    ch = ms.Choices(tab, o["ring_edges_km"], [])
    st, hold = ch.slow(10)
    assert st.sum() == len(set(ch.uid)) < ch.start.sum() and not (st & hold).any()
    cfg = dict(groups=dict(home=["home_log"]), n_folds=3, l2_grid=[10], n_starts=1, max_iter=30, switching=["dark"])
    spec = dict(move=["ring", "clock"], reward=["home"], slow_days=10, order_by="home_log", switching=[])
    test = ms.folds_of(ch, cfg)[0]
    r = ms.fit_fold(ch, spec, cfg, test, 2, ms.fit_fold(ch, spec, cfg, test, 1))
    p, _ = ms._parts(r["theta"], r["problem"].sh)
    assert np.isfinite(r["logp_total"]).all() and p["w"][0, 0] <= p["w"][1, 0] and p["S"].shape == (2, 0)
    assert "stay_x_solar_sin24" in r["problem"].move_names

