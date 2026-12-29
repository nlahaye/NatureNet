"""Levels of modes: planted hierarchies and regroupings, planted differences, and a small run from fits to files."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

from naturenet.models.irl import map_swirl as ms
from naturenet.models.irl import map_swirl_known as mk
from naturenet.models.irl import mode_levels as ml
from naturenet.models.ssf.ring_candidates import build

UID = np.repeat([f"a{i}" for i in range(12)], 200)


def runs(K, rng, n=len(UID), p=0.1):
    """Labels that last about 1 / p steps."""
    x = rng.integers(0, K, n)
    for i in range(1, n):
        x[i] = x[i - 1] if rng.random() > p else x[i]
    return x


def test_nested_regrouped_and_by_chance():
    rng = np.random.default_rng(0)
    fine = runs(4, rng)
    inside, other = fine // 2, runs(2, rng)
    a = ml.nesting(fine, inside, UID, 4, 2, rng, 20, 200)
    b = ml.nesting(fine, other, UID, 4, 2, rng, 20, 200)
    assert a["nesting"] == 1 and a["nesting_adjusted"] == 1 and abs(b["nesting_adjusted"]) < 0.1 and b["nesting"] > 0.5
    mix = np.where(rng.random(len(fine)) < 0.3, other, inside)
    c = ml.nesting(fine, mix, UID, 4, 2, rng, 20, 200)
    assert 0.5 < c["nesting_adjusted"] < 0.9 and c["ci95"][0] < c["nesting_adjusted"] < c["ci95"][1]
    big = (rng.random(len(fine)) < 0.1).astype(int)                       # one coarse mode with 90 % of the steps: high, but only by chance
    d = ml.nesting(fine, big, UID, 4, 2, rng, 20, 50)
    assert d["nesting"] > 0.85 and d["nesting_adjusted"] < 0.05


def test_numbering_and_overlap_between_folds():
    rng = np.random.default_rng(1)
    x = runs(3, rng)
    y = np.where((x == 2) & (rng.random(len(x)) < 0.7), 1, x)             # mode 2 mostly goes to mode 1 in the other fold
    one = lambda v, perm: dict(modes=np.eye(3)[np.asarray(perm)[v]])
    t = np.arange(len(x)) < len(x) // 2
    h, j = ml.common_labels([one(x, [0, 1, 2]), one(x, [2, 0, 1])], [t, ~t], 3)
    assert len(set(zip(h, x))) == 3 and np.allclose(j, 1)
    _, j = ml.common_labels([one(x, [0, 1, 2]), one(y, [2, 0, 1])], [t, ~t], 3)
    assert sorted(j)[0] < 0.4 and sorted(j)[2] == 1


def test_differences_are_within_animals():
    rng = np.random.default_rng(2)
    lab = runs(2, rng)
    who = np.unique(UID, return_inverse=True)[1]
    lab2 = (who < 6).astype(int)                                          # modes that only separate animals
    X = np.c_[lab + rng.normal(0, 1, len(lab)), rng.normal(0, 1, len(lab)), who + rng.normal(0, 1, len(lab)), np.zeros(len(lab))]
    z = ml.within(X, UID)
    d, lo, hi = ml.differences(z, lab, UID, 2, rng, 200)
    assert 0.7 < d[1, 0] < 1.1 and lo[1, 0] > 0 and abs(d[1, 1]) < 0.2 and np.isnan(d[1, 3])
    d, _, _ = ml.differences(z, lab2, UID, 2, rng, 200)
    assert np.nanmax(np.abs(d[:, :3])) < 1e-6
    ex = ml.explained(z, lab, 2)
    assert 0.12 < ex[0] < 0.28 and ex[1] < 0.01


def test_reading_of_responses():
    f = lambda m, k, t, v, s=True: dict(model=m, k=k, term=t, mean=v, same_sign_in_all_folds=s)
    d = pd.DataFrame([f(m, k, "road", -.3) for m in "ab" for k in (1, 2)] + [f(m, k, "hill", .1 if m == "a" else -.1) for m in "ab" for k in (1, 2)] +
                     [f("a", 1, "snow", .2), f("a", 2, "snow", -.2), f("b", 1, "snow", .2), f("b", 2, "snow", .1, False)])
    r = ml.read_responses(d)
    assert r["a"]["at_every_level"] == ["road -", "hill +"] and r["a"]["turns_round"] == ["snow"] and r["b"]["at_some_levels"] == ["snow"]
    assert r["every_model_and_level"]["at_every_level"] == ["road -"]


def test_from_fits_to_files(tmp_path, capsys):
    o = {**mk.DEFAULT, **dict(size=90, n_animals=8, n_steps=120, n_classes=12, ring_edges_km=[0, 0.5, 1, 2], seed=0)}
    tr, lay, _, _, grid, _ = mk.simulate("modes", o, np.random.default_rng(3))
    files = []
    for name, keep in (("first", tr["uid"] < "a05"), ("other", tr["uid"] >= "a05")):
        tab, info = build(tr[keep], grid, o["ring_edges_km"], 2.5, 4)
        r, c = tab["cell"].to_numpy() // grid.nx, tab["cell"].to_numpy() % grid.nx
        tab = tab.assign(**{k: lay[k][r, c] for k in ("hill", "forest")})
        tab.to_parquet(tmp_path / f"{name}.parquet", index=False)
        files.append(tmp_path / f"{name}.json")
        files[-1].write_text(json.dumps(dict(choices=str(tmp_path / f"{name}.parquet"), ring_candidates=info)))
    own = dict(move=["ring"], reward=["env"])
    cfg = dict(manifest=str(files[0]), groups=dict(env=["hill", "forest"]), switching=["hill"], n_folds=2, l2_grid=[1], n_starts=1, max_iter=60, max_iter_more=60, grow=True,
               models=dict(movement=dict(move=["ring"]), sep=own, one=dict(own, share_reward="sep")), k=[1, 2, 3, 4], out_dir=str(tmp_path / "a"),
               levels=dict(models=["one", "sep", "movement", "nope"], new_animals=str(files[1]), new_dir=str(tmp_path / "n"), independent_dir=str(tmp_path / "i"),
                           n_shifts=5, n_boot=50))

    def go(c, *arg):
        p = tmp_path / "c.yaml"
        p.write_text(yaml.safe_dump(c))
        ms.main(["-y", str(p), *arg])
    go(cfg, "--k", "1", "--k", "2", "--k", "3")                           # level 4 is missing
    go(dict(cfg, new_animals=str(files[1]), out_dir=str(tmp_path / "n")), "--k", "1", "--k", "2", "--k", "3")
    free = dict(cfg, grow=False, out_dir=str(tmp_path / "i"), reuse_from=str(tmp_path / "a" / "fits"))
    go(free, "--model", "sep", "--k", "1")
    capsys.readouterr()
    go(free, "--model", "one", "--k", "2", "--k", "3")
    said = capsys.readouterr().out
    assert said.count("copied from") == 2 and "one k=3 fold 1: held-out" in said and "no k = 1" not in said
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    ml.main(["-y", str(tmp_path / "c.yaml")])
    said = capsys.readouterr().out
    assert "one k=4: fits missing" in said and "no such model: nope" in said and "no independent-start fits for sep" in said
    s = json.load(open(tmp_path / "a" / "mode_levels.json"))
    e = s["levels"]["one_k3"]
    assert set(s["levels"]) == {f"{m}_k{k}" for m in ("one", "sep", "movement") for k in (2, 3)} and e["finer_than"] == 2
    assert {"independent_same_steps", "independent_nesting_adjusted", "nesting_adjusted", "gain_over_coarser"} <= set(e) and "independent_same_steps" not in s["levels"]["sep_k3"]
    m = pd.read_csv(tmp_path / "a" / "mode_level_modes.csv")
    two = m[(m["model"] == "sep") & (m["k"] == 2)]
    assert two["readable"].all() and two["in_new"].all() and two["named_by_movement"].notna().all()          # two clearly different planted modes
    l = pd.read_csv(tmp_path / "a" / "mode_level_links.csv")
    assert np.allclose(l.groupby(["model", "k", "mode"])["share_of_mode"].sum(), 1, atol=1e-3)
    assert {"one", "sep", "every_model_and_level"} == set(s["responses"]) and (tmp_path / "a" / "figures" / "levels_one.png").stat().st_size > 5000


def test_hmm_states_of_the_marine_fits(tmp_path):
    """Files as ``layered_reward hmm`` writes them: two real states, and three in which one of them is split."""
    from scipy import stats
    rng = np.random.default_rng(4)
    n, true = len(UID), runs(2, rng, p=0.05)
    par = {2: [(4, 2, .5, 0), (9, 10, 8, 0)], 3: [(4, 2, .5, 0), (16, 4, 8, 0), (16, 7, 8, 0)]}
    sl = np.where(true == 0, stats.gamma.rvs(4, scale=2, size=n, random_state=rng), stats.gamma.rvs(9, scale=10, size=n, random_state=rng))
    ta = np.where(true == 0, stats.vonmises.rvs(.5, size=n, random_state=rng), stats.vonmises.rvs(8, size=n, random_state=rng))
    s = pd.DataFrame(dict(uid=UID, group_id=UID, rep=0, time_start=pd.Timestamp("2010-01-01") + pd.to_timedelta(np.arange(n) * 4, "h"), ctx=np.arange(n),
                          sl=sl, ta=ta, trip_day=np.tile(np.arange(200.), 12)))
    pd.concat([s, s.assign(rep=1)]).to_parquet(tmp_path / "steps.parquet")
    fold = np.unique(UID, return_inverse=True)[1] % 3
    for K, p in ((2, tmp_path / "fits" / "hmm_animal"), (3, tmp_path / "hmm_states" / "k3" / "fits" / "hmm_animal")):
        p.mkdir(parents=True)
        pd.DataFrame(dict(ctx=np.arange(n), uid=UID, logp=-3. + K / 100, fold=fold)).iloc[5:].to_parquet(p / "scores.parquet")
        for f in range(3):
            np.savez(p / f"fold{f}.npz", ctx=np.arange(n), log_prior=np.full((n, K), -np.log(K)), params=np.array(par[K], float), converged=True)
    (tmp_path / "hmm_states" / "k4").mkdir()
    cfg = dict(out_dir=str(tmp_path), hmm=dict(states=2), levels=dict(source="hmm", variables=["trip_day", "nope"], n_shifts=5, n_boot=50))
    r = ml.run(cfg)
    assert set(r["levels"]) == {"hmm_k2", "hmm_k3"} and r["responses"] == {} and not r["new_animals_checked"]
    e = r["levels"]["hmm_k3"]
    assert e["nesting_adjusted"] > 0.9 and e["n_readable_modes"] == 3 and abs(e["gain_over_coarser"] - 0.01) < 1e-9
    m = pd.read_csv(tmp_path / "mode_level_modes.csv")
    assert "distance_log" in m["named_by_movement"][0] and (tmp_path / "figures" / "levels_hmm.png").exists()
