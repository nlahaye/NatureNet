"""Views of the environment: planted agreement, and a small run where the reward is known."""
import json
import os

import numpy as np
import pandas as pd
import yaml

from naturenet.models.irl import environment_views as ev
from naturenet.models.irl import map_swirl as ms
from naturenet.models.irl import map_swirl_known as mk
from naturenet.models.ssf.ring_candidates import build


def test_correlation_and_share_explained():
    rng = np.random.default_rng(0)
    n, uid = 600, np.repeat(np.arange(12), 50).astype(str)
    mask = rng.random((n, 9)) < 0.8
    a, b, c = (ev.center(rng.normal(size=mask.shape) + 5 * rng.normal(size=(n, 1)), mask) for _ in range(3))
    w, folds = ev.draws(uid, 200, 0), [np.isin(uid, list("01234")), ~np.isin(uid, list("01234"))]
    r, ci = ev.correlation(a + b, b, uid, w)                              # what all cells of a choice share does not count
    assert 0.65 < r < 0.76 and ci[0] < r < ci[1]
    r, ci = ev.correlation(a, b, uid, w)
    assert abs(r) < 0.06 and ci[0] < 0 < ci[1]
    V = np.stack([a, c], 2)
    assert ev.explained_by(2 * a - c, V, mask, folds) > 0.99 and abs(ev.explained_by(b, V, mask, folds)) < 0.05
    assert 0.4 < ev.explained_by(a + b, V, mask, folds) < 0.6


def test_classes_of_different_detail():
    rng = np.random.default_rng(1)
    n = 5000
    fine = rng.integers(0, 20, n)
    d = pd.DataFrame(dict(t=0, row=np.arange(n), col=0, fine=fine, coarse=fine // 5, other=rng.integers(0, 4, n), hill=fine // 5 + rng.normal(0, .1, n), noise=rng.normal(size=n)))
    rows, carry = ev.compare_classes(d, ["fine", "coarse", "other"], ["hill", "noise"])
    r = {(x["finer"], x["coarser"]): x for x in rows}
    assert r["fine", "coarse"]["inside_adjusted"] > 0.99 and abs(r["fine", "other"]["inside_adjusted"]) < 0.05 and r["fine", "other"]["shared_information"] < 0.02
    c = {(x["labels"], x["variable"]): x["beyond_chance"] for x in carry}
    assert c["coarse", "hill"] > 0.95 and abs(c["fine", "noise"]) < 0.02 and abs(c["other", "hill"]) < 0.02


def test_known_reward_seen_through_several_descriptions(tmp_path, capsys):
    o = {**mk.DEFAULT, **dict(size=90, n_animals=10, n_steps=200, n_classes=12, ring_edges_km=[0, 0.5, 1, 2], seed=0)}
    rng = np.random.default_rng(5)
    tr, lay, rew, _, grid, _ = mk.simulate("measured", o, rng)
    tab, info = build(tr, grid, o["ring_edges_km"], 2.5, 4)
    r, c = tab["cell"].to_numpy() // grid.nx, tab["cell"].to_numpy() % grid.nx
    n = grid.nx
    A = np.array([[1, .6], [.7, -1], [.2, .8]])
    maps = dict(hill=lay["hill"], forest=lay["forest"], state=lay["state"], other=rng.normal(size=(n, n)))
    maps.update({f"raww_{j:02d}": a * lay["hill"] + b * lay["forest"] + 0.5 * rng.normal(size=(n, n)) for j, (a, b) in enumerate(A)})
    tab = tab.assign(t=0, row=r, col=c, **{k: maps[k][r, c] for k in ("hill", "forest", "state", "other")})
    tab.loc[tab.index[::50], "state"] = np.nan
    tab.to_parquet(tmp_path / "tab.parquet", index=False)
    (tmp_path / "m.json").write_text(json.dumps(dict(choices=str(tmp_path / "tab.parquet"), ring_candidates=info)))
    rr, cc = np.divmod(np.arange(n * n), n)
    cube = pd.DataFrame(dict(t=0, row=rr, col=cc, **{k: v.ravel() for k, v in maps.items()}))
    raw = [k for k in maps if k.startswith("raww")]
    cube.drop(columns=raw).to_parquet(tmp_path / "cube.parquet")
    cube[["t", "row", "col", *raw]].to_parquet(tmp_path / "features.parquet")
    mv, f = dict(move=["ring"]), str(tmp_path / "features.parquet")
    cfg = dict(manifest=str(tmp_path / "m.json"), join=[dict(path=f, keys=["t", "row", "col"]), dict(path=str(tmp_path / "c" / "classes.parquet"), keys=["t", "row", "col"])],
               groups=dict(env=["hill", "forest"], raw=raw, noise=["other"]), switching=[], n_folds=2, l2_grid=[1, 10, 100], n_starts=1, max_iter=100, k=[1, 2], out_dir=str(tmp_path / "o"),
               models=dict(movement=mv, measured=dict(mv, reward=["env"]), inputs=dict(mv, reward=["raw"]), both=dict(mv, reward=["env", "raw"]), noise=dict(mv, reward=["noise"]),
                           km=dict(mv, classes=["km"]), placebo=dict(mv, classes=["placebo"])),
               views=dict(classes=dict(cube=str(tmp_path / "cube.parquet"), cube_features=f, features=f, placebo="state", out=str(tmp_path / "c" / "classes.parquet"),
                                       kmeans=dict(km=dict(block="raww_*", k=15), nothing=dict(block="zzz_*", k=3))),
                          movement="movement", measured="measured", placebo="placebo",
                          models=dict(measured="named", inputs="sensor", km="types", noise="n", placebo="p", absent="not fitted"),
                          adds=dict(inputs="both"), labels=["state", "km"], named=["hill", "forest", "other", "nope"], n_boot=200, n_shifts=5))
    y = tmp_path / "v.yaml"
    y.write_text(yaml.safe_dump(cfg, sort_keys=False))
    ev.main(["classes", "-y", str(y)])
    ev.main(["classes", "-y", str(y)])
    said = capsys.readouterr().out
    assert "km: 15 classes from 3 columns" in said and "nothing skipped" in said and "exists:" in said
    k = pd.read_parquet(tmp_path / "c" / "classes.parquet")
    assert not k.duplicated(["t", "row", "col"]).any() and k["placebo"].notna().any()
    ms.main(["-y", str(y), "--k", "1", "--k", "2"])
    ev.main(["read", "-y", str(y)])
    said = capsys.readouterr().out
    assert "absent k=1: fits missing" in said and "'nope'" in said
    s = json.load(open(tmp_path / "o" / "environment_views.json"))
    v = s["views"]
    assert v["measured"]["stands"] and v["inputs"]["stands"] and v["km"]["stands"] and not v["noise"]["stands"] and s["placebo_stands"] is False
    assert v["measured"]["explained_by_named"] > 0.9 and v["inputs"]["explained_by_named"] > 0.6 and v["inputs"]["relation"] == "covered by the measured variables"
    p = pd.read_csv(tmp_path / "o" / "environment_view_prefers.csv").set_index(["model", "variable"])["correlation"]
    for m in ("measured", "inputs", "km"):                                # the planted signs, whatever the description
        assert p[m, "forest"] > 0.3 and p[m, "hill"] < 0 and abs(p[m, "other"]) < 0.1
    held = s["preferences_held_by"]                                       # the weaker one is clear only where the input is not noisy
    assert "forest" in held["all"] and held["some"]["hill"] == dict(more=[], less=["measured"]) and "other" in held["none"]
    assert s["in_short"] == dict(all="forest +", opposed="", some="hill (+ none / - measured)")
    g = pd.read_csv(tmp_path / "o" / "environment_view_agree.csv").set_index(["a", "b"])["same_cells"]
    assert g["measured", "inputs"] > 0.6 and abs(g["measured", "placebo"]) < 0.2
    for x in ("where", "classes", "classes_carry", "modes"):
        assert len(pd.read_csv(tmp_path / "o" / f"environment_view_{x}.csv"))
    assert (tmp_path / "o" / "figures" / "environment_views.png").stat().st_size > 5000
    if os.environ.get("KEEP_FIGURE"):
        import shutil
        shutil.copy(tmp_path / "o" / "figures" / "environment_views.png", os.environ["KEEP_FIGURE"])
