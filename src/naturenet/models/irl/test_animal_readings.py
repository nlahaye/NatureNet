"""Plan 24 additions on simulated tracks: two kinds of animals together, transfer between areas, and readings by trait, time and fate."""
import json

import numpy as np
import pandas as pd
import yaml

from naturenet.models.irl import animal_readings as ar
from naturenet.models.irl import lenses
from naturenet.models.irl import map_swirl as ms
from naturenet.models.irl import map_swirl_known as mk
from naturenet.models.ssf.ring_candidates import build

SMALL = dict(size=90, n_animals=20, n_steps=130, n_classes=12, ring_edges_km=[0, 0.5, 1, 2])


def tables(tmp_path):
    o = {**mk.DEFAULT, **SMALL}
    tr, lay, _, _, grid, _ = mk.simulate("measured", o, np.random.default_rng(1))
    out = {}
    for name, keep in (("dogs", tr["uid"] < "a10"), ("cats", tr["uid"] >= "a10")):
        d = tr[keep].copy()
        i = d["uid"].str[1:].astype(int)
        d["uid"] = np.where(i % 2, "NE", "MV") + d["uid"]
        tab, info = build(d, grid, o["ring_edges_km"], 2.5, 4)
        r, c = tab["cell"].to_numpy() // grid.nx, tab["cell"].to_numpy() % grid.nx
        for k, v in lay.items():
            tab[k] = v[r, c]
        tab["ay_hill"] = tab["hill"] + np.random.default_rng(2).normal(size=len(tab)) * 0.3
        tab.to_parquet(tmp_path / f"{name}.parquet", index=False)
        out[name] = str(tmp_path / f"{name}.json")
        with open(out[name], "w") as f:
            json.dump(dict(choices=str(tmp_path / f"{name}.parquet"), ring_candidates=info), f)
    return out, tr


def conf(tmp_path, name, **kw):
    mv = ["ring", "persistence"]
    models = dict(stay_rate=dict(move=["ring"]), movement=dict(move=mv), no_hill=dict(move=mv, reward=["trees"]), measured=dict(move=mv, reward=["hills", "trees"]),
                  shared=dict(move=mv, reward=["hills", "trees"], share_reward="measured"))
    c = dict(groups=dict(hills=["hill"], trees=["forest"]), switching=["hill"], n_folds=2, l2_grid=[1, 10], n_starts=1, max_iter=40, models=models, k=[1, 2],
             k_of=dict(stay_rate=[1], movement=[1], no_hill=[1], measured=[1]), bootstrap=dict(n=50), out_dir=str(tmp_path / name))
    c.update(kw)
    p = tmp_path / f"{name}.yaml"
    p.write_text(yaml.safe_dump(c))
    ms.main(["-y", str(p), "--k", "1", "--k", "2", "--summary"])
    return str(p)


def test_transfer_pool_and_readings(tmp_path, capsys):
    m, tr = tables(tmp_path)
    runs = {n: conf(tmp_path, n, manifest=p) for n, p in m.items()}
    # one table, one area fitted and the other scored, both ways, read as one run
    ways = [conf(tmp_path, f"to_{a}", manifest=m["dogs"], new_uids=f"^{a}") for a in ("NE", "MV")]
    with open(ways[0]) as f:
        ch = ms.load(yaml.safe_load(f))
    assert {u[:2] for u in ch.uid[ch.new]} == {"NE"} and {u[:2] for u in ch.uid[~ch.new]} == {"MV"}
    L = dict(runs=dict(fitted=runs["dogs"], new=ways), reference="stay_rate_k1", n_boot=50, n_shifts=5, out_dir=str(tmp_path / "l"),
             views=dict(movement=dict(model="movement_k1"), habitat=dict(model="measured_k1")),
             questions=[dict(name="habitat", view="habitat", against="movement")])
    s = lenses.read(dict(lenses=L)) or json.load(open(tmp_path / "l" / "lenses.json"))
    assert s["views"]["habitat"]["new"]["n_animals"] == s["views"]["habitat"]["fitted"]["n_animals"] == 10 and s["questions"]["habitat"]["holds"]
    # both kinds fitted together; the second with its own movement and its own weight of a variable
    mv = ["ring", "persistence", "ring_by", "persistence_by"]
    pool = conf(tmp_path, "pool", manifest=m["dogs"], pool=m["cats"], groups=dict(hills=["hill"], trees=["forest"], hills_by=dict(hill=["kind_b"])), k_of={}, k=[1],
                models=dict(stay_rate=dict(move=["ring"]), both=dict(move=mv, reward=["hills", "trees"]), own=dict(move=mv, reward=["hills", "trees", "hills_by"])))
    with open(pool) as f:
        rc = yaml.safe_load(f)
    ch = ms.load(rc)
    assert len(set(ch.uid)) == 20 and set(ch.uid[ch.first["kind_b"] > 0]) == {u for u in ch.uid if u[3:] >= "10"}
    r = ms._read(f"{rc['out_dir']}/fits/both_k1_f0.npz", ms._key(ch, rc["models"]["both"], rc, 1))
    assert r is not None
    # readings
    t0 = pd.to_datetime(tr["time"]).min() if "time" in tr else ch.first["time_start"].min()
    U = sorted(set(ch.uid.astype(str)))
    ref = pd.DataFrame({"animal-id": U, "animal-life-stage": [f"{1 + i % 5} years" for i in range(20)], "animal-sex": ["m", "f", "m", "m"] * 5,
                        "deploy-on-date": pd.Timestamp(t0) - pd.Timedelta("5D"), "deploy-off-date": pd.to_datetime(ch.first["time_start"]).max() + pd.to_timedelta(np.arange(20), "D"),
                        "animal-mortality-type": ["harvest", "", "predation", "vehicle-collision"] * 5})
    ref.loc[3, "animal-life-stage"] = "years"
    ref.to_csv(tmp_path / "ref-data.csv", index=False)
    capsys.readouterr()
    P = dict(runs=dict(runs, none=str(tmp_path / "no.yaml")), reference_csv=str(tmp_path / "ref*.csv"), area=dict(South="^MV", North="^NE"), days=[0, 400],
             traits=[dict(name="age", view="measured_k1", against="movement_k1", trait="age"), dict(name="early", view="measured_k1", trait="age", days=[900, 901]), dict(name="gone", view="nope_k1", trait="age")],
             within=[dict(name="odd", view="measured_k1", against="movement_k1", by="odd_hill"), dict(name="time", view="measured_k1", against="movement_k1", by="days_on_collar")],
             between=dict(pair=["dogs", "cats"], questions=[dict(name="hab", view="measured_k1", against="movement_k1")]),
             people=dict(model="no_hill", columns=dict(hill=["hill", 1], lost=["none", 1]), modes="shared_k2", shrink=20),
             fate=dict(people=["harvest", "vehicle-collision"], predators=["predation"], drop_last_days=0, entry_days=0, min_events=5),
             profiles=dict(models=["shared_k2"], columns=["hill", "forest", "ay_hill", "none"]), n_boot=60, n_shifts=20, out_dir=str(tmp_path / "read"))
    s = ar.read(dict(readings=P))
    out = capsys.readouterr().out
    assert "no.yaml" in out and "no scores of nope_k1" in out and "no none" in out
    g = {k: pd.read_csv(tmp_path / "read" / f"readings_{k}.csv") for k in ("traits", "within", "years", "between", "people", "fate", "profiles")}
    assert g["traits"]["n_animals"].sum() == 19 and len(g["within"]) == 4 and g["within"]["read"].all()
    assert s["animals"] == dict(dogs=10, cats=10) and set(g["between"]["place"]) == {"both areas"} | ({"North", "South"} & set(g["between"]["place"]))
    sign = np.sign(mk_weight(rc, ch))
    assert (np.sign(g["people"]["all"]) == sign).mean() > 0.7                                # the variable left out is found again in each animal
    assert g["fate"].query("cause == 'people'")["read"].any() and len(s["modes_across_species"]["shared_k2"]["pairs"]) == 2


def mk_weight(rc, ch):
    """Weight of hill in the model that has it."""
    r = ms._read(f"{rc['out_dir']}/fits/both_k1_f0.npz", ms._key(ch, rc["models"]["both"], rc, 1))
    cols = ch.features(rc["groups"], ["hills", "trees"])
    return ms._parts(r["theta"], (1, sum(ch.move[t].shape[2] for t in rc["models"]["both"]["move"]), len(cols), (), 0))[0]["w"][0][0]


def test_cox_finds_a_hazard_and_holm_orders():
    rng = np.random.default_rng(0)
    x, s = rng.normal(size=400), np.repeat(["a", "b"], 200)
    t = rng.exponential(np.exp(-0.7 * x) * np.where(s == "a", 1, 5))
    c = rng.exponential(3, 400)
    b, se = ar.cox(np.minimum(t, c), t < c, x, s)
    assert abs(b - 0.7) < 3 * se and 0.03 < se < 0.12
    assert np.allclose(ar.holm([0.01, np.nan, 0.04, 0.03]), [0.03, np.nan, 0.06, 0.06], equal_nan=True)


def test_trait_effect_holds_the_others_fixed():
    rng = np.random.default_rng(0)
    z = rng.integers(0, 2, 60).astype(float)
    x = z + rng.normal(size=60)
    e = ar.trait_effect(2 * z + rng.normal(size=60) * 0.2, x, z[:, None], 200, 0)
    f = ar.trait_effect(x + 2 * z + rng.normal(size=60) * 0.2, x, z[:, None], 200, 0)
    assert abs(e["effect"]) < 0.15 and f["low"] > 0 and f["p"] < 0.02
