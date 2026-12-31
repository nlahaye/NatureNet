"""Plan 21 lenses end to end on simulated tracks whose choices follow measured habitat (no network)."""
import json

import numpy as np
import pandas as pd
import yaml

from naturenet.models.irl import lenses
from naturenet.models.irl import map_swirl as ms
from naturenet.models.irl import map_swirl_known as mk
from naturenet.models.ssf.ring_candidates import build

SMALL = dict(size=90, n_animals=8, n_steps=120, n_classes=12, ring_edges_km=[0, 0.5, 1, 2])


def test_lenses_on_fitted_and_new_animals(tmp_path, capsys):
    o = {**mk.DEFAULT, **SMALL}
    tr, lay, _, _, grid, _ = mk.simulate("measured", o, np.random.default_rng(1))
    files = []
    for name, keep in (("first", lambda u: u < "a05"), ("other", lambda u: u >= "a05")):
        tab, info = build(tr[keep(tr["uid"])], grid, o["ring_edges_km"], 2.5, 4)
        r, c = tab["cell"].to_numpy() // grid.nx, tab["cell"].to_numpy() % grid.nx
        for k, v in lay.items():
            tab[k] = v[r, c]
        tab["has"] = (tab["stratum_id"] % 2 == 0).astype(float)          # half of the steps have a history
        tab.to_parquet(tmp_path / f"{name}.parquet", index=False)
        files.append(tmp_path / f"{name}.json")
        files[-1].write_text(json.dumps(dict(choices=str(tmp_path / f"{name}.parquet"), ring_candidates=info)))
    mv = ["ring", "persistence"]
    models = dict(stay_rate=dict(move=["ring"]), movement=dict(move=mv), measured=dict(move=mv, reward=["env"]),
                  fixed=dict(move=mv, reward=["env"], constant_switching=True),
                  plan05=dict(move=mv, reward=["env"], plan=dict(discount=0.5, steps=2, neighbours=6)),
                  actions=dict(move=mv, actions=dict(places=2)), net=dict(move=mv, reward=["env"], net=dict(hidden=4)))
    base = dict(manifest=str(files[0]), groups=dict(env=["hill", "forest"]), switching=["hill"], n_folds=2, l2_grid=[1, 10], n_starts=1,
                max_iter=40, models=models, k=[1, 2], k_of=dict(stay_rate=[1], movement=[1], net=[1]), bootstrap=dict(n=50))
    runs = {}
    for run, extra in (("fitted", {}), ("new", dict(new_animals=str(files[1])))):
        c = dict(base, out_dir=str(tmp_path / run), **extra)
        runs[run] = tmp_path / f"{run}.yaml"
        runs[run].write_text(yaml.safe_dump(c))
        ms.main(["-y", str(runs[run]), "--k", "1", "--k", "2", "--summary"])
    views = dict(step_selection=dict(model="measured_k1"), hmm_ssf=dict(model="fixed_k2"), swirl=dict(model="measured_k2"),
                 planning=dict(model="plan05_k2"), map_free=dict(model="actions_k2"), flexible=dict(model="net_k1"), gone=dict(model="nope_k1"))
    qs = [dict(name="habitat", ask="does habitat add to movement?", view="step_selection", against="movement"),
          dict(name="planning", view="planning", against="swirl"), dict(name="flexible", view="flexible", against="step_selection"),
          dict(name="switching", view="swirl", against="hmm_ssf"), dict(name="lost", view="gone", against="movement"),
          dict(name="half", view="step_selection", against="movement", only="has"), dict(name="none", view="step_selection", against="movement", only="no_column")]
    cfg = dict(lenses=dict(runs={k: str(v) for k, v in runs.items()} | dict(other=str(tmp_path / "none.yaml")), views=views, questions=qs,
                           n_boot=50, n_shifts=5, out_dir=str(tmp_path / "lenses")))
    p = tmp_path / "l.yaml"
    p.write_text(yaml.safe_dump(cfg))
    lenses.main(["-y", str(p)])
    out = capsys.readouterr().out
    assert "no scores of nope_k1" in out and "none.yaml" in out
    s = json.load(open(tmp_path / "lenses" / "lenses.json"))
    assert s["questions"]["habitat"]["holds"] and s["questions"]["habitat"]["fitted"] and s["questions"]["habitat"]["new"]
    assert s["questions"]["lost"]["holds"] is False and s["views"]["swirl"]["fitted"]["n_animals"] == 5 and s["views"]["swirl"]["new"]["n_animals"] == 3
    q = pd.read_csv(tmp_path / "lenses" / "lens_questions.csv").query("animals == 'fitted'").set_index("name")
    assert 0.3 < q.loc["half", "n_steps"] / q.loc["habitat", "n_steps"] < 0.7 and q.loc["half", "gain"] > 0
    assert not q.loc["half", "passes"] and not s["questions"]["none"]["holds"] and "no column no_column" in out      # 5 animals are too few
    m = pd.read_csv(tmp_path / "lenses" / "lens_modes.csv")
    assert {"hmm_ssf", "swirl", "planning", "map_free"} >= set(m["a"]) | set(m["b"]) and (m["same_steps"] <= 1).all()
    w = pd.read_csv(tmp_path / "lenses" / "lens_where.csv")
    assert {"fitted", "new"} >= set(w["animals"]) and len(w)
