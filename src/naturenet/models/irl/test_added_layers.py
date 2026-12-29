"""Adding groups one at a time: a real gain stays, noise and a repeat of what is there do not."""
import json

import numpy as np
import pandas as pd

from naturenet.models.irl import added_layers as al


def scores(path, gains, n_animals, seed):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_animals), 300)
    base = rng.normal(-3, 0.5, len(g))
    d = [pd.DataFrame(dict(stratum_id=np.arange(len(g)), group=[f"a{i}" for i in g], model=m, bin=0.0, cell=0.0,
                           total=base + v + (rng.normal(0, 0.02, n_animals)[g] if v == 0 and m != "base_shared_k2" else rng.normal(0, 0.05, len(g)))))
         for m, v in gains.items()]
    path.mkdir()
    pd.concat(d).to_parquet(path / "scores.parquet")


def cfg_of(tmp_path):
    return dict(dirs=dict(fitted=str(tmp_path / "f"), new=str(tmp_path / "n")), groups=["forest", "seismic", "snow"], base="base_shared_k2", suffix="_shared_k2",
                placebo="elsewhere_shared_k2", extra=[["base_shared_k2", "movement_k2"]], bootstrap=dict(n=300), out=str(tmp_path / "o" / "a.json"))


def test_order_keep_and_check(tmp_path):
    g = {"base_shared_k2": 0, "forest_shared_k2": .02, "seismic_shared_k2": .03, "snow_shared_k2": -.01, "elsewhere_shared_k2": -.002, "forest_seismic_shared_k2": .045,
         "seismic_snow_shared_k2": .025, "forest_snow_shared_k2": .01, "forest_seismic_snow_shared_k2": .04, "movement_k2": -.1}
    scores(tmp_path / "f", g, 20, 0)
    scores(tmp_path / "n", dict(g, forest_seismic_shared_k2=.028), 20, 1)          # forest adds nothing on the new animals
    o = al.decide(cfg_of(tmp_path))
    assert o["kept"] == ["seismic", "forest"] and o["not_kept"] == ["snow"] and not o["placebo_passes"]
    assert o["confirmed_on_new_animals"] == dict(seismic=True, forest=False) and o["reward_from_here_on"] == "seismic_shared_k2"
    assert o["comparisons"]["base_shared_k2 vs movement_k2 (new)"]["passes"] and json.load(open(tmp_path / "o" / "a.json"))["kept"] == o["kept"]


def test_nothing_kept_missing_group_and_placebo(tmp_path):
    scores(tmp_path / "f", {"base_shared_k2": 0, "forest_shared_k2": .0005, "snow_shared_k2": -.004, "elsewhere_shared_k2": .01}, 15, 0)
    o = al.decide(cfg_of(tmp_path))                                                # no scores for new animals, no seismic
    assert o["kept"] == [] and o["not_available"] == ["seismic"] and o["reward_from_here_on"] == "base_shared_k2" and o["placebo_passes"]
    assert al.decide(dict(cfg_of(tmp_path), dirs=dict(fitted=str(tmp_path / "none"), new=str(tmp_path / "n")))) is None
