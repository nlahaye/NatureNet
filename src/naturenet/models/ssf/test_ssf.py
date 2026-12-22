"""Tests for clogit recovery, iSSF candidates and the grouped benchmark (synthetic, no network)."""
import json

import numpy as np
import pandas as pd

from naturenet.models.ssf import candidates, clogit, run_choice_benchmark
from naturenet.models.ssf.choice_sets import validate
from naturenet.telemetry.schema import write_manifest


def synth_choices(n_strata=1500, n_alt=8, beta=(1.0, -0.7), seed=0, n_groups=10):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_strata, n_alt, len(beta)))
    u = X @ np.asarray(beta)
    p = np.exp(u - u.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    ch = np.array([rng.choice(n_alt, p=pi) for pi in p])
    rows = []
    for s in range(n_strata):
        for j in range(n_alt):
            rows.append(dict(stratum_id=s, alt_id=j, chosen=int(j == ch[s]), x1=X[s, j, 0], x2=X[s, j, 1],
                             noise=rng.normal(), group_id=f"g{s % n_groups}", uid=f"u{s % (2 * n_groups)}"))
    return pd.DataFrame(rows)


def test_clogit_recovers_beta():
    df = synth_choices()
    validate(df, ["x1", "x2"])
    f = clogit.fit(df, ["x1", "x2"], l2=1e-6)
    assert f.converged
    assert np.allclose(f.beta, [1.0, -0.7], atol=4 * f.se.max() + 0.05)
    assert (f.se > 0).all() and (f.se < 0.1).all()
    sc = clogit.score(df, f)
    assert sc["logp"].mean() > -np.log(8)


def test_offset_correction():
    """Alternatives sampled non-uniformly: the -log q offset removes the proposal bias."""
    rng = np.random.default_rng(1)
    rows = []
    for s in range(1500):
        x = rng.normal(0.8, 1, 10)                    # proposal q = N(0.8, 1)
        logq = -0.5 * (x - 0.8) ** 2
        w = np.exp(0.5 * x - logq)                    # true selection beta = 0.5 against the proposal
        j = rng.choice(10, p=w / w.sum())
        rows += [dict(stratum_id=s, alt_id=k, chosen=int(k == j), x=x[k], log_q=logq[k]) for k in range(10)]
    df = pd.DataFrame(rows)
    f = clogit.fit(df, ["x"], l2=1e-6, offset_col="log_q")
    assert abs(f.beta[0] - 0.5) < 0.12


def test_candidates_shapes():
    rng = np.random.default_rng(0)
    n = 80
    tr = pd.DataFrame(dict(uid="a", timestamp=pd.date_range("2010-01-01", periods=n, freq="2h"),
                           latitude=52 + np.cumsum(rng.normal(0, .01, n)), longitude=-116 + np.cumsum(rng.normal(0, .01, n)),
                           group_id="p"))
    tent = candidates.fit_tentative(tr)
    tab = candidates.build_candidates(tr, tent, n_alt=5)
    assert tab["stratum_id"].nunique() == n - 2
    assert (tab.groupby("stratum_id")["chosen"].sum() == 1).all()
    obs = tab[tab.chosen == 1]
    assert np.allclose(obs["latitude"].to_numpy(), tr["latitude"].to_numpy()[2:])
    assert np.isfinite(tab["log_q"]).all()


def test_benchmark(tmp_path):
    df = synth_choices(n_strata=600)
    df.to_csv(tmp_path / "c.csv", index=False)
    write_manifest(tmp_path / "m.json", dict(dataset_id="s", choices=str(tmp_path / "c.csv"),
                                             capabilities=dict(choice_sets=True)))
    s = run_choice_benchmark.run(dict(manifest=str(tmp_path / "m.json"), n_folds=5, group_col="group_id",
                                      models=dict(noise=["noise"], full=["x1", "x2"],
                                                  ctx={"features": ["x1", "x2"], "context": [], "interact": []}),
                                      baseline="noise", bootstrap=dict(n=200), out_dir=str(tmp_path / "b")))
    g = s["models"]["full"]["vs_noise"]
    assert g["gain"] > 0 and g["ci95"][0] > 0
    assert s["models"]["full"]["top1"] > s["models"]["noise"]["top1"]
    assert json.load(open(tmp_path / "b" / "benchmark_summary.json"))["group_col"] == "group_id"


def test_encounter_indicator(tmp_path):
    import pandas as pd
    from naturenet.models.ssf.build_issf import encounter_indicator
    tab = pd.DataFrame({"uid": ["z1", "z1", "z1", "z2"],
                        "time": pd.to_datetime(["2010-01-01 00:00", "2010-01-01 10:00", "2010-01-03 00:00",
                                                "2010-01-01 10:00"])})
    p = tmp_path / "enc.csv"
    pd.DataFrame({"uid_a": ["l1", "l1"], "uid_b": ["z1", "z2"], "time_a": ["2010-01-01 05:00Z"] * 2,
                  "time_b": ["2010-01-01 05:00Z"] * 2, "dist_km": [0.5, 3.0]}).to_csv(p, index=False)
    out = encounter_indicator(tab, {"encounters_csv": str(p), "side": "b", "max_km": 1.0, "window_h": 24})
    assert out.tolist() == [0.0, 1.0, 0.0, 0.0]


def test_missing_inputs_warn_and_skip(tmp_path, capsys):
    from naturenet.models.ssf import build_issf, run_choice_benchmark
    miss = str(tmp_path / "missing_manifest.json")
    assert build_issf.run(dict(manifest=miss, out_dir=str(tmp_path / "issf"), movement_csv="x.csv")) is None
    assert run_choice_benchmark.run(dict(manifest=miss, out_dir=str(tmp_path / "bench"), models={})) is None
    assert capsys.readouterr().out.count("manifest not found, skipping") == 2
    assert not (tmp_path / "issf").exists()


def test_choice_table_multi_file_txt_recode(tmp_path):
    import pandas as pd
    from naturenet.models.ssf.choice_sets import load_choice_table
    for tag, tac in (("a", "Tactic"), ("b", "Control")):
        rows = [dict(id="Z1", strata=s, case=int(k == 0), TacticCont=tac, **{"Step Length": 10.0 + k, "Bushland-1": k % 2})
                for s in range(3) for k in range(4)]
        pd.DataFrame(rows).to_csv(tmp_path / f"SSF_{tag}.txt", sep="\t", index=False)
    cfg = dict(dataset_id="z", out_dir=str(tmp_path / "out"),
               paths=[{"path": str(tmp_path / "SSF_a.txt"), "tag": "a", "context": {"late": 0}},
                      {"path": str(tmp_path / "SSF_b.txt"), "tag": "b", "context": {"late": 1}},
                      str(tmp_path / "missing.txt")],
               columns={"id": "uid", "strata": "stratum_id", "case": "chosen", "TacticCont": "lion_recent",
                        "Step Length": "step_length", "Bushland-1": "bushland_1"},
               recode={"lion_recent": {"Tactic": 1, "Control": 0}},
               features=["step_length", "bushland_1"], context=["lion_recent", "late"])
    df = load_choice_table(cfg)
    assert df["stratum_id"].nunique() == 6                      # strata kept apart across files
    assert set(df.loc[df["late"] == 0, "lion_recent"]) == {1}
    assert (df.loc[df["alt_id"] == 0, "chosen"] == 1).all()
    assert (tmp_path / "out" / "z_manifest.json").exists()
    assert load_choice_table(dict(cfg, paths=[str(tmp_path / "none.txt")])) is None


def test_choice_table_true_false_strings(tmp_path):
    import pandas as pd
    from naturenet.models.ssf.choice_sets import load_choice_table
    pd.DataFrame(dict(ID="E1", step_id_=[1, 1, 2, 2], case_=["TRUE", "FALSE", "TRUE", "FALSE"],
                      **{"elev.z": [0.1, 0.2, 0.3, 0.4]})).to_csv(tmp_path / "e.csv", index=False)
    df = load_choice_table(dict(dataset_id="e", path=str(tmp_path / "e.csv"), out_dir=str(tmp_path / "o"),
                                columns={"ID": "uid", "step_id_": "stratum_id", "case_": "chosen", "elev.z": "elev_z"},
                                features=["elev_z"]))
    assert df["chosen"].tolist() == [1, 0, 1, 0]


def test_choice_table_loose_headers_and_missing_context(tmp_path, capsys):
    import json
    import pandas as pd
    from naturenet.models.ssf.choice_sets import load_choice_table
    rows = [dict(ID="Z1", Strata=s, Case=int(k == 0), **{"Tactic.Cont": " tactic", "Step.Length": 10.0 + k})
            for s in range(3) for k in range(4)]
    pd.DataFrame(rows).to_csv(tmp_path / "a.txt", sep="\t", index=False)
    cfg = dict(dataset_id="z", out_dir=str(tmp_path / "out"), path=str(tmp_path / "a.txt"),
               columns={"id": "uid", "strata": "stratum_id", "case": "chosen", "TacticCont": "lion_recent",
                        "Step Length": "step_length"},
               recode={"lion_recent": {"Tactic": 1, "Control": 0}},
               features=["step_length", "grassland"], context=["lion_recent"])
    df = load_choice_table(cfg)                                  # case / punctuation-insensitive header match
    assert set(df["lion_recent"]) == {1} and df["stratum_id"].nunique() == 3
    assert "grassland" in capsys.readouterr().out                # missing feature: warned and dropped, not fatal
    man = json.load(open(tmp_path / "out" / "z_manifest.json"))
    assert man["dropped_columns"] == ["grassland"] and man["features"] == ["step_length"]


def test_benchmark_empty_feature_names_it(tmp_path, capsys):
    df = synth_choices(n_strata=30)
    df["ndvi"] = np.nan
    df.to_csv(tmp_path / "c.csv", index=False)
    write_manifest(tmp_path / "m.json", dict(dataset_id="s", choices=str(tmp_path / "c.csv"),
                                             capabilities=dict(choice_sets=True)))
    assert run_choice_benchmark.run(dict(manifest=str(tmp_path / "m.json"), group_col="group_id",
                                         models=dict(a=["x1", "ndvi"]), out_dir=str(tmp_path / "b"))) is None
    assert "ndvi=1.00" in capsys.readouterr().out and not (tmp_path / "b" / "benchmark_summary.json").exists()
