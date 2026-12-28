import json
import os

from naturenet.drivers.collect_results import collect


def test_collect_tables_missing_and_explode(tmp_path):
    a = tmp_path / "audit" / "canada_wolves"
    a.mkdir(parents=True)
    (a / "audit_summary.json").write_text(json.dumps({"n": 3, "rec": {"timestep_h": 2}}))
    (a / "steps.csv").write_text("timestep_h,frac\n2,0.8\n4,0.9\n")
    b = tmp_path / "choice" / "zebra" / "benchmark"
    b.mkdir(parents=True)
    (b / "benchmark_summary.json").write_text(json.dumps({"n": 5, "models": {"habitat": {"ll": -1.0},
                                                                           "encounter": {"ll": -0.9}}}))
    cfg = dict(out_dir="{R}/results", vars={"R": str(tmp_path)}, sections=[
        dict(name="audit", kind="json", paths=["{R}/audit/*/audit_summary.json"],
             fields="audit/(?P<dataset>[^/]+)/"),
        dict(name="steps", kind="csv", paths=["{R}/audit/*/steps.csv"], fields="audit/(?P<dataset>[^/]+)/",
             where="timestep_h == 2"),
        dict(name="bench", kind="json", paths=["{R}/choice/*/benchmark/benchmark_summary.json"], explode="models"),
        dict(name="absent", kind="csv", paths=["{R}/nothing/*.csv"]),
    ])
    meta = collect(cfg)
    od = tmp_path / "results"
    assert meta["sections"]["absent"]["n_files"] == 0
    import pandas as pd
    t = pd.read_csv(od / "tables" / "audit.csv")
    assert t.loc[0, "dataset"] == "canada_wolves" and t.loc[0, "rec.timestep_h"] == 2
    assert len(pd.read_csv(od / "tables" / "steps.csv")) == 2
    assert sorted(pd.read_csv(od / "tables" / "bench.csv")["item"]) == ["encounter", "habitat"]
    md = (od / "RESULTS.md").read_text()
    assert "_missing" in md and "| 2 | 0.8 |" in md and "| 4 |" not in md
    assert os.path.exists(od / "collect_meta.json")


def test_explode_a_list_of_records(tmp_path):
    (tmp_path / "s.json").write_text(json.dumps(dict(created="now", cycles=[dict(cycle="24h", hit=0.9), dict(cycle="12h", hit=0.5)])))
    collect(dict(out_dir=str(tmp_path / "r"), vars={}, sections=[
        dict(name="cycles", kind="json", paths=[str(tmp_path / "s.json")], explode="cycles")]))
    import pandas as pd
    t = pd.read_csv(tmp_path / "r" / "tables" / "cycles.csv")
    assert list(t["cycle"]) == ["24h", "12h"] and list(t["hit"]) == [0.9, 0.5] and "created" not in t
