"""Classes beside choice tables, and published snow tables with a known way of choosing (no network)."""
import json

import numpy as np
import pandas as pd
import yaml

from naturenet.models.ssf import class_columns, snow_predators


def test_classes_group_like_cells_and_the_placebo_does_not(tmp_path, capsys):
    rng = np.random.default_rng(0)
    n, m = 300, 6
    t = pd.DataFrame(dict(stratum_id=np.repeat(np.arange(n), m), alt_id=np.tile(np.arange(m), n), row=rng.integers(0, 40, n * m), col=rng.integers(0, 40, n * m)))
    kind = (t["row"] // 10).to_numpy()
    t["ndvi"], t["snow"], t["time"] = kind + rng.normal(size=n * m) * 0.02, -kind + rng.normal(size=n * m) * 0.02, pd.Timestamp("2020-01-01")
    d = tmp_path / "wa_x"
    d.mkdir()
    t.to_parquet(d / "t.parquet")
    (d / "m.json").write_text(json.dumps(dict(choices=str(d / "t.parquet"))))
    c = dict(manifests=[str(d / "m.json"), str(tmp_path / "gone.json")], environment={}, classes=dict(states=dict(template=str(tmp_path / "x_t{t}.tif")), kmeans=dict(columns=["ndvi", "snow", "lost"], k=4)))
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(c))
    class_columns.main(["-y", str(p)])
    out = capsys.readouterr().out
    assert "gone.json" in out and "no SIT-FUSE class rasters" in out and "lost" in out
    g = pd.read_parquet(d / "layers_classes.parquet")
    pure = lambda c: pd.crosstab(kind, g[c].to_numpy()).max(1).sum() / len(g)
    assert pure("km") > 0.98 and pure("km_wrong") < 0.5 and "state" not in g
    class_columns.main(["-y", str(p)])
    assert "kept" in capsys.readouterr().out


def make(rng, path, w):
    rows = []
    for a in range(12):
        for s in range(60):
            d = pd.DataFrame(dict(sl_m=rng.gamma(2, 300, 16), aspect_deg=rng.uniform(0, 360, 16), canopy=rng.uniform(0, 100, 16), canopy_focal=rng.uniform(0, 100, 16), snod=rng.uniform(0, 1.2, 16),
                                  sden=rng.uniform(100, 400, 16), wolf_index=rng.uniform(0, 1, 16), coug_index=rng.uniform(0, 1, 16)))
            d["elev.z"] = rng.normal(size=16)
            soft = np.clip(d["snod"] - 0.25, 0, None) * np.clip(250 - d["sden"], 0, None) / 100
            z = w * soft - d["snod"]
            p = np.exp(z - z.max())
            d["case_"] = 0
            d.loc[rng.choice(16, p=p / p.sum()), "case_"] = 1
            d["indiv_step_n"] = f"an{a:02d}_{s}"
            rows.append(d)
    pd.concat(rows).to_csv(path, index=False)


def test_snow_tables_find_soft_snow_and_leave_animals_out(tmp_path, capsys):
    make(np.random.default_rng(0), tmp_path / "c.csv", -3.0)
    c = dict(snow_predators=dict(tables=dict(coyotes=str(tmp_path / "c.csv"), bobcats=str(tmp_path / "none.csv")), n_folds=3, l2_grid=[1, 10], modes=[2], n_starts=1, n_boot=100, out_dir=str(tmp_path / "o")))
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump(c))
    snow_predators.main(["-y", str(p)])
    assert "none.csv" in capsys.readouterr().out
    s = json.load(open(tmp_path / "o" / "snow_predators.json"))
    r = s["species"]["coyotes"]
    assert r["left_out"] == "animals" and r["n_groups"] == 12 and "bobcats" not in s["species"] and "an00" not in json.dumps(s)
    a = {k: v["passes"] for k, v in r["answers"].items()}
    assert a["depth_vs_base"] and a["snow_vs_depth"] and not a["wolf_vs_snow"] and not a["snow_cougar_vs_predators"] and not a["full_m2_vs_full"]
    g = pd.read_csv(tmp_path / "o" / "snow_surface.csv")
    assert (g.loc[g["comparison"].str.startswith("deep soft"), "log_preference"] < 0).all()
