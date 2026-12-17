"""Tests for naturenet.misc.gather_outputs on a synthetic run tree (both species specs)."""
import csv
import os
import zipfile

import pytest

from naturenet.misc.gather_outputs import glob_re, main

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def touch(p, n=10):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(os.urandom(n))


def test_glob_re():
    assert glob_re("**").match("a/b/c.png")
    assert glob_re("*/plots/**").match("hiql_kin/plots/x/y.png")
    assert not glob_re("*/plots/**").match("hiql_kin/x.png")
    assert glob_re("*/*").match("hiql_kin/x.csv") and not glob_re("*/*").match("a/b/c.csv")
    assert glob_re("lagged_inputs*/**").match("lagged_inputs_avl/a.csv")
    assert glob_re("**/__pycache__/**").match("__pycache__/a.txt")


@pytest.mark.parametrize("sp", ["whales", "sharks"])
def test_gather(tmp_path, sp):
    R, S, out = tmp_path / "R", tmp_path / "S", tmp_path / "out"
    keep = ["final/hiql_kin/plots/map.png", "final/hiql_kin/reward_env_projection/reward_projection_coefficients.csv",
            "final/hiql_kin/WHALE_cv.csv", "final/hiql_kin/plots/series_hiavi_s1/a_time_series_pd.csv",
            "final/exploit_explore/hiql_kin/ee.csv", "final/time_series_kin/x/correlation_results.csv",
            "final/decision_context/dc.png", "scales_kin/HIQL_scales_summary.csv", "animations/a.mp4",
            "drivers/habitat_tests/features.csv", "ll_comparison_kin_nn/ll.png", "multiagent/multiagent_kin/plots/p.png",
            "manuscript_kin/ms_T1.csv", "levels/ll_comparison/l.png", "audit_pipeline/report.md"]
    drop = ["final/hiql_kin/WHALE_5_12345_hiavi.npz", "final/hiql_kin/plots/state_reward_hiavi_s1.npy",
            "drivers/habitat_tests/lagged_inputs/big.csv", "scales_kin/X_test_KF_0.npz"]
    for p in keep + drop:
        touch(R / p)
    touch(R / "manuscript_kin" / "huge.csv", 3 * 2 ** 20)                    # over --max_file_mb 1
    os.symlink(R / "manuscript_kin" / "ms_T1.csv", R / "levels" / "link.csv")  # symlinked input: skipped
    touch(S / f"available_outputs_{sp}.yaml"); touch(S / f"available_outputs_{sp}" / "status.csv")
    touch(S / f"available_outputs_{sp}" / "logs" / "plots_hiavi.log"); touch(S / f"available_outputs_{sp}" / "markers" / "j.done")
    touch(S / f"available_outputs_{sp}" / "claims" / "j")
    spec = os.path.join(HERE, "config", "v2", "gather", f"{sp}_available_outputs.yaml")
    rc = main(["-y", spec, "--vars", f"R={R}", f"S={S}", f"SF={tmp_path}/sf", f"SEA={tmp_path}/sea", f"NN={os.path.dirname(HERE)}",
               "--out", str(out), "--stamp", "t", "--max_file_mb", "1", "--split_mb", "0"])
    assert rc == 0
    d = out / f"{sp}_available_outputs_t"
    names = set()
    for z in d.glob("*.zip"):
        names |= set(zipfile.ZipFile(z).namelist())
    base = {n.split("/", 2)[2] if n.split("/")[0] != "launcher" else n for n in names}
    for p in keep:
        assert any(n.endswith(p.split("/", 1)[1]) for n in names), p
    for p in drop:
        assert not any(n.endswith(os.path.basename(p)) for n in names), p
    assert "launcher/available_outputs_" + sp + "/logs/plots_hiavi.log" in names
    assert "launcher/available_outputs_" + sp + "/markers/j.done" in names
    assert not any("/claims/" in n for n in names)
    assert any(n.startswith("configs/v2/plots/" + sp + "_animations") for n in names)
    # each file in exactly one group (finals excludes the series / ee / time-series / decision-context dirs)
    assert sum(n.endswith("a_time_series_pd.csv") for n in names) == 1
    assert sum(n.endswith("ee.csv") for n in names) == 1
    rows = list(csv.DictReader(open(d / "MANIFEST.csv")))
    st = {os.path.basename(r["source"]): r["status"] for r in rows}
    assert st["huge.csv"].startswith("skipped: > max_file_mb") and st["link.csv"] == "skipped: symlink"
    assert any(r["status"] == "missing root" and r["group"] == "seascape" for r in rows)
    assert (d / "SUMMARY.md").exists() and base


def test_split_and_dry(tmp_path):
    R = tmp_path / "R"
    for i in range(5):
        touch(R / "animations" / f"a{i}.mp4", 2 ** 20)
    spec = os.path.join(HERE, "config", "v2", "gather", "whales_available_outputs.yaml")
    a = ["-y", spec, "--vars", f"R={R}", f"S={tmp_path}/S", "--out", str(tmp_path / "o"), "--stamp", "t", "--only", "animations"]
    assert main(a + ["--dry_run"]) == 0 and not (tmp_path / "o").exists()
    assert main(a + ["--split_mb", "2.5"]) == 0
    zs = sorted((tmp_path / "o" / "whales_available_outputs_t").glob("animations_part*.zip"))
    assert len(zs) == 3 and sum(len(zipfile.ZipFile(z).namelist()) for z in zs) == 5
    with pytest.raises(SystemExit):
        main(a[:-2] + ["--only", "nope"])
