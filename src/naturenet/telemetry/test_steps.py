"""Step tables: Bassing-style coordinate-free frames and georeferenced tracks share one layout."""
import os

import numpy as np
import pandas as pd
import pytest

from naturenet.telemetry import steps
from naturenet.telemetry.schema import read_manifest, require, write_manifest


def _bassing_frame(code, n=40, area="NE"):
    t = pd.date_range("2019-07-01", periods=n, freq="4h")
    return pd.DataFrame(dict(ID=f"{code}1_1", step=np.r_[np.nan, np.full(n - 1, 250.0)],
                             angle=np.r_[np.nan, np.zeros(n - 1)], time=t, AnimalID=f"{code}1",
                             TRI=0.1, PercOpen=0.3, Dist2Road=100.0, SnowCover="0", COUG_RSF=0.2, WOLF_RSF=-0.1,
                             hour=t.hour, hour_fix=t.hour, daytime="1", Season="Summer19", StudyArea=area))


def test_rdata_frames_to_species_manifests(tmp_path, monkeypatch):
    frames = {"elk_smr": _bassing_frame("elk"), "wolf_smr_NE": _bassing_frame("wolf"),
              "wolf_wtr_OK": _bassing_frame("wolf", area="OK")}
    monkeypatch.setattr(steps, "read_rdata_frames", lambda path, obj=None, names=None: frames)
    src = tmp_path / "crwOut.RData"
    src.write_bytes(b"x")
    cfg = dict(source=dict(rdata=str(src)), timestep_h=4, out_dir=str(tmp_path / "o"),
               species=dict(elk=dict(dataset_id="wppp_elk", species="Cervus canadensis"),
                            wolf=dict(dataset_id="wppp_wolves", species="Canis lupus"),
                            coug=dict(dataset_id="wppp_cougars", species="Puma concolor")))
    out = steps.run_rdata(cfg)
    assert set(out) == {"elk", "wolf"}                        # cougar table absent -> warning, no manifest
    m = read_manifest(tmp_path / "o" / "wppp_wolves_steps_manifest.json")
    require(m, "fit_step_hmm")
    assert not m["capabilities"].get("georeferenced_locations")
    df = steps.read_steps(m["steps"])
    assert set(df["study_area"]) == {"NE", "OK"} and set(df["season"]) == {"Summer"}
    assert {"TRI", "COUG_RSF", "WOLF_RSF"} <= set(m["covariates"]) and df["daytime"].dtype.kind in "fiu"


def test_tracks_to_steps(tmp_path):
    t = list(pd.date_range("2019-07-01", periods=10, freq="4h")) + \
        list(pd.date_range("2019-07-04", periods=5, freq="4h"))       # gap -> second burst
    lat = 48.3 + 0.001 * np.arange(15)
    tr = pd.DataFrame(dict(uid="C1", timestamp=t, latitude=lat, longitude=-117.7))
    mv = tmp_path / "coy_4h.csv"
    tr.to_csv(mv, index=False)
    write_manifest(str(tmp_path / "coy_manifest.json"),
                   dict(dataset_id="coy", species="Canis latrans",
                        capabilities=dict(georeferenced_locations=True, timestamps=True, ordered_trajectories=True)))
    cfg = dict(manifest=str(tmp_path / "coy_manifest.json"), movement_csv=str(mv), timestep_h=4,
               study_areas=dict(OK=dict(lon=[-121.2, -119.0]), NE=dict(lon=[-119.0, -116.5])),
               seasons=dict(Summer=[7, 8, 9], Winter=[12, 1, 2]), dataset_id="coy_steps", out_dir=str(tmp_path))
    m = steps.run_tracks(cfg)
    require(m, "fit_step_hmm")
    df = steps.read_steps(m["steps"])
    assert df["track_id"].nunique() == 2
    s = df.groupby("track_id")["step_m"].apply(lambda x: x.notna().sum()).sort_values().tolist()
    assert s == [4, 9]
    assert np.allclose(df["step_m"].dropna(), 111.2, atol=1.0)                 # 0.001 deg lat
    assert np.allclose(df["angle"].dropna(), 0.0, atol=1e-6)
    assert set(df["study_area"]) == {"NE"} and set(df["season_id"]) == {"Summer19"}


def test_table_code():
    codes = {"md", "elk", "wtd", "coug", "wolf"}
    names = ["md_smr", "mdData_smr", "crwOut_MD_smr", "cougData_smr_OK", "crwOut_WOLF_wtr_NE", "hmm_all"]
    assert [steps.table_code(n, codes) for n in names] == ["md", "md", "md", "coug", "wolf", None]


def test_rdata_reader_scaled_columns_and_posixct():
    """Fixture made in R: named list, scale() columns (n x 1 matrices), POSIXct, factors, momentuHMMData class."""
    pytest.importorskip("rdata")
    path = os.path.join(os.path.dirname(__file__), "testdata", "wppp_like.RData")
    got = steps._frames_from_rdata_py(path)
    assert list(got) == ["mdData_smr", "cougData_wtr_NE"]
    d = steps.canonical_steps(got["mdData_smr"], "x", "y")
    assert d["TRI"].dtype.kind == "f" and d["TRI"].notna().all()
    assert str(d["timestamp"].iloc[0]) == "2019-07-01 08:00:00"
    assert d["daytime"].dtype.kind in "fiu" and set(d["SnowCover"]) <= {0, 1} and set(d["season"]) == {"Summer"}
