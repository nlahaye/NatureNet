"""env_data_format creates a missing out_dir (e.g. <df_dir>/env_clusters/) before writing the first track."""
import os

import pandas as pd
import pytest

pytest.importorskip("osgeo")
pytest.importorskip("cv2")


def test_out_dir_created(tmp_path):
    from naturenet.models.feature_rep.env_data_format import gen_scene_list
    seg = pd.DataFrame(dict(timestamp=pd.date_range("2020-01-01", periods=3, freq="4h").astype(str)))
    pd.to_pickle({"a": [seg]}, tmp_path / "u_dfs.pkl")
    (tmp_path / "s_t0.zarr").mkdir()
    pd.DataFrame(dict(t=[0], date=["2020-01-01"], complete=[True])).to_csv(tmp_path / "idx.csv", index=False)
    out = str(tmp_path / "new" / "env_clusters") + "/"
    gen_scene_list(dict(df_uid="u", df_dir=str(tmp_path), out_dir=out, output_uid="maps_", store_paths=True,
                        scene_index_csv=str(tmp_path / "idx.csv"),
                        scene_file_template=str(tmp_path / "s_t{i}.zarr")))
    assert os.path.exists(out + "maps_a.pkl")
