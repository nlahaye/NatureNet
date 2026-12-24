"""SIT-FUSE output without child heads: .no_heir rasters as parent states, padded to the environment grid."""
import json
import pickle

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("osgeo")
pytest.importorskip("cv2")
rasterio = pytest.importorskip("rasterio")


def _setup(tmp_path):
    H, W = 20, 30
    full = np.arange(H * W).reshape(H, W) % 7
    shapes = {0: (H, W), 8: (H - 3, W - 2)}      # scene 8: nothing valid in the last rows / columns
    for t, (h, w) in shapes.items():
        a = (full[:h, :w] / 1000.0).astype("float32")
        a[0, 0] = -0.001
        with rasterio.open(tmp_path / f"s_t{t}.zarr.no_heir.clust.data_6clusters.no_geo.tif", "w", driver="GTiff",
                           height=h, width=w, count=1, dtype="float32") as d:
            d.write(a, 1)
    seg = pd.DataFrame(dict(timestamp=["2020-01-01 00:00:00", "2020-01-09 00:00:00"]))
    pd.to_pickle({"a": [seg]}, tmp_path / "u_dfs.pkl")
    pd.DataFrame(dict(t=[0, 8], date=["2020-01-01", "2020-01-09"], complete=[True, True])).to_csv(
        tmp_path / "idx.csv", index=False)
    (tmp_path / "meta.json").write_text(json.dumps(dict(grid=dict(shape=[H, W]))))
    return full, dict(df_uid="u", df_dir=str(tmp_path), out_dir=str(tmp_path / "env_clusters") + "/",
                      output_uid="final_env_maps_", scene_index_csv=str(tmp_path / "idx.csv"), sit_fuse_output=True,
                      cluster_scale=1000, zero_label_valid=True, allow_missing_scenes=True, land_fill=-1,
                      env_meta_json=str(tmp_path / "meta.json"), cluster_level="parent", label_input="parent",
                      scene_file_template=str(tmp_path / "s_t{i}.zarr.no_heir.clust.data_*clusters.no_geo.tif"))


def test_no_heir_parent_states_padded(tmp_path):
    from naturenet.models.feature_rep.env_data_format import run
    full, conf = _setup(tmp_path)
    run(conf)
    out = tmp_path / "env_clusters"
    assert json.loads((out / "final_env_maps__level.json").read_text())["n_clusters"] == 7
    with open(out / "final_env_maps_u.pkl", "rb") as f:
        m0, m8 = pickle.load(f)["a"][0]
    assert m0.shape == m8.shape == full.shape
    assert m0[0, 0] == -1 and np.array_equal(m0.ravel()[1:], full.ravel()[1:])
    assert np.array_equal(m8[1:17, :28], full[1:17, :28]) and (m8[17:] == -1).all() and (m8[:, 28:] == -1).all()


def test_missing_fine_rasters_hint(tmp_path):
    from naturenet.models.feature_rep.env_data_format import run
    _, conf = _setup(tmp_path)
    conf.update(cluster_level="fine", label_input="fine",
                scene_file_template=conf["scene_file_template"].replace(".no_heir", ""))
    with pytest.raises(ValueError, match="no child heads"):
        run(conf)
