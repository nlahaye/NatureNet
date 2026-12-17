"""A PROJ_DATA without proj.db (as set by some pixi / conda activations) is repaired by ensure_proj_data."""
import os
import subprocess
import sys

import pytest

pytest.importorskip("rasterio")
SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CODE = ("import rasterio\nfrom naturenet.environment.proj_env import ensure_proj_data\nd = ensure_proj_data()\n"
        "assert d and os.path.isfile(os.path.join(d, 'proj.db')) and os.environ['PROJ_DATA'] == d\n"
        "from rasterio.crs import CRS\nassert CRS.from_epsg(4326).to_epsg() == 4326\n")


def test_bad_proj_data_fixed(tmp_path):
    env = dict(os.environ, PROJ_DATA=str(tmp_path), PROJ_LIB=str(tmp_path), PYTHONPATH=SRC)
    r = subprocess.run([sys.executable, "-c", "import os\n" + CODE], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_export(tmp_path):
    env = dict(os.environ, PROJ_DATA=str(tmp_path), PYTHONPATH=SRC)
    r = subprocess.run([sys.executable, "-m", "naturenet.environment.proj_env", "--export"], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.startswith("export PROJ_DATA=") and str(tmp_path) not in r.stdout
