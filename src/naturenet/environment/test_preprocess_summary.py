"""preprocess_summary: counts on a known track, checks, and missing runs."""
import pandas as pd

from naturenet.environment.movement_preprocess_pipeline import run_movement_track_preprocess
from naturenet.environment.preprocess_summary import run


def test_summary_and_checks(tmp_path):
    # 0 -> stay -> one cell east -> three cells east, then a 12 h gap that stays inside the segment, then a stay
    lon = [-120.995, -120.995, -120.985, -120.955, -120.955]
    t = pd.to_datetime("2020-01-01") + pd.to_timedelta([0, 4, 8, 12, 24], unit="h")
    csv = tmp_path / "m.csv"
    pd.DataFrame(dict(uid="A1", timestamp=t, latitude=48.005, longitude=lon)).to_csv(csv, index=False)
    d = tmp_path / "nn"
    run_movement_track_preprocess(dict(movement_csv=str(csv), out_dir=str(d), df_dir=str(d), run_uid="x",
                                       df_run_uid="x", lon_bounds=[-121.0, -120.0], lat_bounds=[48.0, 49.0],
                                       grid_res_lon=0.01, grid_res_lat=0.01, max_gap_days=0.5, max_segment_len=None))
    base = dict(dir=str(d), timestep_h=4, min_seq_len=3)
    df = run(dict(runs=[dict(base, df_run_uid="x"), dict(base, df_run_uid="absent")],
                  checks=dict(on_schedule_frac=[0.95, None], multi_cell_frac=[None, 0.3]),
                  out_csv=str(tmp_path / "o" / "s.csv")))
    a, b = df.iloc[0], df.iloc[1]
    assert (a.n_steps, a.n_animals_usable, a.max_interval_h) == (4, 1, 12.0)
    assert (a.stay_frac, a.one_cell_frac, a.multi_cell_frac, a.on_schedule_frac) == (0.5, 0.25, 0.25, 0.75)
    assert a.verdict == "review" and "on_schedule_frac" in a.failed_checks and "multi_cell" not in a.failed_checks
    assert b.verdict == "missing"
