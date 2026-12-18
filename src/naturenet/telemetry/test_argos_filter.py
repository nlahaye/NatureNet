"""Synthetic checks for the Argos speed / angle / duplicate filter."""
import numpy as np
import pandas as pd

from naturenet.telemetry.argos_filter import DEFAULTS, filter_track


def _track(n=40, step_deg=0.01, dt_h=3.0):
    t = pd.Timestamp("2015-07-01") + pd.to_timedelta(np.arange(n) * dt_h, unit="h")
    lat = 34.0 + np.arange(n) * step_deg
    lon = np.full(n, -120.0) + 0.002 * np.sin(np.arange(n))
    return pd.DataFrame(dict(uid="a", timestamp=t, latitude=lat, longitude=lon, lc=["2"] * n))


def _cfg(**kw):
    c = dict(DEFAULTS)
    c.update(kw)
    return c


def test_clean_track_keeps_everything():
    f = filter_track(_track(), _cfg())
    assert f["drop"].sum() == 0


def test_spike_flagged_by_speed_or_angle():
    df = _track()
    df.loc[20, "latitude"] += 1.0                    # ~111 km out and back in 3 h
    f = filter_track(df, _cfg())
    assert f.loc[20, "drop"] == 1
    assert f["drop"].sum() == 1


def test_duplicate_time_keeps_best_lc_and_repeat_flag_not_dropped():
    df = _track(10)
    dup = df.iloc[[4]].copy()
    dup["lc"] = "B"
    dup["latitude"] += 0.001
    df = pd.concat([df, dup]).sort_values(["timestamp", "lc"]).reset_index(drop=True)
    df.loc[8, ["latitude", "longitude"]] = df.loc[7, ["latitude", "longitude"]].to_numpy()
    f = filter_track(df, _cfg())
    i_b = df.index[(df["lc"] == "B")][0]
    assert f.loc[i_b, "flag_dup_time"] == 1 and f["flag_dup_time"].sum() == 1
    assert f.loc[8, "flag_repeat_position"] == 1 and f.loc[8, "drop"] == 0


def test_lc_z_dropped():
    df = _track(10)
    df.loc[3, "lc"] = "Z"
    f = filter_track(df, _cfg())
    assert f.loc[3, "flag_lc"] == 1 and f.loc[3, "drop"] == 1
