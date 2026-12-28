import json

import numpy as np
import pandas as pd

from naturenet.telemetry import rhythm_timing as rt


def _tracks(rng, peak, days=200, start="2020-01-01"):
    """Animals that move most around ``peak`` (local solar hour), with day-long shared bursts for A and B only."""
    out = []
    t = pd.date_range(start, periods=days * 6, freq="4h")
    solar = (t.hour + 2 - 8) % 24
    burst = rng.normal(0, .6, len(t))
    for u, p in peak.items():
        s = np.exp(.8 * np.cos(2 * np.pi * (solar - p) / 24) + (burst if u in "AB" else rng.normal(0, .6, len(t))))
        a = rng.uniform(0, 2 * np.pi, len(t))
        x = np.zeros((len(t), 2))
        for i in range(1, len(t)):
            x[i] = x[i - 1] * .7 + s[i - 1] * np.array([np.cos(a[i]), np.sin(a[i])])
        out.append(pd.DataFrame(dict(uid=u, timestamp=t, latitude=48.4 + x[:, 0] / rt.KM + ("ABCDEF".index(u)) * .1, longitude=-120 + x[:, 1] / 73.8)))
    return pd.concat(out, ignore_index=True)


def test_run_finds_peak_habit_and_synchrony(tmp_path):
    rng = np.random.default_rng(0)
    tr = _tracks(rng, dict(A=2, B=2, C=8, D=14, E=20, F=20))
    tr.to_csv(tmp_path / "t.csv", index=False)
    (tmp_path / "m.json").write_text(json.dumps(dict(dataset_id="x", tracks="unused")))
    cfg = dict(source_manifest=str(tmp_path / "m.json"), tracks=str(tmp_path / "t.csv"), dataset_id="x_windows", out_dir=str(tmp_path / "o"),
               track_step_h=4, pairs=[["A", "B"], ["E", "F"]], n_resamples=200)
    assert rt.run(cfg)
    s = json.load(open(tmp_path / "o" / "timing_summary.json"))
    w = pd.read_csv(tmp_path / "o" / "timing_windows.csv")
    for u, p in (("A", 2), ("D", 14)):
        z = np.angle(np.exp(2j * np.pi * w.loc[w.group_id == u, "peak24"] / 24).mean()) / 2 / np.pi * 24 % 24
        assert abs((z - p + 12) % 24 - 12) < 2.5
    assert s["peak_repeats_within_animal"]["peak24"]["p"] < .01
    y = pd.DataFrame(s["pairs"]).query("part == 'all'").set_index("pair")
    assert y.loc["A_B", "r_same_time"] > .3 and y.loc["A_B", "p"] < .05
    assert abs(y.loc["E_F", "r_same_time"]) < .15              # the same peak hour alone is not synchrony


def test_windows_label_ranging():
    t = pd.date_range("2020-01-01", periods=180 * 6, freq="4h")
    la = np.where(t < "2020-03-31", 48.4, 48.4 + .2)
    _, w = rt.cut(pd.DataFrame(dict(uid="A", timestamp=t, latitude=la, longitude=-120.)), 45, {})
    assert w["trip"].tolist() == ["resident", "resident", "ranging", "resident"]
