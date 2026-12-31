"""Course correction on simulated animals with known rules."""
import numpy as np
import pandas as pd
import pytest

from naturenet.telemetry import course_correction as cc
from naturenet.telemetry.daily_light import _km, draws

GATE = dict(current_error=.5, line_ahead_km=300, arrival_tries=10)


def _legs(rng, n_animals=150, legs=2):
    L, rows = 0, []
    for a in range(n_animals):
        for _ in range(legs):
            n = rng.integers(12, 35)
            c = np.zeros(n)
            for t in range(n):
                c[t] = .85 * (c[t - 1] if t else rng.normal(0, 8)) + rng.normal(0, 4)
            D = rng.uniform(300, 900) + 85 * np.arange(n)[::-1]
            rows.append(dict(push=c, D=D, leg=np.full(n, L), animal=np.full(n, a)))
            L += 1
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


@pytest.mark.parametrize("rule,low,high", [("hold", -.35, .35), ("hold_arrived", -.35, .35), ("reaim", .7, 1.3), ("line", 1.2, 12)])
def test_push_recovers_rule(rule, low, high):
    rng = np.random.default_rng(0)
    a = _legs(rng)
    noise = dict(sd=8., phi=.4, pos_km=3.)
    s = [cc.push_fit(cc.simulate(rule, a, np.full(len(a["push"]), 85.), noise, dict(gate=GATE), rng), None, boot=False)[0][0] for _ in range(12)]
    assert low < np.median(s) < high


def test_labels():
    f = lambda a, b, c, d: cc.label((a, 0, c), (b, 0, d))         # noqa: E731
    assert f(-.3, .4, .6, 1) == cc.KEEPS and f(.6, 1.4, .6, 1) == cc.REAIMS and f(1.5, 3, .6, 1) == cc.LINE
    assert f(-.3, 1.4, .6, 1) == cc.OPEN and f(-9, 9, -.1, .2) == cc.LEFT and f(.2, .8, .6, 1) == cc.PART


def test_line_position():
    x, b = cc.line_position(0., 0., 0., 20., np.array([1., -1., 0.]), np.array([10., 10., 5.]))
    assert np.allclose(x, [-111.2, 111.2, 0], atol=.2) and np.allclose(b, 90, atol=.01)
    x, b = cc.line_position(45., -160., 37., -122., 45., -160.)
    assert abs(x) < 1e-6 and abs(b - cc.bearing(45., -160., 37., -122.)) < 1e-6
    assert np.allclose(cc.sideways(np.array([1., 0.]), np.array([0., 1.]), np.array([0., 90.])), [1, -1])


def _files(tmp_path, rng, deg=6., km=40., w=.6):
    """Two trips per animal. Homeward: aim with a known error; outbound: a weight w on the own earlier, curved route."""
    D, T = [], []
    home = (37., -122.)
    for a in range(60):
        bend, first = rng.uniform(-12, 12), None
        for trip in range(2):
            u, h0 = f"{a}_{trip}", 24. * (400 * trip + a)
            la, lo, p = home[0], home[1], []
            e = 0.
            for t in range(26):
                base = 300 + bend * np.cos(t / 25 * np.pi)
                if trip:
                    r, g, _ = cc.along_route(np.array([[la, lo]]), first, first[-1], 200)
                    base = g[0] + w * cc.turn(r[0] - g[0])
                e = .5 * e + rng.normal(0, 4)
                p.append((la, lo, base + e))
                c = np.radians(base + e)
                la, lo = la + 90 * np.cos(c) / 111.2, lo + 90 * np.sin(c) / (111.2 * np.cos(np.radians(la)))
            out = np.array(p)
            p = []
            for t in range(24):
                d = _km(la, lo, *home)
                if d < 110:
                    break
                c = np.radians(cc.bearing(la, lo, *home) + rng.normal(0, deg) + np.degrees(rng.normal(0, km) / d))
                p.append((la, lo, 0.))
                la, lo = la + 90 * np.cos(c) / 111.2, lo + 90 * np.sin(c) / (111.2 * np.cos(np.radians(la)))
            back = np.array(p)
            first = out[:, :2] if first is None else first
            for hw, q, s in ((False, out, h0), (True, back, h0 + 24 * len(out))):
                T.append(pd.DataFrame(dict(group_id=str(a), uid=u, trip="PM", year=2010 + trip, h=s + 24. * np.arange(len(q)), lat=q[:, 0], lon=q[:, 1],
                                           homeward=hw, home_km=_km(q[:, 0], q[:, 1], *home), home_lat=home[0], home_lon=home[1])))
    T = pd.concat(T, ignore_index=True)
    D = T.copy()
    n = T.groupby("uid")[["lat", "lon"]].shift(-1)
    D["course"], D["leg"] = cc.bearing(D["lat"], D["lon"], n["lat"], n["lon"]), pd.factorize(D["uid"] + D["homeward"].astype(str))[0]
    D["home_dir"] = cc.bearing(D["lat"], D["lon"], home[0], home[1])
    D[D["course"].notna()].to_parquet(tmp_path / "days.parquet")
    T.to_parquet(tmp_path / "daily_tracks.parquet")
    return dict(out_dir=str(tmp_path), min_home_km=300, n_bootstrap=200, seed=0,
                aim=dict(window_h=24, min_home_km=100, max_error_deg=60, rings_km=[100, 300, 1000, 3000], later_days=[3]),
                route=dict(ahead_km=200, gap_days=0, max_off_km=1000, other_years=4, n_other=30))


def test_aim_and_route(tmp_path):
    cfg = _files(tmp_path, np.random.default_rng(1))
    t = pd.DataFrame(cc.aim(cfg)).set_index("quantity")["estimate"]
    assert 4 < t["angle error that does not depend on distance"] < 8 and 28 < t["distance error of the map"] < 52
    r = pd.DataFrame(cc.route(cfg))
    o = r[(r["test"] == "route") & (r["travel"] == "outbound")].iloc[0]
    assert .4 < o["estimate"] < .8 and o["p_chance"] < .1 and o["chance_mean"] < o["low"]


def test_swapped_keeps_lengths():
    rng = np.random.default_rng(2)
    a = _legs(rng, 20)
    assert np.isfinite(cc.swapped(a, rng)).all() and draws(5, {}).shape == (1000, 5)


def test_other_years_do_not_hide_a_correction():
    """The usual currents return every year; the actual year must still count, and a year that adds nothing must not."""
    rng = np.random.default_rng(3)
    n, m = 200, 25
    leg = np.repeat(np.arange(n), m)
    usual, own = np.repeat(rng.normal(0, 12, n), m), np.repeat(rng.normal(0, 12, n), m)
    D = np.tile(np.linspace(3000, 800, m), n)
    push = usual + own
    h = -np.degrees(np.arctan(cc.past(push, leg) / D))
    other = -np.degrees(np.arctan(cc.past(usual, leg) / D))
    W = cc.draws(n, dict(n_bootstrap=200, seed=0))
    d = dict(h=h, push=push, D=D, leg=leg, animal=leg, other=other)
    assert cc.push_fit({**d, "y": h + rng.normal(0, 8, n * m)}, W)[1][1] > 0
    assert cc.push_fit({**d, "y": other + rng.normal(0, 8, n * m)}, W)[1][1] <= 0
