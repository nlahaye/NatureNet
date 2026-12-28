import numpy as np
import pandas as pd

from naturenet.models.ssf import social_features as sf


def _table():
    t = pd.date_range("2020-07-01", periods=120 * 6, freq="4h")
    tr = pd.concat([pd.DataFrame(dict(uid=u, timestamp=t, latitude=48.4 + a + np.arange(len(t)) * 1e-5, longitude=-120.0)) for u, a in (("A", 0), ("B", .01))])
    n = 200
    g = tr[tr.uid == "A"].iloc[300:300 + n]
    rows = [pd.DataFrame(dict(stratum_id=np.arange(n), uid="A", time_start=g.timestamp, time=g.timestamp + pd.Timedelta(hours=4), lat_start=g.latitude,
                              lon_start=g.longitude, latitude=g.latitude + d, longitude=g.longitude)) for d in (0, .01)]
    return pd.concat(rows).sort_values("stratum_id", kind="stable").reset_index(drop=True), tr


def test_partner_is_where_it_was_at_the_start_and_placebo_is_not():
    tab, tr = _table()
    out = sf.add_partner(tab.copy(), tr, [["A", "B"]])
    d = np.exp(out["partner_log"]) - 0.1
    assert d[1::2].max() < 0.05 and np.allclose(d[::2], .01 * sf.KM_PER_DEG, atol=.05)
    assert out["partner_near"][1::2].eq(1).all() and out["block"].nunique() >= 5
    late = tr.copy()                                      # moving the partner after the step start must change nothing
    cut = tab["time_start"].max()
    late.loc[(late.uid == "B") & (late.timestamp > cut), "latitude"] += 1
    again = sf.add_partner(tab.copy(), late, [["A", "B"]])
    assert np.allclose(out["partner_log"], again["partner_log"])
    assert np.abs(out["placebo1_log"] - out["partner_log"]).max() > 1e-4


def test_home_uses_only_the_past():
    tab, tr = _table()
    a = sf.add_home(tab.copy(), tr)["home_log"]
    late = tr.copy()
    late.loc[late.timestamp > tab.time_start.min() - pd.Timedelta(days=6), "latitude"] += 1
    b = sf.add_home(tab.copy(), late)["home_log"]
    assert a.notna().all() and np.isclose(a.iloc[0], b.iloc[0]) and not np.isclose(a.iloc[-1], b.iloc[-1])


def test_moon():
    full, new = sf.moon([48.], [-120.], ["2019-01-21 05:16"]), sf.moon([48.], [-120.], ["2019-07-02 19:16"])
    assert full[0][0] > .99 and new[0][0] < .01 and full[1][0] > 0
