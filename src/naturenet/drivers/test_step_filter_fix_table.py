import pandas as pd

from naturenet.drivers.step_filter import fix_mask


def test_fix_table_rule(tmp_path):
    flags = pd.DataFrame(dict(uid=["a", "a", "b"], timestamp=["2015-07-01 00:00:00", "2015-07-01 03:00:00",
                                                                "2015-07-01 00:00:00"], drop=[1, 0, 1]))
    p = tmp_path / "f.csv"
    flags.to_csv(p, index=False)
    df = pd.DataFrame(dict(uid=["a", "a", "b", "c"], latitude=0.0, longitude=0.0,
                           timestamp=pd.to_datetime(["2015-07-01 00:00", "2015-07-01 03:00",
                                                     "2015-07-01 00:00", "2015-07-01 00:00"])))
    keep = fix_mask(df, dict(drop_if_any=[dict(fix_table=dict(csv=str(p)))]))
    assert keep.tolist() == [False, True, False, True]
    df["timestamp"] = df["timestamp"].dt.tz_localize("UTC")
    keep = fix_mask(df, dict(drop_if_any=[dict(fix_table=dict(csv=str(p), keys=["timestamp"]))]))
    assert keep.tolist() == [False, True, False, False]
