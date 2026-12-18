"""
Generic fix / step filter for sensitivity analyses (any NatureNet / SIT-FUSE use case).

A filter is a small YAML block. A fix is dropped when ANY rule in drop_if_any matches, or kept only when ANY rule in
keep_if_any matches (both may be given; drop wins). Every condition inside one rule must hold for the rule to match.

    step_filter:
      name: union                  # label used in reports and output names
      drop_if_any:
        - {months: [11, 12]}       # calendar month of the fix (1-12)
        - {lat_max: 32.0}          # latitude < 32 (lat_min: latitude >= value; both = a band)
      # other rule keys: lon_min, lon_max (lon_min <= lon < lon_max), years: [...],
      #   date_ranges: [[2015-11-01, 2015-12-31], ...] (inclusive days), uids: [...] (animal ids),
      #   fix_table: {csv: <flags>.csv, flag_col: drop, keys: [uid, timestamp]}  (fixes listed in a per-fix flag table,
      #   e.g. naturenet.telemetry.argos_filter <id>_fix_flags.csv: rows with flag_col == 1 match; timestamps are
      #   compared in UTC to the second; keys [timestamp] alone matches any uid)
      # keep_if_any: [...]         # same rule syntax

Columns used (any missing column makes the rules that need it fail loudly): month or timestamp, latitude, longitude,
timestamp (years / date_ranges / fix_table), uid (uids / fix_table).

Steps: a step is the move from fix p to fix p + 1 of one segment. keep_steps keeps a row (decision fix p) only when
fix p is kept and fix p + 1 is kept (or absent from the table, e.g. the last decoded fix), so a step never starts or
ends in a dropped fix. reward_env_projection gets the same behaviour implicitly: its transitions need consecutive
seg_pos rows, so removing a fix removes the steps into and out of it.

    from naturenet.drivers.step_filter import fix_mask, keep_steps, filter_report
"""
import numpy as np
import pandas as pd

RULE_KEYS = {"months", "years", "lat_min", "lat_max", "lon_min", "lon_max", "date_ranges", "uids", "fix_table"}
_FIX_TABLES = {}


def _utc_seconds(ts):
    t = pd.to_datetime(pd.Series(ts), utc=True, errors="coerce")
    return (t.dt.tz_localize(None).astype("int64") // 10**9).to_numpy()


def _fix_table_keys(spec):
    """Set of keys of the flagged fixes in a per-fix table (cached per (csv, flag_col, keys))."""
    csv, col = spec["csv"], spec.get("flag_col", "drop")
    keys = tuple(spec.get("keys", ("uid", "timestamp")))
    ck = (csv, col, keys)
    if ck not in _FIX_TABLES:
        import os
        if not os.path.exists(csv):
            raise FileNotFoundError(f"step_filter fix_table: {csv} not found")
        t = pd.read_csv(csv, dtype={"uid": str})
        if col not in t:
            raise KeyError(f"step_filter fix_table: column {col!r} not in {csv}")
        t = t[pd.to_numeric(t[col], errors="coerce").fillna(0).astype(int) == 1]
        parts = [t[k].astype(str).to_numpy() if k != "timestamp" else _utc_seconds(t[k]) for k in keys]
        _FIX_TABLES[ck] = set(zip(*parts)) if parts else set()
    return keys, _FIX_TABLES[ck]


def _norm(spec):
    if spec is None:
        return None
    spec = dict(spec)
    for k in ("drop_if_any", "keep_if_any"):
        rules = spec.get(k) or []
        if isinstance(rules, dict):
            rules = [rules]
        for r in rules:
            bad = set(r) - RULE_KEYS
            if bad:
                raise ValueError(f"step_filter: unknown rule keys {sorted(bad)} (allowed: {sorted(RULE_KEYS)})")
            if not r:
                raise ValueError("step_filter: empty rule")
        spec[k] = rules
    if not spec["drop_if_any"] and not spec["keep_if_any"]:
        raise ValueError("step_filter needs drop_if_any and / or keep_if_any")
    spec.setdefault("name", "filter")
    return spec


def _col(df, name):
    if name not in df:
        raise KeyError(f"step_filter: column '{name}' needed by a rule is missing (have {list(df.columns)[:12]} ...)")
    return df[name]


def _months(df):
    if "month" in df:
        return df["month"].to_numpy()
    return pd.to_datetime(_col(df, "timestamp")).dt.month.to_numpy()


def rule_match(df, rule):
    """Boolean array: rows where every condition of the rule holds."""
    m = np.ones(len(df), bool)
    if "months" in rule:
        m &= np.isin(_months(df), [int(x) for x in rule["months"]])
    if "years" in rule:
        m &= np.isin(pd.to_datetime(_col(df, "timestamp")).dt.year.to_numpy(), [int(x) for x in rule["years"]])
    if "lat_min" in rule:
        m &= _col(df, "latitude").to_numpy(float) >= float(rule["lat_min"])
    if "lat_max" in rule:
        m &= _col(df, "latitude").to_numpy(float) < float(rule["lat_max"])
    if "lon_min" in rule:
        m &= _col(df, "longitude").to_numpy(float) >= float(rule["lon_min"])
    if "lon_max" in rule:
        m &= _col(df, "longitude").to_numpy(float) < float(rule["lon_max"])
    if "date_ranges" in rule:
        d = pd.to_datetime(_col(df, "timestamp")).dt.normalize()
        dm = np.zeros(len(df), bool)
        for a, b in rule["date_ranges"]:
            dm |= ((d >= pd.Timestamp(a)) & (d <= pd.Timestamp(b))).to_numpy()
        m &= dm
    if "uids" in rule:
        m &= _col(df, "uid").astype(str).isin([str(u) for u in rule["uids"]]).to_numpy()
    if "fix_table" in rule:
        keys, flagged = _fix_table_keys(rule["fix_table"])
        parts = [_col(df, k).astype(str).to_numpy() if k != "timestamp" else _utc_seconds(_col(df, k)) for k in keys]
        m &= np.fromiter((x in flagged for x in zip(*parts)), bool, count=len(df))
    return m


def fix_mask(df, spec):
    """True = keep the fix. spec None keeps everything."""
    spec = _norm(spec)
    if spec is None or len(df) == 0:
        return np.ones(len(df), bool)
    keep = np.ones(len(df), bool)
    if spec["keep_if_any"]:
        keep = np.zeros(len(df), bool)
        for r in spec["keep_if_any"]:
            keep |= rule_match(df, r)
    for r in spec["drop_if_any"]:
        keep &= ~rule_match(df, r)
    return keep


def keep_steps(df, spec, key_cols=("uid", "segment"), pos_col="seg_pos"):
    """True = keep the step starting at this row: fix p kept and fix p + 1 kept (or not in the table)."""
    keep_fix = fix_mask(df, spec)
    if spec is None or len(df) == 0:
        return keep_fix
    k = pd.DataFrame({f"k{n}": df[c].astype(str).to_numpy() for n, c in enumerate(key_cols)})
    k["pos"] = df[pos_col].to_numpy(int)
    nxt = k.copy()
    nxt["pos"] -= 1                      # row j at pos p+1 answers for the row at pos p
    nxt["nxt_keep"] = keep_fix
    nxt = nxt.drop_duplicates(subset=list(k.columns))
    m = k.merge(nxt, on=list(k.columns), how="left")
    nxt_ok = m["nxt_keep"].fillna(True).to_numpy(bool)
    return keep_fix & nxt_ok


def filter_report(before, after, name, uid_col="uid", extra=None):
    """One-row DataFrame: rows / animals before and after, share removed."""
    nb, na = len(before), len(after)
    ub = before[uid_col].nunique() if uid_col in before else np.nan
    ua = after[uid_col].nunique() if uid_col in after else np.nan
    row = dict(filter=name, rows_before=nb, rows_after=na, share_removed=1 - na / nb if nb else np.nan,
               animals_before=ub, animals_after=ua)
    if uid_col in before:
        lost = sorted(set(before[uid_col].astype(str)) - set(after[uid_col].astype(str)))
        row["animals_removed"] = ";".join(lost)
    row.update(extra or {})
    return pd.DataFrame([row])
