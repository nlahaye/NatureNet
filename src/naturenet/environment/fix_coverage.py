"""
Share of animal fixes whose scene pixel can get a SIT-FUSE state, per month and channel, read from the environment
scenes. Run it after ``terrestrial_env assemble`` and before training: SIT-FUSE drops a pixel when any channel is
missing anywhere in its (2 * pad + 1)^2 window.

    python -m naturenet.environment.fix_coverage -y config/environment/canada_env.yaml --pad 1 \\
        --tracks wolves=<movement.csv> caribou=<movement.csv>

Writes <out_dir>/<tag>_fix_coverage.csv (track, month, n_fixes, n_all, state_possible, all_channels, one column per channel
that is ever missing). Each fix uses its nearest scene, as env_data_format does; fixes further than --max-days from any
scene are left out of n_fixes and the shares but counted in n_all, and years that mostly lack scenes are listed in a
warning. Months below --min-share are listed in a warning; the exit code stays 0.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml


def window_valid(ok, pad):
    """Cells whose whole (2 * pad + 1)^2 window is valid (the outer ``pad`` cells never are)."""
    if pad == 0:
        return ok
    s = 2 * pad + 1
    c = np.zeros((ok.shape[0] + 1, ok.shape[1] + 1), np.int64)
    c[1:, 1:] = np.cumsum(np.cumsum(ok, 0, dtype=np.int64), 1)
    out = np.zeros_like(ok)
    out[pad:-pad, pad:-pad] = (c[s:, s:] - c[:-s, s:] - c[s:, :-s] + c[:-s, :-s]) == s * s
    return out


def fix_coverage(env_dir, tag, tracks, pad=1, max_days=8):
    import zarr
    with open(os.path.join(env_dir, f"{tag}_env_meta.json")) as f:
        meta = json.load(f)
    g, chans, fill = meta["grid"], meta["channels"], meta.get("fill_value")
    ny, nx = g["shape"]
    idx = pd.read_csv(os.path.join(env_dir, f"{tag}_scene_index.csv"), parse_dates=["date"])
    idx = idx[idx["complete"].astype(bool)].sort_values("date").reset_index(drop=True)
    if idx.empty:
        raise ValueError(f"no complete scene in {env_dir}")
    parts, n_all = [], []
    for name, path in tracks.items():
        if not os.path.exists(path):
            print(f"WARNING: {name}: {path} not found; skipped")
            continue
        d = pd.read_csv(path, usecols=["timestamp", "latitude", "longitude"])
        day = pd.to_datetime(d["timestamp"], utc=True, format="ISO8601").dt.tz_localize(None).dt.normalize()
        uniq, inv = np.unique(day.values, return_inverse=True)
        gap = np.abs(uniq[:, None].astype("datetime64[D]") - idx["date"].values[None].astype("datetime64[D]"))
        k, days = gap.argmin(1)[inv], gap.min(1).astype(int)[inv]
        p = pd.DataFrame(dict(track=name, month=day.dt.month.values, k=k,
                              r=np.floor((g["lat_bounds"][1] - d["latitude"]) / g["res_deg"]).astype(int).values,
                              c=np.floor((d["longitude"] - g["lon_bounds"][0]) / g["res_deg"]).astype(int).values))
        use = (days <= max_days) & p["r"].between(0, ny - 1).values & p["c"].between(0, nx - 1).values
        n_all.append(p.groupby(["track", "month"]).size())
        lost = pd.Series(~use).groupby(day.dt.year.values).agg(["mean", "size"])
        if (lost["mean"] > 0.5).any():
            print(f"WARNING: {name}: most fixes have no usable scene in "
                  + ", ".join(f"{y} ({v:.0%} of {int(n)})" for y, v, n in lost[lost["mean"] > 0.5].itertuples()))
        print(f"{name}: {use.sum()} of {len(p)} fixes are inside the box and within {max_days} d of a scene")
        parts.append(p[use])
    if not parts:
        return pd.DataFrame()
    fx = pd.concat(parts, ignore_index=True)
    vals = np.zeros((len(fx), len(chans) + 2), bool)
    for k, rows in fx.groupby("k").groups.items():
        a = np.asarray(zarr.open_array(idx["path"].iat[k], mode="r")[...])
        ok = np.isfinite(a) & (a != fill)
        r, c = fx.loc[rows, "r"].values, fx.loc[rows, "c"].values
        every = ok.all(0)
        vals[rows, 0], vals[rows, 1] = window_valid(every, pad)[r, c], every[r, c]
        vals[rows, 2:] = ok[:, r, c].T
    v = pd.DataFrame(vals, columns=["state_possible", "all_channels", *chans])
    v = v[[c for c in v if c in ("state_possible", "all_channels") or not v[c].all()]]
    t = pd.concat([fx[["track", "month"]], v], axis=1).groupby(["track", "month"])
    # n_all also counts fixes outside the box or without a scene in time: the shares above are of n_fixes only
    return pd.concat([t.size().rename("n_fixes"), pd.concat(n_all).rename("n_all"), t.mean()], axis=1).fillna(
        {"n_fixes": 0}).rename_axis(["track", "month"]).reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("-y", "--config", required=True, help="terrestrial_env YAML (tag, out_dir)")
    ap.add_argument("--tracks", nargs="+", required=True, metavar="NAME=CSV")
    ap.add_argument("--pad", type=int, default=1, help="SIT-FUSE data.pixel_padding")
    ap.add_argument("--max-days", type=int, default=8)
    ap.add_argument("--min-share", type=float, default=0.9)
    a = ap.parse_args(argv)
    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    t = fix_coverage(cfg["out_dir"], cfg["tag"], dict(x.split("=", 1) for x in a.tracks), a.pad, a.max_days)
    if t.empty:
        print("WARNING: no tracks to check")
        return
    out = os.path.join(cfg["out_dir"], f"{cfg['tag']}_fix_coverage.csv")
    t.to_csv(out, index=False, float_format="%.4f")
    print(t.round(2).to_string(index=False))
    low = t[t["state_possible"] < a.min_share]
    if len(low):
        print(f"WARNING: fewer than {a.min_share:.0%} of fixes can get a state in: "
              + ", ".join(f"{r.track} month {r.month} ({r.state_possible:.0%})" for r in low.itertuples())
              + ". The channel columns show which input is missing; fix it before training SIT-FUSE.")
    else:
        print(f"OK: at least {a.min_share:.0%} of fixes can get a state in every month")
    print("wrote", out)


if __name__ == "__main__":
    main()
