"""
Point / patch feature provider over NatureNet environment scenes (cmems_env or terrestrial_env output).

    stack = SceneStack(scene_index_csv, env_meta_json, mode="past_only")
    vals = stack.sample(lat, lon, times, channels=["ndvi", "slope"])        # dict channel -> (n,) float32
    vals["_scene_lag_days"], vals["_future_info"]                          # provenance per point

Information modes decide which scene a fix at time t may see:

* ``historical_replay``  nearest scene in time (either side). Fine for describing past behaviour, but it can use
                         observations after t, so it is flagged ``future_info`` and must not be used for forecasts.
* ``past_only``          latest scene with date <= t (and, for composites, date + window_days <= t when
                         ``strict_composites``). No future information.
* ``issuance``           latest scene with date <= t - issuance_lag_days (a product available at decision time).

``max_age_days`` bounds the lag; fixes without a usable scene get NaN (and a warning count). Static channels
(env_meta ``static_channels``) are always taken from the nearest scene since they do not change.
Scenes are (C, H, W) zarr arrays on the env_meta grid (north-up, pixel-centre); reads are cached per scene.
"""
from __future__ import annotations

import functools
import json

import numpy as np
import pandas as pd

MODES = ("historical_replay", "past_only", "issuance")


class SceneStack:
    def __init__(self, scene_index_csv, env_meta_json, mode="past_only", max_age_days=None, issuance_lag_days=0,
                 composite_window_days=None, strict_composites=False, cache_size=32, complete_only=True):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        with open(env_meta_json) as f:
            self.meta = json.load(f)
        idx = pd.read_csv(scene_index_csv)
        n_all = len(idx)
        if complete_only and "complete" in idx:
            idx = idx[idx["complete"].astype(bool)]
        if n_all and not len(idx):
            raise ValueError(f"none of the {n_all} scenes in {scene_index_csv} is complete: a dynamic channel is empty in "
                             "every scene. See <tag>_channel_coverage.csv next to it, and rebuild the scenes first")
        idx["date"] = pd.to_datetime(idx["date"])
        self.index = idx.sort_values("date").reset_index(drop=True)
        self.dates = self.index["date"].to_numpy("datetime64[ns]")
        self.channels = list(self.meta["channels"])
        self.static = set(self.meta.get("static_channels", []))
        g = self.meta["grid"]
        (self.lon_min, self.lon_max), (self.lat_min, self.lat_max) = g["lon_bounds"], g["lat_bounds"]
        self.res = float(g["res_deg"])
        self.ny, self.nx = g["shape"]
        self.mode = mode
        self.max_age = None if max_age_days is None else np.timedelta64(int(max_age_days * 86400), "s")
        self.lag = np.timedelta64(int(issuance_lag_days * 86400), "s")
        if composite_window_days is None:      # terrestrial_env records composite windows per channel
            composite_window_days = {c: i["window_days"] for c, i in self.meta.get("channel_info", {}).items()
                                     if int(i.get("window_days", 0) or 0) > 1}
        self.window = composite_window_days
        self.strict_composites = strict_composites
        self._read = functools.lru_cache(maxsize=cache_size)(self._read_uncached)

    # --- geometry ---------------------------------------------------------------------------------------------
    def rowcol(self, lat, lon):
        r = np.floor((self.lat_max - np.asarray(lat, float)) / self.res).astype(np.int64)
        c = np.floor((np.asarray(lon, float) - self.lon_min) / self.res).astype(np.int64)
        inside = (r >= 0) & (r < self.ny) & (c >= 0) & (c < self.nx)
        return r, c, inside

    # --- time ---------------------------------------------------------------------------------------------------
    def scene_for(self, times):
        """Scene row index per time (-1 = none) and whether that scene may contain information after t."""
        t = np.asarray(pd.to_datetime(times), dtype="datetime64[ns]")
        n = len(self.dates)
        if n == 0:
            return np.full(len(t), -1), np.zeros(len(t), bool)
        if self.mode == "historical_replay":
            j = np.clip(np.searchsorted(self.dates, t), 0, n - 1)
            jm = np.clip(j - 1, 0, n - 1)
            pick = np.where(np.abs(self.dates[jm] - t) <= np.abs(self.dates[j] - t), jm, j)
            future = self.dates[pick] > t
        else:
            tq = t - self.lag if self.mode == "issuance" else t
            pick = np.searchsorted(self.dates, tq, side="right") - 1
            future = np.zeros(len(t), bool)
        ok = pick >= 0
        if self.max_age is not None:
            ok &= np.abs(t - self.dates[np.clip(pick, 0, None)]) <= self.max_age
        return np.where(ok, pick, -1), future

    def _composite_future(self, pick, t, ch):
        w = self.window.get(ch)
        if not w:
            return np.zeros(len(t), bool)
        end = self.dates[np.clip(pick, 0, None)] + np.timedelta64(int(w * 86400), "s")
        return (pick >= 0) & (end > t)

    # --- io -------------------------------------------------------------------------------------------------------
    def _read_uncached(self, j):
        import zarr
        return np.asarray(zarr.open_array(self.index["path"].iat[j], mode="r")[...], dtype=np.float32)

    def scene(self, j):
        return self._read(int(j))

    # --- sampling -----------------------------------------------------------------------------------------------
    def sample(self, lat, lon, times, channels=None, fill_value=None):
        channels = list(channels or self.channels)
        miss = [c for c in channels if c not in self.channels]
        if miss:
            raise KeyError(f"channels {miss} not in env_meta (have {self.channels})")
        ci = [self.channels.index(c) for c in channels]
        fillv = self.meta.get("fill_value") if fill_value is None else fill_value
        t = np.asarray(pd.to_datetime(times), dtype="datetime64[ns]")
        r, c, inside = self.rowcol(lat, lon)
        pick, future = self.scene_for(t)
        out = {ch: np.full(len(t), np.nan, np.float32) for ch in channels}
        for j in np.unique(pick[(pick >= 0) & inside]):
            m = (pick == j) & inside
            sc = self.scene(j)
            for ch, k in zip(channels, ci):
                v = sc[k, r[m], c[m]]
                if fillv is not None:
                    v = np.where(v == fillv, np.nan, v)
                out[ch][m] = v
        if self.static:
            # static layers: any scene will do; use the first scene so fixes before the first date still get terrain
            sc0 = self.scene(0) if len(self.dates) else None
            for ch, k in zip(channels, ci):
                if ch in self.static and sc0 is not None:
                    v = np.full(len(t), np.nan, np.float32)
                    v[inside] = sc0[k, r[inside], c[inside]]
                    if fillv is not None:
                        v = np.where(v == fillv, np.nan, v)
                    out[ch] = v
        comp_future = np.zeros(len(t), bool)
        for ch in channels:
            if ch not in self.static:
                comp_future |= self._composite_future(pick, t, ch)
        if self.strict_composites and self.mode != "historical_replay":
            for ch in channels:
                if ch not in self.static and self.window.get(ch):
                    out[ch][self._composite_future(pick, t, ch)] = np.nan
            comp_future[:] = False
        lag = np.where(pick >= 0, (t - self.dates[np.clip(pick, 0, None)]).astype("timedelta64[s]").astype(float)
                       / 86400, np.nan)
        out["_scene_lag_days"] = lag.astype(np.float32)
        out["_future_info"] = future | comp_future
        n_bad = int(((pick < 0) | ~inside).sum())
        if n_bad:
            print(f"WARNING: {n_bad}/{len(t)} points have no usable scene (outside grid, before first scene or "
                  f"older than max_age_days)")
        return out

    def patch(self, lat, lon, time, size, channels=None):
        """(C, size, size) window centred on the point (NaN beyond the grid), for representation exports."""
        channels = list(channels or self.channels)
        ci = [self.channels.index(c) for c in channels]
        r, c, inside = self.rowcol([lat], [lon])
        pick, _ = self.scene_for([time])
        out = np.full((len(ci), size, size), np.nan, np.float32)
        if pick[0] < 0 or not inside[0]:
            return out
        sc = self.scene(pick[0])
        h = size // 2
        r0, c0 = int(r[0]) - h, int(c[0]) - h
        rs, cs = max(r0, 0), max(c0, 0)
        re, ce = min(r0 + size, self.ny), min(c0 + size, self.nx)
        out[:, rs - r0:re - r0, cs - c0:ce - c0] = sc[ci][:, rs:re, cs:ce]
        fillv = self.meta.get("fill_value")
        if fillv is not None:
            out[out == fillv] = np.nan
        return out
