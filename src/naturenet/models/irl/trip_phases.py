"""
Do the hidden modes of the models on map cells (destination_reward) stand for phases of a trip, and for feeding?

    python -m naturenet.models.irl.trip_phases read    -y destination.yaml --states 3 --split animal --fold 0     # after fit
    python -m naturenet.models.irl.trip_phases summary -y destination.yaml

Nothing is fitted to the phases or to body condition. Modes are numbered from the slowest to the fastest in every fold (mean step length
weighted by the mode), and are read from the whole trip (forward-backward), for animals the model has not seen.

Phases come from the track alone, for trips that return (trip_goals.timing):
  leave   first ``leave_days`` days             out    from then until half the farthest distance from home is reached
  far     until that distance is last held      home   the rest
Two questions per model, each on animals left out of the tables:
  phase   does the mode tell the phase beyond what trip type and day of the trip tell already? (log score per step)
  fat     does it tell the change in drift rate, a measure of fat gain that no model has seen? (share of the squared error removed)
Each is set against the same modes shifted in time within the trip (``shifted``), and against the movement states alone (``hmm``).
A model whose reward knows distance from home can find the phase through that distance, so a gain over ``hmm`` in ``phase`` is the
weaker evidence; ``fat`` is measured independently of the track. Drift rate follows feeding with a delay and is missing for many tags.

Third question, the one of plan 05 asked of these models:
  reward  do animals fatten where the places reached were worth more (destination and sea floor) than the others in reach? Within trips,
          day of the trip and the homing part taken out, against the same values shifted in time; also some steps later (``lags``), and
          for models with one reward. Plan 05 found a slightly negative relation for its rewards.

Free action values (models with ``actions``) are summed up as the direction they add in every place: strength 0 = none, 1 = always that
direction; same_way = agreement of the folds (1 = all alike). Only places with at least ``min_animals`` training animals.

Config (destination yaml)::

    trip_phases:
      models: [hmm, swirl_coast_date, hiql_coast_date]   # hmm = the movement states without a reward
      leave_days: 12
      day_bin: 12                # days of the trip that share a table
      drift: .../drift_nes_daily.parquet      # uid, date, dr_5d (telemetry.drift); without the file ``fat`` is left out
      drift_column: dr_5d
      drift_min_depth_m: 1500    # shallower steps are left out
      n_shifts: 20               # at least 200 for the reward question
      lags: [0, 1, 2]            # steps; 0 decides
      min_animals: 5
      min_gain: {phase: 0.01, fat: 0.01}

Writes phase_knows.csv, phase_modes.csv, phase_reward_fat.csv, phase_actions.csv and phase_summary.json.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from . import destination_reward as dr
from . import trip_goals as tg

PHASES = ["leave", "out", "far", "home"]


def settings(c):
    return c.get("trip_phases") or {}


def phases(s, step, near_km=300.0, leave=12.0):
    """Series by stratum (ctx): phase number of every step of the trips that return."""
    t = tg.timing(s, step, near_km)
    q = s[(s["rep"] == 0) & s["uid"].isin(t.index[t["returned"]])].sort_values(["uid", "time_start"])
    h = tg.km(q["lat2"], q["lon2"], q["home_lat"], q["home_lon"])
    q = q[["ctx", "uid", "trip_day"]].assign(past=h >= 0.5 * q["uid"].map(t["far_km"]).to_numpy())
    g = q.groupby("uid")["past"]
    begun = g.cummax().to_numpy(bool)
    later = q.iloc[::-1].groupby("uid")["past"].cummax().reindex(q.index).to_numpy(bool)       # this distance is still held, or comes again
    p = np.where(~begun, 1, np.where(later, 2, 3))
    return pd.Series(np.where(q["trip_day"] + step / 2 < leave, 0, p), index=q["ctx"].to_numpy())


@torch.no_grad()
def smoothed(m, z, idx):
    """(n, K) probability of every mode given the whole trip, for the steps in the order of the returned idx."""
    d = m.prepare(idx)
    p, n = m.unpack(torch.as_tensor(z, dtype=torch.float32, device=m.P.dev)), len(d["obs"])
    U = m.value_maps(p["th"]) if m.nf else None
    le = torch.cat([m.logits(p, d, U, a, min(a + 8192, n)).gather(1, d["obs"][a:a + 8192, None, None].expand(-1, 1, m.K))[:, 0]
                    for a in range(0, n, 8192)]) + d["mass"]
    lT = torch.log_softmax(m.lG[None] + p["A"][None] + (d["x"] @ p["S"].T)[:, None], 2)
    le, lT, lp, pad = (v.double().cpu().numpy() if v.is_floating_point() else v.cpu().numpy() for v in (le, lT, d["lp"], d["pad"]))
    out = np.zeros((n, m.K))
    for row in pad:
        i = row[row >= 0]
        f, b = np.zeros((len(i), m.K)), np.zeros((len(i), m.K))
        f[0] = lp[i[0]] + le[i[0]]
        for t in range(1, len(i)):
            f[t] = np.logaddexp.reduce(f[t - 1][:, None] + lT[i[t]], axis=0) + le[i[t]]
        for t in range(len(i) - 2, -1, -1):
            b[t] = np.logaddexp.reduce(lT[i[t + 1]] + le[i[t + 1]] + b[t + 1], axis=1)
        u = f + b
        out[i] = np.exp(u - np.logaddexp.reduce(u, axis=1, keepdims=True))
    return out, d["idx"]


@torch.no_grad()
def rewards(m, z, g, idx):
    """What the cell reached was worth in every part of the reward, over the mean of the cells in reach: {part: (n,)}. Steps in the order
    of idx; rewards of the modes are weighted by their probabilities g (None: one reward)."""
    if not m.nf:
        return {}
    d = m.prepare(idx)
    th = m.unpack(torch.as_tensor(z, dtype=torch.float32, device=m.P.dev))["th"][:, m.nm:m.nm + m.nf]
    part = np.array(["homing" if x.startswith("home") else "seafloor" if x.startswith("floor:") else x if x == "destination" else "other" for x in m.names])
    w = torch.ones(len(d["obs"]), 1, device=m.P.dev) if g is None else torch.as_tensor(g, dtype=torch.float32, device=m.P.dev)
    out = {k: [] for k in dict.fromkeys(part)}
    for a in range(0, len(w), 4096):
        b = a + 4096
        F = m.X[d["g"][a:b, None], d["b"][a:b, None], d["cand"][a:b]]
        base = d["base"][a:b] if g is None else torch.logsumexp(d["base"][a:b] + d["lp"][a:b, None], 2)[..., None]
        q = base[..., 0].masked_fill(d["bad"][a:b], dr.NEG).softmax(1)
        F = F[torch.arange(len(F), device=F.device), d["obs"][a:b]] - (q[..., None] * F).sum(1)
        v = F[:, None] * th[None]                                 # steps, modes, features
        for k in out:
            out[k].append((v[..., torch.as_tensor(part == k, device=v.device)].sum(2) * w[a:b]).sum(1))
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}


def drift_change(o, cfg, s, step):
    """Change in drift rate over every step (m/s per day, up = fatter), as in the plan 05 comparison; NaN without a measurement and over
    shallow water, where rest on the sea floor looks like a drift rate of 0."""
    path = o.get("drift")
    if not path or not os.path.exists(path):
        print(f"WARNING: no drift rates ({path}); fat left out")
        return np.full(len(s), np.nan)
    d = pd.read_parquet(path, columns=["uid", "date", o.get("drift_column", "dr_5d")])
    d.columns = ["uid", "date", "v"]
    d = d.assign(uid=d["uid"].astype(str), date=pd.to_datetime(d["date"]).dt.tz_localize(None).dt.floor("D")).drop_duplicates(["uid", "date"])
    v, u = d.set_index(["uid", "date"])["v"], s["uid"].astype(str).to_numpy()
    at = [v.reindex(pd.MultiIndex.from_arrays([u, pd.to_datetime(s[x]).dt.tz_localize(None).dt.floor("D")])).to_numpy(float) for x in ("time_start", "time")]
    z = np.load(cfg["cells"][cfg.get("ocean_cells", "ocean")])
    r = np.floor((float(z["lat_max"]) - s["lat"].to_numpy()) / float(z["res"])).astype(int)
    c = np.floor((s["lon"].to_numpy() - float(z["lon_min"])) / float(z["res"])).astype(int)
    ny, nx = (int(x) for x in z["shape"])
    ok, depth, names = (r >= 0) & (r < ny) & (c >= 0) & (c < nx), np.full(len(s), np.nan), [str(x) for x in z["static_names"]]
    if "log10_depth" in names:
        depth[ok] = 10.0 ** z["static"][(r * nx + c)[ok], names.index("log10_depth")]
    else:
        print("WARNING: the cells hold no log10_depth; steps over shallow water are kept")
        depth[:] = np.inf
    out = np.where(depth >= float(o.get("drift_min_depth_m", 1500)), (at[1] - at[0]) / step, np.nan)
    print(f"drift rates: {np.isfinite(out).mean():.0%} of the steps, {pd.Series(u[np.isfinite(out)]).nunique()} trips")
    return out


def actions(P, m, z, order):
    """Direction that the free action values add, by mode, trip type, season and place with its training animals."""
    Q = m.unpack(torch.as_tensor(z, dtype=torch.float32, device=P.dev))["Q"].detach().cpu().numpy()[order]
    q = np.exp(Q - Q.max(2, keepdims=True))
    q /= q.sum(2, keepdims=True)
    a = np.arange(8) * np.pi / 4
    s = P.s.iloc[P.tr]
    day = (P.bin[P.tr] + .5) * P.step
    pl, _ = P.place(s["lat"], s["lon"], P.pm[P.tr], day, m.block)
    b = float(P.c.get("block_days", 30))
    f = pd.DataFrame(dict(place=pl, pm=P.pm[P.tr], season=(day / b).astype(int) * b, lat=s["lat"].to_numpy(), lon=s["lon"].to_numpy(),
                          group=s["group_id"].astype(str).to_numpy())).groupby("place").agg(
        pm=("pm", "first"), from_day=("season", "first"), lat=("lat", "mean"), lon=("lon", "mean"), animals=("group", "nunique")).reset_index()
    f = f[f["animals"] >= int(settings(P.c).get("min_animals", 5))]
    return pd.concat([f.assign(mode=i, north=q[i, f["place"], 1:] @ np.cos(a), east=q[i, f["place"], 1:] @ np.sin(a), stay=q[i, f["place"], 0])
                      for i in range(len(q))], ignore_index=True)


def read(cfg, k, split, fold):
    c, od = cfg["destination"], dr.model_dir(cfg, k, split, fold)
    o, sp, out = settings(c), dr.specs(cfg, split, k), os.path.join(od, "phases.parquet")
    have = [m for m in o.get("models", ["hmm"]) if m in sp and os.path.exists(os.path.join(od, m + ".npz"))]
    if len(have) < len(o.get("models", ["hmm"])):
        print(f"WARNING: not fitted yet, left out: {sorted(set(o['models']) - set(have))}")
    if not have:
        raise SystemExit(f"STOP: no fitted model in {od}")
    if os.path.exists(out) and os.path.getmtime(out) > max(os.path.getmtime(os.path.join(od, m + ".npz")) for m in have) \
            and set(have) <= set(pd.read_parquet(out, columns=["model"])["model"]) | {m for m in have if m != "hmm" and sp[m].get("modes") != "own"}:
        print(f"exists: {out}")
        return
    P = dr.Problem(cfg, k, split, fold)
    te = np.sort(P.te[P.s["rep"].to_numpy()[P.te] == 0])
    s = P.s.iloc[te]
    ph = phases(P.s[P.s["uid"].isin(set(s["uid"]))], P.step, float(tg.settings(c).get("near_km", 300)), float(o.get("leave_days", 12)))
    home = [tg.km(s[a], s[b], s["home_lat"], s["home_lon"]) for a, b in (("lat", "lon"), ("lat2", "lon2"))]
    base = pd.DataFrame(dict(stratum_id=s["ctx"].to_numpy(), uid=s["uid"].astype(str).to_numpy(), group=s["group_id"].astype(str).to_numpy(),
                             time_start=s["time_start"].to_numpy(), trip_day=s["trip_day"].to_numpy(float), pm=P.pm[te],
                             km=tg.km(s["lat"], s["lon"], s["lat2"], s["lon2"]), homeward_km=home[0] - home[1],
                             phase=ph.reindex(s["ctx"]).to_numpy(float), fat=drift_change(o, cfg, s, P.step)), index=te)
    rows, acts, worth = [], [], []
    for name in have:
        q = np.load(os.path.join(od, name + ".npz"))
        if sp[name].get("modes") == "own":
            m, z = dr.Model(P, sp[name], float(q["gamma"]), q["scale"]), q["z"]
        elif name == "hmm":                                       # all weights 0: the movement states themselves
            m = dr.Model(P, dict(terms=[], move=False, modes="own"), 0)
            z = np.zeros(m.size)
        else:
            m = dr.Model(P, sp[name], float(q["gamma"]), q["scale"])        # one reward: no modes, only what the places are worth
            v = rewards(m, q["z"], None, te)
            worth.append(base.assign(**{f"r_{a}": b for a, b in v.items()}, model=name, fold=fold))
            continue
        g, idx = smoothed(m, z, te)
        x = base.loc[idx].copy()
        if name != "hmm":
            worth.append(x.assign(**{f"r_{a}": b for a, b in rewards(m, z, g, idx).items()}, model=name, fold=fold))
        order = np.argsort((g * x["km"].to_numpy()[:, None]).sum(0) / np.maximum(g.sum(0), 1e-9))
        for i, j in enumerate(order):
            x[f"p{i}"] = g[:, j]
        rows.append(x.assign(model=name, fold=fold))
        if m.act:
            acts.append(actions(P, m, z, order).assign(model=name, fold=fold))
    if acts:
        pd.concat(acts, ignore_index=True).to_csv(os.path.join(od, "phase_actions.csv"), index=False, float_format="%.4f")
    if worth:
        pd.concat(worth, ignore_index=True).to_parquet(os.path.join(od, "phase_rewards.parquet"), index=False)
    pd.concat(rows, ignore_index=True).to_parquet(out + ".tmp", index=False)
    os.replace(out + ".tmp", out)
    print(f"{k} states, fold {fold}: modes of {[r['model'].iloc[0] for r in rows]} for {len(te)} steps, {int(base['phase'].notna().sum())} with a phase")


# ---------------------------------------------------------------- reading

def tables(y, ctx, fold, G, strength=10.0):
    """Per step and per column of y the mean of y among the steps of the OTHER folds with the same trip type and day, without and
    with the mode. G (n, K) = probabilities of the modes; a mode's table leans on the one without modes (``strength`` steps)."""
    base, full = np.zeros_like(y), np.zeros_like(y)
    nc = ctx.max() + 1
    for f in np.unique(fold):
        a, b = fold != f, fold == f
        m = y[a].mean(0)
        n = np.bincount(ctx[a], minlength=nc)[:, None]
        t = (np.stack([np.bincount(ctx[a], y[a, j], nc) for j in range(y.shape[1])], 1) + strength * m) / (n + strength)
        base[b] = t[ctx[b]]
        for k in range(G.shape[1]):
            w = G[a, k]
            n = np.bincount(ctx[a], w, nc)[:, None]
            u = (np.stack([np.bincount(ctx[a], w * y[a, j], nc) for j in range(y.shape[1])], 1) + strength * t) / (n + strength)
            full[b] += G[b, k][:, None] * u[ctx[b]]
    return base, full


def knows(x, G, what, day_bin):
    """Per step: what the mode adds to trip type and day. phase: log score; fat: squared error removed (in units of its mean)."""
    d = (x["trip_day"] // day_bin).astype(int)
    ctx = pd.factorize(x["pm"].astype(str) + "|" + d.astype(str))[0]
    if what == "phase":
        i = x["phase"].to_numpy(int)
        b, f = tables(np.eye(len(PHASES))[i], ctx, x["fold"].to_numpy(), G)
        r = np.arange(len(i))
        return np.log(np.clip(f[r, i], 1e-9, None)) - np.log(np.clip(b[r, i], 1e-9, None))
    y = x["fat"].to_numpy(float)
    b, f = tables(y[:, None], ctx, x["fold"].to_numpy(), G)
    e = (y - b[:, 0]) ** 2
    return (e - (y - f[:, 0]) ** 2) / e.mean()


def shifted(G, uid, rng):
    out = G.copy()
    for i in pd.Series(np.arange(len(uid))).groupby(uid).groups.values():
        i = np.asarray(i)
        if len(i) > 1:
            out[i] = G[np.roll(i, int(rng.integers(1, len(i))))]
    return out


def interval(v, group, rng, n, w=None):
    """Mean of v (weights w) and its interval over animals."""
    g = pd.factorize(group)
    w = np.ones(len(v)) if w is None else w
    a, b = np.bincount(g[0], w * v), np.bincount(g[0], w)
    W = rng.multinomial(len(a), np.ones(len(a)) / len(a), n)
    return (float(a.sum() / b.sum()), *(float(q) for q in np.quantile((W @ a) / np.maximum(W @ b, 1e-12), [.025, .975])), len(a))


def reward_fat(d, lags, step, n_shifts, n):
    """Do animals fatten where the reward is high? Correlation, within trips, of what the places reached were worth with the change in
    drift rate on that step and some steps later; day of the trip, its square (by trip type) and the homing part are taken out."""
    d, rows = d.sort_values(["uid", "time_start"], ignore_index=True), []
    d["r_place"] = d["r_destination"].fillna(0) + d["r_seafloor"].fillna(0)
    t = pd.to_datetime(d["time_start"])
    for lag in lags:
        y = d.groupby("uid")["fat"].shift(-lag)
        y = y.where((t.groupby(d["uid"]).shift(-lag) - t).dt.total_seconds() == lag * step * 86400)
        q = d[y.notna()].assign(y=y[y.notna()])
        q = q[q.groupby("uid")["y"].transform("size") >= 8].reset_index(drop=True)
        if q["group"].nunique() < 10:
            continue
        u, day = pd.factorize(q["uid"])[0], q["trip_day"].to_numpy() / 100
        cnt = np.bincount(u)

        def dm(v):
            return v - (np.bincount(u, v) / cnt)[u]
        X = np.column_stack([dm(v) for v in (day, day ** 2, day * q["pm"].to_numpy(), day ** 2 * q["pm"].to_numpy(), q["r_homing"].to_numpy(float))])

        def res(v):
            v = dm(v)
            return v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
        b, g = res(q["y"].to_numpy(float)), pd.factorize(q["group"])[0]
        for part in ("place", "destination", "seafloor"):
            v, rng = q[f"r_{part}"].to_numpy(float), np.random.default_rng(0)
            if not np.isfinite(v).all() or v.std() == 0:
                continue
            a = res(v)
            S = np.column_stack([np.bincount(g, x) for x in (a * b, a * a, b * b)])
            B = rng.multinomial(len(S), np.ones(len(S)) / len(S), n) @ S
            nul = []
            for _ in range(n_shifts):
                z = res(shifted(a[:, None], q["uid"].to_numpy(), rng)[:, 0])
                nul.append(z @ b / np.sqrt((z @ z) * (b @ b)))
            rr = a @ b / np.sqrt((a @ a) * (b @ b))
            lo, hi = np.quantile(B[:, 0] / np.sqrt(B[:, 1] * B[:, 2]), [.025, .975])
            rows.append(dict(part=part, lag_steps=lag, r=rr, low=lo, high=hi, p_shifted=(1 + sum(abs(x) >= abs(rr) for x in nul)) / (1 + n_shifts), steps=len(q), animals=len(S),
                             primary=part == "place" and lag == 0))
    return rows


def summary(cfg, suffix=""):
    c, n = cfg["destination"], int((cfg.get("bootstrap") or {}).get("n", 2000))
    o, rows, prof, acts, res, worth = settings(c), [], [], [], {}, []
    least = dict(dict(phase=0.01, fat=0.01), **(o.get("min_gain") or {}))
    for split in c["splits"]:
        for k in c["states"]:
            p = [os.path.join(dr.model_dir(cfg, k, split, f), "phases.parquet") for f in range(int(cfg["splits"][split]["folds"]))]
            if not all(os.path.exists(x) for x in p):
                print(f"WARNING: {k} states, {split}: folds missing; left out")
                continue
            d = pd.concat([pd.read_parquet(x) for x in p], ignore_index=True).sort_values(["model", "uid", "time_start"], ignore_index=True)
            for q in (os.path.join(os.path.dirname(x), "phase_actions.csv") for x in p):
                if os.path.exists(q):
                    acts.append(pd.read_csv(q).assign(states=k, split=split))
            w = [os.path.join(os.path.dirname(x), "phase_rewards.parquet") for x in p]
            if all(os.path.exists(x) for x in w):
                w = pd.concat([pd.read_parquet(x) for x in w], ignore_index=True)
                for name, q in w.groupby("model", sort=False):
                    worth += [dict(states=k, split=split, model=name, **r) for r in
                              reward_fat(q, o.get("lags", [0, 1, 2]), float(cfg.get("step_h", 72)) / 24, max(int(o.get("n_shifts", 20)), 200), n)]
            cols, per = [f"p{i}" for i in range(k)], {}
            names = [m for m in o.get("models", ["hmm"]) if m in set(d["model"])]
            for name in names:
                x = d[d["model"] == name]
                hard = x[cols].to_numpy().argmax(1)
                run = pd.DataFrame(dict(m=hard, r=((hard != np.roll(hard, 1)) | (x["uid"] != x["uid"].shift()).to_numpy()).cumsum())).groupby("r")["m"].agg(["first", "size"])
                y = x[x["phase"].notna()]
                all_ = np.bincount(y["phase"].astype(int), minlength=4) / max(len(y), 1)
                for i in range(k):
                    w, r = x[cols[i]].to_numpy(), dict(states=k, split=split, model=name, mode=i)
                    sh = np.bincount(y["phase"].astype(int), y[cols[i]], 4) / max(y[cols[i]].sum(), 1e-9)
                    z = x["fat"].notna().to_numpy()
                    fat = interval(x["fat"].to_numpy()[z], x["group"][z], np.random.default_rng(0), n, w[z]) if z.sum() > 50 and w[z].sum() > 5 else (np.nan,) * 4
                    prof.append(dict(r, share=w.mean(), km_per_step=(w * x["km"]).sum() / max(w.sum(), 1e-9), homeward_km=(w * x["homeward_km"]).sum() / max(w.sum(), 1e-9),
                                     mean_run_steps=float(run.loc[run["first"] == i, "size"].mean()),
                                     **{f"share_{PHASES[j]}": sh[j] for j in range(4)}, **{f"times_usual_{PHASES[j]}": sh[j] / max(all_[j], 1e-9) for j in range(4)},
                                     fat_change=fat[0], fat_low=fat[1], fat_high=fat[2], fat_animals=fat[3]))
                for what in ("phase", "fat"):
                    y = x[x[what].notna()]
                    if y["group"].nunique() < 10 or y["fold"].nunique() < 2:
                        continue
                    G, bin_ = y[cols].to_numpy(), float(o.get("day_bin", 12))
                    v, rng = knows(y, G, what, bin_), np.random.default_rng(1)
                    nul = np.mean([knows(y, shifted(G, y["uid"].to_numpy(), rng), what, bin_) for _ in range(int(o.get("n_shifts", 20)))], axis=0)
                    per[name, what] = pd.DataFrame(dict(v=v, nul=nul, group=y["group"].to_numpy()), index=y["stratum_id"].to_numpy())
                    for vs, a in (("type and day", v), ("shifted", v - nul)):
                        e = interval(a, y["group"], np.random.default_rng(0), n)
                        rows.append(dict(states=k, split=split, model=name, what=what, over=vs, gain=e[0], low=e[1], high=e[2], animals=e[3], steps=len(y)))
                    if name != "hmm" and ("hmm", what) in per:
                        h = per["hmm", what].loc[y["stratum_id"]]
                        e = interval(v - h["v"].to_numpy(), y["group"], np.random.default_rng(0), n)
                        rows.append(dict(states=k, split=split, model=name, what=what, over="hmm", gain=e[0], low=e[1], high=e[2], animals=e[3], steps=len(y)))
    if not rows:
        raise SystemExit("STOP: nothing to read (stage read first)")
    od, t = c["out_dir"], pd.DataFrame(rows)
    t["holds"] = (t["low"] > 0) & (t["gain"] >= t["what"].map(least))
    t.to_csv(os.path.join(od, f"phase_knows{suffix}.csv"), index=False, float_format="%.5f")
    pr = pd.DataFrame(prof)
    pr.to_csv(os.path.join(od, f"phase_modes{suffix}.csv"), index=False, float_format="%.5f")
    for (split, m, what, over), q in t.groupby(["split", "model", "what", "over"]):
        res[f"{split}: {m}, {what} over {over}"] = dict(
            holds_on="every level" if len(q) == len(c["states"]) and q["holds"].all() else "some levels" if q["holds"].any() else "no level",
            levels={str(a.states): [round(a.gain, 4), round(a.low, 4), round(a.high, 4)] for a in q.itertuples()})
    if worth:
        w = pd.DataFrame(worth)
        w["holds"] = (w["low"] * w["high"] > 0) & (w["p_shifted"] < 0.05)
        w.to_csv(os.path.join(od, f"phase_reward_fat{suffix}.csv"), index=False, float_format="%.5f")
        for m, q in w[w["primary"]].groupby("model"):
            sign = set(np.sign(q["r"][q["holds"]]))
            res[f"{m}: reward of places with fat gain"] = dict(
                holds_on="no level" if not len(sign) else ("every level" if q["holds"].all() and len(sign) == 1 else "some levels"),
                sign="more where the reward is high" if sign == {1.0} else "less where the reward is high" if sign == {-1.0} else "none or mixed",
                levels={f"{a.states} {a.split}": [round(a.r, 4), round(a.low, 4), round(a.high, 4)] for a in q.itertuples()})
    if acts:
        q = pd.concat(acts, ignore_index=True)
        r = np.hypot(q["north"], q["east"]).clip(lower=1e-9)
        q = q.assign(un=q["north"] / r, ue=q["east"] / r).groupby(["states", "split", "model", "mode", "place"]).agg(
            pm=("pm", "first"), from_day=("from_day", "first"), lat=("lat", "mean"), lon=("lon", "mean"), animals=("animals", "mean"), folds=("fold", "nunique"),
            north=("north", "mean"), east=("east", "mean"), stay=("stay", "mean"), un=("un", "mean"), ue=("ue", "mean")).reset_index()
        q["direction"], q["strength"], q["same_way"] = np.degrees(np.arctan2(q["east"], q["north"])) % 360, np.hypot(q["north"], q["east"]), np.hypot(q["un"], q["ue"])
        q.drop(columns=["north", "east", "un", "ue"]).to_csv(os.path.join(od, f"phase_actions{suffix}.csv"), index=False, float_format="%.4f")
    p = os.path.join(od, f"phase_summary{suffix}.json")
    with open(p + ".tmp", "w") as f:
        json.dump(dict(results=res, min_gain=least, created=dr.now_utc(), code_versions=dr.code_versions()), f, indent=1)
    os.replace(p + ".tmp", p)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(t.round(4).to_string(index=False))
    print(pr.round(3).to_string(index=False))
    if worth:
        print(w.round(3).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["read", "summary"])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--states", type=int, default=3)
    ap.add_argument("--split", default="animal")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args(argv)
    if os.environ.get("OMP_NUM_THREADS"):
        torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    cfg = dr.load(a.yaml)
    if a.stage == "read":
        read(cfg, a.states, a.split, a.fold)
    else:
        summary(cfg, a.suffix)


if __name__ == "__main__":
    main()
