"""
Fit, score and simulate map-cell rewards (models.irl.cell_reward) on tracked animals.

    python -m naturenet.models.irl.run_cell_reward steps    -y <config>.yaml
    python -m naturenet.models.irl.run_cell_reward fit      -y <config>.yaml --set ocean --split animal
    python -m naturenet.models.irl.run_cell_reward hmm      -y <config>.yaml --split animal
    python -m naturenet.models.irl.run_cell_reward simulate -y <config>.yaml --set ocean

Config::

    tracks_csv: ...augmented.land_jittered.csv    # originals and location-error copies (uid <uid>__aug<k>)
    animals_csv: ...            # uid, group_id, trip; only these uids are used
    step_h: 72
    tolerance: 0.25             # of the step, for the fix nearest to each time slot
    n_copies: 10                # copies used for training (0 = originals only); scoring always uses the originals
    scene_index_csv: ...
    env_meta_json: ...
    max_age_days: 1             # of the scene at the step start (past only)
    year_shift_json: ...        # optional manifest with null_year.year_shift: scene of the wrong year for every step
    wrong_max_age_days: 3
    trips: {pm: PM, pb: PB}     # column trip -> indicator
    radius_km: 350
    cells: {ocean: .../cells_ocean.npz, state: ...}      # environment.cell_stack; missing files are skipped
    require: [ocean, state]     # optional: steps need scenes in these files only (default: in all). Sets whose file is not
                                # listed need the same steps, so give a file with fewer scenes its own config and out_dir
    steps_parquet: ...          # optional: steps made by another config (default <out_dir>/steps.parquet)
    geometry: ocean             # the file that gives grid, usable cells and static features
    sets:                       # reward sets: cells = map features (null = none), wrong_year = scenes of the wrong year
      static: {cells: null}
      ocean: {cells: ocean}
      ocean_wrong_year: {cells: ocean, wrong_year: true}
      movement: {cells: null, homing: false, static: false}
      ocean_hmm: {cells: ocean, movement_model: hmm, gammas: [0]}     # movement = prediction of the HMM (run hmm first)
    gammas: [0, 0.5, 0.9]
    horizon: 8
    l2: 0.001
    splits: {animal: {group: group_id, folds: 5}, year: {group: trip_year, folds: 8, purge: group_id}}
                                # or, per split, {folds_csv: ..., column: ..., folds: 5}: fold per uid from a file (-1 = never held
                                # out; uids not in the file are left out)
    use_copies: 2               # optional: location-error copies used from the steps file (default all)
    seed: 0
    hmm: {states: 3, restarts: 3}
    simulate: {split: animal, n: 20, min_steps: 10}
    out_dir: ...

Every set is scored on the same steps: those whose scenes, of the actual and the wrong year, exist in the required cell files.
Finished folds are kept, so an interrupted fit continues where it stopped.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import yaml

from naturenet.environment.scene_stack import SceneStack
from naturenet.models.ssf.candidates import bearings_and_steps, wrap
from naturenet.models.ssf.run_choice_benchmark import group_folds
from naturenet.telemetry.audit import regularize

from .cell_reward import CellReward, Grid, kernel, planning_kernel

TRIP = ["pm", "pb_day", "pm_day", "pb_day2", "pm_day2"]


def sd1(x):
    """Standard deviations, 1 for a variable that is constant in training (it then has no effect, also not on new data)."""
    return np.where(np.isfinite(x) & (x > 1e-6), x, 1.0).astype(np.asarray(x).dtype)


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def km(la1, lo1, la2, lo2):
    a1, a2 = np.deg2rad(la1), np.deg2rad(la2)
    h = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin(np.deg2rad(lo2 - lo1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def steps_path(cfg):
    return cfg.get("steps_parquet") or os.path.join(cfg["out_dir"], "steps.parquet")


# ---------------------------------------------------------------------------------------------------------- steps
def build_steps(cfg):
    out = steps_path(cfg)
    if os.path.exists(out):
        print(f"exists: {out}")
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    d = pd.read_csv(cfg["tracks_csv"], usecols=["uid", "timestamp", "latitude", "longitude"], dtype={"uid": str})
    d["timestamp"] = pd.to_datetime(d["timestamp"], format="mixed", utc=True).dt.tz_convert(None)
    x = d["uid"].str.extract(r"^(.*?)(?:__aug(\d+))?$")
    d["base"], d["rep"] = x[0], pd.to_numeric(x[1]).fillna(0).astype(int)
    an = pd.read_csv(cfg["animals_csv"], dtype={"uid": str}).drop_duplicates("uid").set_index("uid")
    d = d[d["base"].isin(an.index) & (d["rep"] <= int(cfg.get("n_copies", 10)))]
    h = float(cfg["step_h"])
    n_rep = d["rep"].nunique() - 1
    print(f"{d['base'].nunique()} tracks, {n_rep} location-error copies each")
    if n_rep < int(cfg.get("n_copies", 10)):
        print(f"WARNING: {cfg.get('n_copies', 10)} copies asked for, {n_rep} found in {cfg['tracks_csv']}")
    r = regularize(d, h, float(cfg.get("tolerance", 0.25))).sort_values(["uid", "timestamp"])
    rows = []
    for uid, g in r.groupby("uid", sort=False):
        if len(g) < 3:
            continue
        la, lo, t = g["latitude"].to_numpy(), g["longitude"].to_numpy(), g["timestamp"].to_numpy()
        sl, b = bearings_and_steps(la, lo)
        ok = np.diff(t) <= np.timedelta64(int(1.25 * h * 3600), "s")
        k = np.flatnonzero(ok[1:] & ok[:-1]) + 1
        rows.append(pd.DataFrame(dict(uid=g["base"].iat[0], rep=g["rep"].iat[0], time_start=t[k], time=t[k + 1], lat=la[k],
                                      lon=lo[k], heading=b[k - 1], sl_prev=np.maximum(sl[k - 1], 1.0), lat2=la[k + 1],
                                      lon2=lo[k + 1], sl=sl[k], ta=wrap(b[k] - b[k - 1]))))
    s = pd.concat(rows, ignore_index=True)
    first = d[d["rep"] == 0].sort_values("timestamp").groupby("base").first()
    s["home_lat"], s["home_lon"] = s["uid"].map(first["latitude"]), s["uid"].map(first["longitude"])
    t0 = s["uid"].map(first["timestamp"])
    s["trip_day"], s["trip_year"] = (s["time_start"] - t0).dt.total_seconds() / 86400, t0.dt.year
    s["group_id"] = s["uid"].map(an["group_id"]).fillna(s["uid"]).astype(str)
    for c, v in cfg["trips"].items():
        s[c] = (s["uid"].map(an["trip"]) == v).astype(float)
    for c in ("pb", "pm"):
        s[f"{c}_day"] = s[c] * s["trip_day"]
        s[f"{c}_day2"] = s[f"{c}_day"] * s["trip_day"]
    st = SceneStack(cfg["scene_index_csv"], cfg["env_meta_json"], mode="past_only", max_age_days=cfg["max_age_days"])
    ts = st.index["t"].to_numpy()
    j, _ = st.scene_for(s["time_start"])
    s["t"] = np.where(j >= 0, ts[np.clip(j, 0, None)], -1)
    if cfg.get("year_shift_json"):
        with open(cfg["year_shift_json"]) as f:
            sh = json.load(f)["null_year"]["year_shift"]
        sh = {str(u): int(v[0] if isinstance(v, (list, tuple)) else v) for u, v in sh.items()}
        y = s["uid"].map(sh)
        w = pd.Series(pd.Timestamp("1900-01-01"), index=s.index)
        for v, g in s[y.notna()].groupby(y[y.notna()]):
            w.loc[g.index] = (g["time_start"] + pd.DateOffset(years=int(v))).astype(w.dtype)
        ws = SceneStack(cfg["scene_index_csv"], cfg["env_meta_json"], mode="historical_replay",
                        max_age_days=cfg.get("wrong_max_age_days", 3))
        j, _ = ws.scene_for(w)
        s["t_wrong"] = np.where(j >= 0, ts[np.clip(j, 0, None)], -1)
        print(f"{y.isna().groupby(s['uid']).first().sum()} tracks without a year shift")
    o = s[s["rep"] == 0][["uid", "time_start"]].assign(ctx=lambda x: np.arange(len(x)))
    s = s.merge(o, on=["uid", "time_start"], how="inner")        # a copy's step needs the same step of its original
    s.to_parquet(out, index=False, compression="zstd")
    n = s[s["rep"] == 0]
    print(f"{len(n)} steps of {n['uid'].nunique()} tracks ({n['group_id'].nunique()} animals), {len(s) - len(n)} copied "
          f"steps; median step {n['sl'].median():.0f} km -> {out}")


# ----------------------------------------------------------------------------------------------------------- data
class Data:
    """Steps, grid and maps shared by all jobs."""

    def __init__(self, cfg):
        self.cfg, self.dev = cfg, device()
        self.cells = {}
        for k, p in cfg["cells"].items():
            if os.path.exists(p):
                self.cells[k] = dict(np.load(p, allow_pickle=False))
            else:
                print(f"WARNING: cell file missing, sets using it are skipped: {p}")
        geo = self.cells[cfg["geometry"]]
        self.g = Grid(geo["lat"], geo["lon"], geo["shape"], geo["res"], geo["lat_max"], geo["lon_min"], geo["water"],
                      cfg["radius_km"], self.dev)
        self.w = np.flatnonzero(self.g.water)
        s = pd.read_parquet(steps_path(cfg))
        if cfg.get("use_copies") is not None:
            s = s[s["rep"] <= int(cfg["use_copies"])]
        self.st_all = len(s[s["rep"] == 0])
        ok = np.ones(len(s), bool)
        for k in cfg.get("require") or list(self.cells):
            if k not in self.cells:
                print(f"WARNING: steps are not limited to the scenes of {k}: its cell file is missing")
                continue
            c = self.cells[k]
            ok &= s["t"].isin(c["t"]).to_numpy()
            if "t_wrong" in s:
                ok &= s["t_wrong"].isin(c["t"]).to_numpy()
        s = s[ok].reset_index(drop=True)
        self.tent = fit_tentative_steps(s[s["rep"] == 0])
        self.s, self.base = s, None                              # base: replaces logK when set
        sx = geo["static"][self.w]
        self.static = torch.as_tensor((sx - sx.mean(0)) / sd1(sx.std(0)), device=self.dev, dtype=torch.float32)
        self.ctx = s[s["rep"] == 0].drop_duplicates("ctx").set_index("ctx")
        home = self.ctx.drop_duplicates("uid").set_index("uid")
        self.home = torch.as_tensor(km(home["home_lat"].to_numpy()[:, None], home["home_lon"].to_numpy()[:, None],
                                       self.g.lat[self.w][None], self.g.lon[self.w][None]) / 1000,
                                    device=self.dev, dtype=torch.float32)
        self.uidx = pd.Series(np.arange(len(home)), index=home.index)

    def prepare(self, params=None):
        """Candidate cells, kernel and movement terms of every step; steps leaving the window are dropped."""
        s = self.s
        pos = torch.full((self.g.ny * self.g.nx,), -1, dtype=torch.long, device=self.dev)
        pos[torch.as_tensor(self.w, device=self.dev)] = torch.arange(len(self.w), device=self.dev)
        c, lk, mv = [], [], []
        for a in range(0, len(s), 4096):
            q = s.iloc[a:a + 4096]
            x, y, z = kernel(self.g, q["lat"], q["lon"], q["heading"], params or [self.tent])
            c.append(torch.where(x >= 0, pos[x.clamp_min(0).long()], -1).to(torch.int32).cpu())
            lk.append(y.cpu())
            mv.append(z.cpu())
        c, lk, mv = torch.cat(c), torch.cat(lk), torch.cat(mv)
        end = self.g.cell(s["lat2"], s["lon2"])
        end = np.where(end >= 0, pos.cpu().numpy()[np.clip(end, 0, None)], -1)
        end = torch.as_tensor(np.where(end >= 0, end, -9))           # -9: outside the grid or mostly land, never a match
        hit = c == end[:, None]
        ok = hit.any(1).numpy()
        rep0 = (s["rep"] == 0).to_numpy()
        self.report = dict(steps=int(self.st_all), with_maps=int(rep0.sum()), used=int((rep0 & ok).sum()))
        print(f"{self.report['steps']} steps, {self.report['with_maps']} with every map, {self.report['used']} ending in a "
              f"usable cell within {self.cfg['radius_km']} km")
        k = torch.as_tensor(np.flatnonzero(ok))
        self.s, self.cand, self.logK, self.mraw, self.obs = s[ok].reset_index(drop=True), c[k], lk[k], mv[k], hit[k].int().argmax(1)
        n = self.s.groupby("ctx")["rep"].transform("size")
        self.s["w"] = 1.0 / n

    def hmm_kernel(self, split, fold):
        """Log movement kernel of every step predicted by the HMM of this fold (written by the stage hmm)."""
        z = np.load(os.path.join(self.cfg["out_dir"], "fits", f"hmm_{split}", f"fold{fold}.npz"))
        par = [dict(zip(("gamma_shape", "gamma_scale", "vm_kappa", "vm_mu"), v)) for v in z["params"]]
        pr = torch.as_tensor(z["log_prior"][pd.Index(z["ctx"]).get_indexer(self.s["ctx"])], dtype=torch.float32)
        out = []
        for a in range(0, len(self.s), 4096):
            q = self.s.iloc[a:a + 4096]
            lk = kernel(self.g, q["lat"], q["lon"], q["heading"], par)[1].cpu()
            out.append(torch.logsumexp(lk + pr[a:a + 4096, None], -1))
        return torch.cat(out)

    def stats(self, train):
        """Scaling from the training steps only."""
        u = self.cand[train] >= 0
        m = self.mraw[train][u]
        lp = np.log(self.s["sl_prev"].to_numpy()[train])
        c = self.ctx.loc[self.s["ctx"].to_numpy()[train]].drop_duplicates()
        return dict(m_mean=m.mean(0).tolist(), m_sd=m.std(0).clamp_min(1e-6).tolist(), lp=[float(lp.mean()), float(lp.std())],
                    c_mean=c[TRIP].mean().tolist(), c_sd=sd1(c[TRIP].std().to_numpy()).tolist())

    def moves(self, st, idx=None):
        m = self.mraw if idx is None else self.mraw[idx]
        lp = np.log(self.s["sl_prev"].to_numpy())
        lp = torch.as_tensor(((lp if idx is None else lp[idx]) - st["lp"][0]) / st["lp"][1], dtype=torch.float32)
        return move_terms(m, lp[:, None], st)

    def features(self, spec, st):
        """(function ctx ids -> (B, cells, F), names, number of leading features that are not map features)."""
        cx = self.ctx
        lut = torch.full((int(cx.index.max()) + 1,), -1, dtype=torch.long, device=self.dev)
        lut[torch.as_tensor(np.array(cx.index), device=self.dev)] = torch.arange(len(cx), device=self.dev)
        parts, names = [], []
        if spec.get("homing", True):
            c = torch.as_tensor(((cx[TRIP].to_numpy() - st["c_mean"]) / st["c_sd"]), dtype=torch.float32, device=self.dev)
            c = torch.cat([torch.ones(len(c), 1, device=self.dev), c], 1)
            u = torch.as_tensor(np.array(self.uidx.loc[cx["uid"]]), device=self.dev)
            parts.append(lambda i: self.home[u[i]][:, :, None] * c[i][:, None, :])
            names += ["d_home"] + [f"d_home__x__{t}" for t in TRIP]
        if spec.get("static", True):
            parts.append(lambda i: self.static[None].expand(len(i), -1, -1))
            names += [str(x) for x in self.cells[self.cfg["geometry"]]["static_names"]]
        nf = len(names)
        if spec.get("cells"):
            z = self.cells[spec["cells"]]
            col = "t_wrong" if spec.get("wrong_year") else "t"
            X = z["X"][:, self.w]
            if "x_mean" not in st:                               # scaled over the maps of the training steps
                used = np.isin(z["t"], cx.loc[np.unique(self.s["ctx"].to_numpy()[st["_train"]]), col])
                st["x_mean"], st["x_sd"] = X[used].mean((0, 1)).tolist(), sd1(X[used].std((0, 1))).tolist()
            X = torch.as_tensor((X - np.float32(st["x_mean"])) / np.float32(st["x_sd"]), device=self.dev, dtype=torch.float32)
            k = torch.as_tensor(np.searchsorted(z["t"], cx[col].to_numpy()), device=self.dev)
            parts.append(lambda i: X[k[i]])
            names += [str(x) for x in z["names"]]
        if not parts:
            nw = len(self.w)
            return (lambda i: torch.zeros(len(i), nw, 0, device=self.dev)), names, nf
        return (lambda i: torch.cat([p(lut[i]) for p in parts], 2)), names, nf

    def model(self, fs, nr, st, idx, gamma):
        K, M, _ = self.plan
        mm, ms = (torch.as_tensor(st[k][:2], device=self.dev) for k in ("m_mean", "m_sd"))
        ix = torch.as_tensor(idx)
        steps = dict(cand=self.cand[ix], logK=self.logK[ix][..., 0] if self.base is None else self.base[ix], move=self.moves(st, ix), obs=self.obs[ix],
                     ctx=torch.as_tensor(self.s["ctx"].to_numpy()[idx]), w=torch.as_tensor(self.s["w"].to_numpy()[idx], dtype=torch.float32))
        c = self.cfg
        return CellReward(K, (M - mm) / ms, fs, nr, {k: v.to(self.dev) for k, v in steps.items()}, gamma, c["horizon"],
                          c.get("batch", 256), c["l2"])


def move_terms(m, lp, st):
    """Distance, log distance and turning, each also with the previous step length."""
    z = (m - torch.as_tensor(st["m_mean"], device=m.device)) / torch.as_tensor(st["m_sd"], device=m.device)
    return torch.cat([z, z * lp[..., None]], -1).float()


def fit_tentative_steps(s):
    from scipy import stats
    k, _, sc = stats.gamma.fit(s["sl"].clip(lower=1.0), floc=0)
    kap, mu, _ = stats.vonmises.fit(s["ta"], fscale=1)
    return dict(gamma_shape=float(k), gamma_scale=float(sc), vm_kappa=float(kap), vm_mu=float(mu))


def splits(s, sp, seed):
    if sp.get("columns"):                                         # one column per fold ("heat_{fold}"): 0 = train, 1 = test, empty = neither
        f, out = pd.read_csv(sp["folds_csv"], dtype={"uid": str}).set_index("uid"), []
        for k in range(int(sp["folds"])):
            v = s["uid"].map(f[sp["columns"].format(fold=k)]).to_numpy(float)
            out.append((np.flatnonzero(v == 0), np.flatnonzero((v == 1) & (s["rep"] == 0).to_numpy())))
        return out
    if sp.get("folds_csv"):
        f = pd.read_csv(sp["folds_csv"], dtype={"uid": str}).set_index("uid")[sp["column"]]
        f, own, out = s["uid"].map(f).to_numpy(float), (s["rep"] == 0).to_numpy(), []
        for k in range(int(sp["folds"])):
            te = f == k
            tr = np.isfinite(f) & ~te
            if sp.get("purge"):
                tr &= ~s[sp["purge"]].astype(str).isin(set(s.loc[te, sp["purge"]].astype(str))).to_numpy()
            out.append((np.flatnonzero(tr), np.flatnonzero(te & own)))
        return out
    g = s[sp["group"]].astype(str)
    out = []
    for f in group_folds(g[s["rep"] == 0], int(sp["folds"]), seed):
        te = g.isin(f).to_numpy()
        tr = ~te
        if sp.get("purge"):
            tr &= ~s[sp["purge"]].astype(str).isin(set(s.loc[te, sp["purge"]].astype(str))).to_numpy()
        out.append((np.flatnonzero(tr), np.flatnonzero(te & (s["rep"] == 0).to_numpy())))
    return out


# ------------------------------------------------------------------------------------------------------------ fit
def fit(cfg, name, split):
    od = os.path.join(cfg["out_dir"], "fits", f"{name}_{split}")
    done = os.path.join(od, "scores.parquet")
    if os.path.exists(done):
        print(f"exists: {done}")
        return
    os.makedirs(od, exist_ok=True)
    spec = cfg["sets"][name]
    D = Data(cfg)
    if spec.get("cells") and spec["cells"] not in D.cells:
        print(f"WARNING: set {name} skipped: no cell file for {spec['cells']}")
        return
    if spec.get("movement_model") == "hmm" and not os.path.exists(os.path.join(cfg["out_dir"], "fits", f"hmm_{split}", "scores.parquet")):
        print(f"WARNING: set {name} skipped: no finished HMM for {split}")
        return
    D.prepare()
    D.plan = planning_kernel(D.g, D.tent)
    gammas = [float(x) for x in (spec.get("gammas") or cfg["gammas"])]
    parts = []
    for k, (tr, te) in enumerate(splits(D.s, cfg["splits"][split], int(cfg.get("seed", 0)))):
        if not len(tr) or not len(te):
            print(f"WARNING: fold {k} is empty")
            continue
        st = fs = None
        th = None
        for gm in gammas:
            p = os.path.join(od, f"fold{k}_g{gm:g}")
            if os.path.exists(p + ".parquet"):
                parts.append(pd.read_parquet(p + ".parquet"))
                with open(p + ".json") as f:
                    th = json.load(f)["theta"]
                continue
            if fs is None:
                st = D.stats(tr)
                st["_train"] = tr
                fs, names, nf = D.features(spec, st)
                st.pop("_train")
                D.base = D.hmm_kernel(split, k) if spec.get("movement_model") == "hmm" else None
            m = D.model(fs, len(names), st, tr, gm)
            th, rep = m.fit(th, int(cfg.get("max_iter", 200)))
            del m
            m = D.model(fs, len(names), st, te, gm)
            o = D.s.iloc[te][["ctx", "uid", "group_id", "trip_year", "time_start"]].copy()
            o["logp"], o["set"], o["split"], o["fold"], o["gamma"] = m.logp(th), name, split, k, gm
            o["reward_map"], o["reward_fixed"] = path_reward(D, m, fs, th, nf, te)
            if not rep["converged"]:
                print(f"WARNING: fold {k}, gamma {gm:g}: {rep['message']}")
            print(f"{name} {split} fold {k} gamma {gm:g}: train {-rep['nll']:.4f}, held out {o['logp'].mean():.4f} per step, "
                  f"{rep['iterations']} iterations", flush=True)
            mv = ["dist", "log_dist", "cos_turn", "dist__x__prev", "log_dist__x__prev", "cos_turn__x__prev"]
            with open(p + ".json", "w") as f:
                json.dump(dict(theta=[float(x) for x in th], names=mv + names, scale=st, gamma=gm, fold=k, fit=rep,
                               test_uids=sorted(D.s["uid"].iloc[te].unique()), steps=D.report), f)
            o.to_parquet(p + ".parquet", index=False)
            parts.append(o)
            del m
    pd.concat(parts, ignore_index=True).to_parquet(done, index=False)


@torch.no_grad()
def path_reward(D, m, fs, th, nf, te):
    """Reward at the cell each held-out animal chose minus the mean over the cells it could reach (weighted by the
    movement kernel): the part from maps of the day, and the fixed part (homing, sea floor)."""
    beta = torch.as_tensor(np.asarray(th)[m.nm:], dtype=torch.float32, device=D.dev)
    out = np.zeros((2, len(te)))
    ctx = torch.as_tensor(D.s["ctx"].to_numpy()[te], device=D.dev)
    for a in range(0, len(te), 512):
        i = torch.as_tensor(te[a:a + 512])
        c, x = D.cand[i].to(D.dev).long(), fs(ctx[a:a + 512])
        p = torch.where(c >= 0, D.logK[i][..., 0].to(D.dev), -torch.inf).softmax(1)
        for q, r in enumerate((x[..., nf:] @ beta[nf:], x[..., :nf] @ beta[:nf])):
            v = r.gather(1, c.clamp_min(0))
            out[q, a:a + 512] = (v.gather(1, D.obs[i].to(D.dev)[:, None])[:, 0] - (p * v).sum(1)).cpu().numpy()
    return out


# ------------------------------------------------------------------------------------------------------------ hmm
def hmm(cfg, split, only=None):
    """Step-length / turning-angle HMM on the same steps: its prediction for the next step, integrated over the cells.

    Finished folds are kept. ``only``: fit this fold and stop, so that folds can run side by side; a call without it joins them."""
    from naturenet.models.hmm.step_hmm import _fit_one
    od = os.path.join(cfg["out_dir"], "fits", f"hmm_{split}")
    done = os.path.join(od, "scores.parquet")
    if os.path.exists(done):
        print(f"exists: {done}")
        return
    os.makedirs(od, exist_ok=True)
    D = Data(cfg)
    D.prepare()
    keep = D.s
    h, n = cfg.get("hmm") or {}, int((cfg.get("hmm") or {}).get("states", 3))
    a = pd.read_parquet(steps_path(cfg))
    a = a[a["rep"] == 0].sort_values(["uid", "time_start"]).reset_index(drop=True)
    new = (a["uid"] != a["uid"].shift()) | (a["time_start"] != a["time"].shift())
    a["track_id"] = a["uid"] + "_" + new.cumsum().astype(str)
    a["step_m"], a["angle"] = a["sl"].clip(lower=1.0), a["ta"]          # km; the HMM only needs one unit throughout
    parts = []
    for k, (tr, te) in enumerate(splits(keep, cfg["splits"][split], int(cfg.get("seed", 0)))):
        if only is not None and k != only:
            continue
        mine = os.path.join(od, f"fold{k}_scores.parquet")
        if os.path.exists(mine) and os.path.exists(os.path.join(od, f"fold{k}.npz")):
            print(f"exists: {mine}")
            parts.append(pd.read_parquet(mine))
            continue
        # training tracks: animals of the fold's training steps, with every step they have
        x = a[a["uid"].isin(set(keep["uid"].iloc[tr]))].reset_index(drop=True)
        mdl, res, *_ = _fit_one(x, dict(step_covs=[], trans=[]), n, dict(zeromass=False),
                                dict(restarts=int(h.get("restarts", 3)), max_iter=int(h.get("max_iter", 500))), seed=k)
        p = mdl.unpack(res.x)
        b = np.cumsum(np.r_[p["mean"][0, 0], np.log1p(np.exp(p["mean"][1:, 0]))])
        mu, sd, kap = np.exp(b), np.exp(p["sd"][:, 0]), np.exp(p["kappa"])
        sd, kap = np.maximum(sd, 0.1 * mu), np.minimum(kap, 100.0)      # a state collapsed on a few steps predicts nothing
        par = [dict(gamma_shape=(m / s) ** 2, gamma_scale=s * s / m, vm_kappa=q, vm_mu=0.0) for m, s, q in zip(mu, sd, kap)]
        G = np.zeros((n, n))
        G[~np.eye(n, dtype=bool)] = p["trans"][:, 0]
        G = np.exp(G) / np.exp(G).sum(1, keepdims=True)
        d0 = np.exp(np.r_[0, p["delta"]])
        y = a                                                   # every step: rewards on top of the HMM train on them
        prior = np.zeros((len(y), n))
        from scipy import stats
        E = np.column_stack([stats.gamma.pdf(y["step_m"], q["gamma_shape"], scale=q["gamma_scale"]) *
                             stats.vonmises.pdf(y["angle"], q["vm_kappa"]) for q in par])
        tid = y["track_id"].to_numpy()
        for i in range(len(y)):                                 # state probabilities before each step (past steps only)
            if i == 0 or tid[i] != tid[i - 1]:
                f = d0 / d0.sum()
            else:
                e = f * E[i - 1]
                f = (e / max(e.sum(), 1e-300)) @ G
            prior[i] = f
        np.savez_compressed(os.path.join(od, f"fold{k}.npz"), ctx=y["ctx"].to_numpy(), log_prior=np.log(np.clip(prior, 1e-12, None)),
                            params=np.array([[v[c] for c in ("gamma_shape", "gamma_scale", "vm_kappa", "vm_mu")] for v in par]),
                            trans=G, start=d0 / d0.sum(), converged=bool(res.success))
        q = keep.iloc[te]
        pr = torch.as_tensor(np.log(np.clip(prior[pd.Index(y["ctx"]).get_indexer(q["ctx"])], 1e-12, None)))
        lp = []
        for i in range(0, len(q), 4096):
            z = q.iloc[i:i + 4096]
            c, lk, _ = kernel(D.g, z["lat"], z["lon"], z["heading"], par)
            u = torch.logsumexp(lk.double().cpu() + pr[i:i + 4096, None], -1)
            u = torch.where(c.cpu() >= 0, u, -torch.inf).log_softmax(1)
            lp.append(u.gather(1, D.obs[torch.as_tensor(te[i:i + 4096])][:, None])[:, 0])
        o = q[["ctx", "uid", "group_id", "trip_year", "time_start"]].copy()
        o["logp"], o["set"], o["split"], o["fold"], o["gamma"] = torch.cat(lp).numpy(), "hmm", split, k, 0.0
        print(f"hmm {split} fold {k}: mean steps {np.round(mu).tolist()} km, held out {o['logp'].mean():.4f} per step", flush=True)
        o.to_parquet(mine + ".tmp", index=False)
        os.replace(mine + ".tmp", mine)                         # written last: the fold is finished when it exists
        parts.append(o)
    if only is None:
        pd.concat(parts, ignore_index=True).to_parquet(done + ".tmp", index=False)
        os.replace(done + ".tmp", done)
    elif not parts:
        raise SystemExit(f"STOP: the split {split} has no fold {only}")


# ------------------------------------------------------------------------------------------------------- simulate
def track_stats(lat, lon, day, home, cell):
    """Per-step and per-trip statistics of paths (paths, steps + 1)."""
    d = km(lat[:, :-1], lon[:, :-1], lat[:, 1:], lon[:, 1:])
    turn = np.array([np.abs(wrap(np.diff(bearings_and_steps(a, b)[1]))) for a, b in zip(lat, lon)])
    far = km(home[0], home[1], lat, lon)
    return (dict(step_km=d.ravel(), latitude=lat[:, 1:].ravel(), longitude=lon[:, 1:].ravel()), dict(turn_rad=turn.ravel()),
            dict(max_km=far.max(1), day_farthest=day[far.argmax(1)], n_cells=[len(np.unique(c)) for c in cell]))


@torch.no_grad()
def simulate(cfg, name):
    """Trips of held-out animals simulated from their first position with the reward fitted without them."""
    c = cfg["simulate"]
    od = os.path.join(cfg["out_dir"], "simulated")
    done = os.path.join(od, f"{name}.parquet")
    if os.path.exists(done):
        print(f"exists: {done}")
        return
    os.makedirs(od, exist_ok=True)
    fd = os.path.join(cfg["out_dir"], "fits", f"{name}_{c['split']}")
    if not os.path.exists(os.path.join(fd, "scores.parquet")):
        print(f"WARNING: set {name} has no finished fit; nothing simulated")
        return
    spec, D = cfg["sets"][name], Data(cfg)
    o = D.s[D.s["rep"] == 0].sort_values(["uid", "time_start"])
    run = ((o["uid"] != o["uid"].shift()) | (o["time_start"] != o["time"].shift())).cumsum()
    size = o.groupby(run)["uid"].transform("size")
    o = o[size == size.groupby(o["uid"]).transform("max")]       # longest unbroken stretch of every trip
    o = o[run[o.index] == run[o.index].groupby(o["uid"]).transform("first")]
    o = o[o.groupby("uid")["uid"].transform("size") >= int(c["min_steps"])]
    D.plan = planning_kernel(D.g, D.tent)
    pos = D.plan[2]
    n, rng = int(c["n"]), torch.Generator(device=D.dev).manual_seed(int(cfg.get("seed", 0)))
    off = torch.as_tensor(D.g.off, device=D.dev)
    rows, seen = [], set()
    for gm in [float(x) for x in (spec.get("gammas") or cfg["gammas"])]:
        for k in range(int(cfg["splits"][c["split"]]["folds"])):
            p = os.path.join(fd, f"fold{k}_g{gm:g}.json")
            if not os.path.exists(p):
                continue
            with open(p) as f:
                z = json.load(f)
            st, th = z["scale"], torch.as_tensor(z["theta"], dtype=torch.float32, device=D.dev)
            fs, names, _ = D.features(spec, st)
            mm, ms = (torch.as_tensor(st[q][:2], device=D.dev) for q in ("m_mean", "m_sd"))
            sim = CellReward.__new__(CellReward)
            sim.K0, sim.M0, sim.features, sim.gamma, sim.H = D.plan[0], (D.plan[1] - mm) / ms, fs, gm, int(cfg["horizon"])
            sim.nm, sim.dev = 6, D.dev
            trips = {u: g for u, g in o[o["uid"].isin(z["test_uids"])].groupby("uid")}
            uids = sorted(trips, key=lambda u: -len(trips[u]))
            if not uids:
                continue
            L = np.array([len(trips[u]) for u in uids])
            ctx = np.full((len(uids), L.max()), -1)
            for i, u in enumerate(uids):
                ctx[i, :L[i]] = trips[u]["ctx"]
            f0 = pd.DataFrame([trips[u].iloc[0] for u in uids])
            la, lo, hd, sp = (np.repeat(f0[q].to_numpy(float), n) for q in ("lat", "lon", "heading", "sl_prev"))
            path = [(la, lo)]
            for q in range(L.max()):
                m = int((L > q).sum())                           # trips still running (sorted by length)
                _, att = sim.maps(th, ctx[:m, q])
                N = m * n
                x, lk, mv = kernel(D.g, la[:N], lo[:N], hd[:N], [D.tent])
                lp = torch.as_tensor((np.log(sp[:N]) - st["lp"][0]) / st["lp"][1], dtype=torch.float32, device=D.dev)
                u = lk[..., 0] + move_terms(mv, lp[:, None], st) @ th[:6] + \
                    att.repeat_interleave(n, 0).gather(1, pos[x.clamp_min(0).long()].clamp_min(0))
                u = torch.where(x >= 0, u, -torch.inf)
                stay = ~torch.isfinite(u).any(1)
                u[stay] = 0
                j = torch.multinomial(u.softmax(1), 1, generator=rng)[:, 0]
                jit = torch.rand(N, 2, generator=rng, device=D.dev, dtype=torch.float64)
                r0 = np.floor((D.g.lat_max - la[:N]) / D.g.res)
                c0 = np.floor((lo[:N] - D.g.lon_min) / D.g.res)
                r1, c1 = r0 + off[j, 0].cpu().numpy(), c0 + off[j, 1].cpu().numpy()
                jit = jit.cpu().numpy()
                la1, lo1 = D.g.lat_max - (r1 + jit[:, 0]) * D.g.res, D.g.lon_min + (c1 + jit[:, 1]) * D.g.res
                s_ = stay.cpu().numpy()
                la1[s_], lo1[s_] = la[:N][s_], lo[:N][s_]
                y = np.sin(np.deg2rad(lo1 - lo[:N])) * np.cos(np.deg2rad(la1))
                v = np.cos(np.deg2rad(la[:N])) * np.sin(np.deg2rad(la1)) - \
                    np.sin(np.deg2rad(la[:N])) * np.cos(np.deg2rad(la1)) * np.cos(np.deg2rad(lo1 - lo[:N]))
                sp = np.maximum(km(la[:N], lo[:N], la1, lo1), 1.0)
                hd, la, lo = np.arctan2(y, v), la1, lo1
                path.append((la, lo))
            for i, u in enumerate(uids):
                t = trips[u]
                sl = slice(i * n, i * n + n)
                a, b = (np.stack([q[w][sl] for q in path[:L[i] + 1]], 1) for w in (0, 1))
                day = np.r_[t["trip_day"], t["trip_day"].iloc[-1] + float(cfg["step_h"]) / 24]
                home = (t["home_lat"].iloc[0], t["home_lon"].iloc[0])
                todo = [(name, a, b)]
                if u not in seen:
                    seen.add(u)
                    todo.append(("observed", np.r_[t["lat"], t["lat2"].iloc[-1]][None], np.r_[t["lon"], t["lon2"].iloc[-1]][None]))
                for who, x, y in todo:
                    for grp in track_stats(x, y, day, home, D.g.cell(x, y)):
                        for q, v in grp.items():
                            rows.append(pd.DataFrame(dict(source=who, gamma=gm if who != "observed" else np.nan, uid=u, statistic=q,
                                                          value=np.asarray(v, np.float32))))
            print(f"{name} gamma {gm:g} fold {k}: {len(uids)} trips x {n}", flush=True)
    if not rows:
        print(f"WARNING: set {name}: no trip of at least {c['min_steps']} unbroken steps")
        return
    pd.concat(rows, ignore_index=True).to_parquet(done, index=False, compression="zstd")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["steps", "fit", "hmm", "simulate"])
    p.add_argument("-y", "--yaml", required=True)
    p.add_argument("--set")
    p.add_argument("--split", default="animal")
    a = p.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    if a.stage == "steps":
        build_steps(cfg)
    elif a.stage == "fit":
        fit(cfg, a.set, a.split)
    elif a.stage == "hmm":
        hmm(cfg, a.split)
    else:
        simulate(cfg, a.set)


if __name__ == "__main__":
    main()
