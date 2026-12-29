"""
Personal movement rewards on map cells: what all animals share, what belongs to one animal, and what the day's ocean adds.

    P(cell) ~ exp( HMM(cell) + movement . beta + homing + sea floor + [ocean] + [own route] + movement . b_animal ),
    b ~ N(0, tau_animal^2) per animal and trip type, plus a part per trip that keeps one-off behaviour out of b

HMM(cell) is the hidden-Markov prediction of the next step (run_cell_reward hmm), with a fixed weight of 1: every model has to
add something to it. Location-error copies of a step share one unit of weight; scoring uses the original tracks only.

    python -m naturenet.models.irl.layered_reward folds    -y layered_reward.yaml
    python -m naturenet.models.irl.layered_reward hmm      -y layered_reward.yaml --split repeat
    python -m naturenet.models.irl.layered_reward hmm      -y layered_reward.yaml --split animal --states 5
    python -m naturenet.models.irl.layered_reward states   -y layered_reward.yaml
    python -m naturenet.models.irl.layered_reward fold     -y layered_reward.yaml --split repeat --fold 0 [--group cues]
    python -m naturenet.models.irl.layered_reward simulate -y layered_reward.yaml --model personal --split repeat
    python -m naturenet.models.irl.layered_reward summary  -y layered_reward.yaml [--group cues]
    python -m naturenet.models.irl.layered_reward by_states -y layered_reward.yaml

Splits (one fold file for all jobs):
  repeat  a trip of an animal whose OTHER trips are in training: may the reward be personal?
  animal  animals never seen in training
  year    years never seen in training, without the other trips of the animals tracked in them

Terms of a model (config ``models: {name: {terms: [...], style: true}}``):
  movement, homing, seafloor           shared by all animals
  type_movement, type_seafloor         difference between the two trip types (homing has it already)
  temperature, ocean                   maps of the day, also by trip type; ``_wrong_year``: maps of another year (chance check)
  route_own, route_other               log km to the animal's other training trips, or to those of a similar animal
  magnetic:<deg>                       difference in inclination and intensity to the departure site; field turned by <deg>
  sky:<k>                              storms, moonlight and clear dark hours x step length and turning; k > 0: other dates
``style`` adds the personal part. Such a model is scored three times: own, typical (no personal part) and swapped (the part of
other animals on the same trip type). The animal's other trips may be earlier or later: this is a test of repeatability.

``--states K`` does a stage on top of an HMM with K states instead of ``hmm: states`` of the config; everything of it is under
<out_dir>/hmm_states/k<K>. ``hmm --fold f`` fits one fold; ``hmm`` without it joins the folds and fits missing ones.
``by_states`` puts the rewards on 3, 4, 7 ... states (``reward_states``) side by side: a result that holds on every level does not
depend on how finely movement was divided; one that holds on some belongs to that view.

Every fitted model is one file, so an interrupted fold continues where it stopped.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.spatial import cKDTree

from naturenet.models.ssf.layered_choice import _logp, _starts, _xyz, fit, partners, trip_folds
from naturenet.models.ssf.run_choice_benchmark import group_folds, grouped_bootstrap_gain
from naturenet.telemetry.ingest import read_tracks
from naturenet.telemetry.provenance import code_versions, now_utc
from naturenet.telemetry.rhythms import load_animals
from naturenet.telemetry.schema import read_manifest_or_warn

from . import run_cell_reward as rc
from .cell_reward import kernel

MOVE = ["dist", "log_dist", "cos_turn"]
SKY = ["storm", "moonlight", "clear_dark"]
MOVEMENT_ONLY = ("movement", "type_movement", "sky")              # not a property of the cell alone
STATS = ["step_km", "turn_rad", "place", "max_km", "day_farthest", "n_cells"]


# ---------------------------------------------------------------- folds

def make_folds(cfg):
    p = cfg["folds_csv"]
    if os.path.exists(p):
        print(f"exists: {p}")
        return
    if not os.path.exists(rc.steps_path(cfg)):
        raise SystemExit(f"STOP: no steps: {rc.steps_path(cfg)} (plan 05, job steps)")
    an = load_animals(cfg)
    an = an[an.index.isin(pd.read_parquet(rc.steps_path(cfg), columns=["uid"])["uid"].unique())]
    seed, sp = int(cfg.get("seed", 0)), cfg["splits"]
    d = an[["group_id", "trip", "year"]].copy()
    d["group_id"] = d["group_id"].astype(str)
    for c, name in (("animal", "group_id"), ("year", "year")):
        for k, g in enumerate(group_folds(d[name], int(sp[c]["folds"]), seed)):
            d.loc[d[name].astype(str).isin(g), f"{c}_fold"] = k
    d["repeat_fold"] = trip_folds(d, int(sp["repeat"]["folds"]), seed).reindex(d.index).fillna(-1)
    f = [c for c in d if c.endswith("_fold")]
    d[f] = d[f].astype(int)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    d.rename_axis("uid").reset_index().to_csv(p + ".tmp", index=False)
    os.replace(p + ".tmp", p)
    print(f"{len(d)} trips of {d['group_id'].nunique()} animals, {(d['repeat_fold'] >= 0).sum()} of them of animals with 2+ trips -> {p}")


# ---------------------------------------------------------------- data

class Steps:
    """Steps, candidate cells and everything a term needs, for one split and fold."""

    def __init__(self, cfg, split, fold):
        self.cfg, self.D = cfg, rc.Data(cfg)
        D = self.D
        D.prepare()
        self.tr, self.te = rc.splits(D.s, cfg["splits"][split], int(cfg.get("seed", 0)))[fold]
        self.s = s = D.s
        self.hmm = D.hmm_kernel(split, fold).numpy().astype(np.float64)
        self.cand, self.obs, self.m = D.cand.numpy(), D.obs.numpy(), D.mraw.numpy()
        self.pm, self.trip = s["pm"].to_numpy(float), s[rc.TRIP].to_numpy(float)
        self.lp = np.log(s["sl_prev"].to_numpy(float))
        self.home, self.floor = D.home.cpu().numpy(), D.static.cpu().numpy()
        self.u = D.uidx.loc[s["uid"]].to_numpy()                  # row of D.home and of the route maps
        self.uids = np.array(D.uidx.index)
        self.kind = (s["group_id"].astype(str) + "|" + np.where(self.pm > 0.5, "pm", "pb")).to_numpy()
        self.code, self.kinds = pd.factorize(self.kind)
        self.lat, self.lon = D.g.lat[D.w], D.g.lon[D.w]
        self.floor_names = [str(x) for x in D.cells[cfg["geometry"]]["static_names"]]
        self.route, self.fields = {}, {}
        t = s.drop_duplicates("uid").set_index("uid")
        self.trips = pd.DataFrame(dict(group_id=t["group_id"].astype(str), group=t["pm"], trip_year=t["trip_year"]))
        held = set(s["uid"].iloc[self.te])
        train = set(s["uid"].iloc[self.tr])
        self.train = [u for u in self.trips.index if u in train]
        self.held = [u for u in self.trips.index if u in held]

    def routes(self):
        """log(1 + km) from every cell to the animal's other training trips, and to as many trips of its exchange partners."""
        if self.route:
            return
        man = read_manifest_or_warn(self.cfg["tracks_manifest"], "routes")
        if man is None:
            raise SystemExit("STOP: no track manifest (plan 01)")
        tk = read_tracks(man["tracks"])
        tk = tk[tk["uid"].isin(self.trips.index)].iloc[::int(self.cfg.get("route_every", 2))]
        xyz = {u: _xyz(g["latitude"], g["longitude"]) for u, g in tk.groupby("uid")}
        T, train, cells = self.trips, set(self.train), _xyz(self.lat, self.lon)
        part = partners(T, self.train, int(self.cfg.get("n_swaps", 20)), np.random.default_rng(int(self.cfg.get("seed", 0)) + 1))
        own, oth = np.zeros((2, len(self.uids), len(cells)), np.float32)
        for i, u in enumerate(self.uids):
            mine = [v for v in T.index[T["group_id"] == T.at[u, "group_id"]] if v != u and v in train and v in xyz]
            theirs = [v for v in part.get(u, []) if v in xyz][:len(mine)]
            if not mine or len(theirs) < len(mine):
                continue
            for ref, out in ((mine, own), (theirs, oth)):
                c = cKDTree(np.vstack([xyz[v] for v in ref])).query(cells)[0]
                out[i] = np.log1p(2 * 6371.0 * np.arcsin(np.clip(c / 2, 0, 1)))
        self.route = dict(route_own=own, route_other=oth)

    def magnetic(self, deg):
        """|difference| to the departure site in inclination (degrees) and intensity (uT), per trip and cell."""
        if deg not in self.fields:
            from naturenet.telemetry.magnetic_field import Field
            f = Field(self.cfg["igrf"])
            h = self.s.drop_duplicates("uid").set_index("uid").loc[self.uids]
            yr = h["trip_year"].to_numpy(float) + 0.5
            at = f.elements(h["home_lat"].to_numpy(), h["home_lon"].to_numpy() + deg, yr)
            out = np.zeros((len(self.uids), len(self.lat), 2), np.float32)
            for y in np.unique(yr):
                e, k = f.elements(self.lat, self.lon + deg, np.full(len(self.lat), y)), np.flatnonzero(yr == y)
                out[k, :, 0] = np.abs(e["inclination"][None] - at["inclination"][k, None])
                out[k, :, 1] = np.abs(e["intensity"][None] - at["intensity"][k, None]) / 1000
            self.fields[deg] = out
        return self.fields[deg]

    def sky(self, k):
        p = self.cfg["sky_parquet"]
        if not os.path.exists(p):
            raise SystemExit(f"STOP: no sky conditions: {p} (plan 08b, job sky)")
        q = pd.read_parquet(p).set_index(["uid", "time_start"])
        have = [c for c in SKY if q[f"{c}_0"].notna().mean() > 0.5]
        if len(have) < len(SKY):
            print(f"WARNING: no data for {sorted(set(SKY) - set(have))}; left out")
        x = q[[f"{c}_{k}" for c in have]].reindex(pd.MultiIndex.from_frame(self.s[["uid", "time_start"]])).to_numpy(float)
        return np.where(np.isfinite(x), x, np.nanmean(x, 0)), have


def rows(S, idx):
    """One row per step and usable cell; steps of an animal and trip type, and of a trip, are contiguous."""
    s = S.s
    idx = np.asarray(idx)
    idx = idx[np.lexsort((s["rep"].to_numpy()[idx], s["ctx"].to_numpy()[idx], S.u[idx], S.code[idx]))]
    c = S.cand[idx]
    i, j = np.nonzero(c >= 0)
    return dict(step=idx[i], sid=i, col=j, cell=c[i, j], chosen=(j == S.obs[idx][i]).astype(float), order=idx)


def columns(S, R, terms, st, maps_only=False):
    """Columns of the terms (n, p) and their names. ``st`` collects the scaling when it is empty, and is applied otherwise."""
    out, names = [], []
    k, cell = R["step"], R["cell"]
    half = S.pm[k] - 0.5

    def z(key, a):
        if key not in st:
            st[key] = [np.atleast_1d(a.mean(0, dtype=np.float64)).tolist(), np.atleast_1d(rc.sd1(a.std(0, dtype=np.float64))).tolist()]
        return (a - np.array(st[key][0])) / np.array(st[key][1])

    def add(cols, nn):
        out.append(cols)
        names.extend(nn)

    def move():
        return z("move", S.m[k, R["col"]])

    for t in terms:
        kind, _, arg = t.partition(":")
        if maps_only and kind in MOVEMENT_ONLY:
            continue
        if kind == "movement":
            m, lp = move(), z("prev", S.lp[k][:, None])
            add(np.hstack([m, m * lp]), [f"move:{c}" for c in MOVE] + [f"move:{c}:prev" for c in MOVE])
        elif kind == "type_movement":
            add(move() * half[:, None], [f"type:move:{c}" for c in MOVE])
        elif kind == "homing":
            h = S.home[S.u[k], cell][:, None]
            add(np.hstack([h, h * z("trip", S.trip[k])]), ["home"] + [f"home:{c}" for c in rc.TRIP])
        elif kind == "seafloor":
            add(S.floor[cell].astype(float), [f"floor:{c}" for c in S.floor_names])
        elif kind == "type_seafloor":
            add(S.floor[cell] * half[:, None], [f"type:floor:{c}" for c in S.floor_names])
        elif kind in ("temperature", "ocean", "temperature_wrong_year", "ocean_wrong_year"):
            q = S.D.cells[S.cfg["ocean_cells"]]
            nn = [str(x) for x in q["names"]]
            base = S.cfg["temperature"] if kind.startswith("temp") else [x for x in nn if not x.endswith("_sq")]
            if not hasattr(S, "X"):
                S.X = q["X"][:, S.D.w]
            tt = np.searchsorted(q["t"], S.s["t_wrong" if kind.endswith("wrong_year") else "t"].to_numpy())
            v = z(kind, S.X[tt[k], cell][:, [nn.index(x) for x in base]])
            sq = [i for i, x in enumerate(base) if x in S.cfg["temperature"]]
            v = np.hstack([v, v[:, sq] ** 2])
            vn = [f"map:{x}" for x in base] + [f"map:{base[i]}^2" for i in sq]
            add(np.hstack([v, v * half[:, None]]), vn + [f"type:{x}" for x in vn])
        elif kind in ("route_own", "route_other"):
            S.routes()
            add(S.route[kind][S.u[k], cell][:, None].astype(float), ["route"])
        elif kind == "magnetic":
            v = z(t, S.magnetic(float(arg))[S.u[k], cell])
            tr = z("trip", S.trip[k])
            add(np.hstack([v] + [v * tr[:, [i]] for i in range(tr.shape[1])]),
                [f"magnetic:{a}{b}" for b in ["", *[f":{c}" for c in rc.TRIP]] for a in ("inclination", "intensity")])
        elif kind == "sky":
            x, have = S.sky(int(arg))
            v, m = z(t, x[k]), move()
            add(np.hstack([v * m[:, [0]], v * m[:, [2]]]), [f"sky:{a}:{b}" for b in ("dist", "cos_turn") for a in have])
        else:
            raise SystemExit(f"STOP: unknown term {t}")
    return (np.hstack(out) if out else np.zeros((len(k), 0))), names


# ---------------------------------------------------------------- held-out folds

def models_of(cfg, split, group):
    if group == "cues":
        c, out = cfg["cues"], {}
        base = [*cfg["models"]["core"]["terms"], *(["route_own"] if split == "repeat" else [])]
        out["base"] = dict(terms=base)
        for d in [0, *c["rotations"]]:
            out[f"magnetic_{d}"] = dict(terms=[*base, f"magnetic:{d}"])
        for k in range(int(c["shifts"]) + 1):
            out[f"sky_{k}"] = dict(terms=[*base, f"sky:{k}"])
        return out
    return {n: m for n, m in cfg["models"].items() if split in m.get("splits", list(cfg["splits"]))}


def fold_dir(cfg, split, k, group):
    return os.path.join(cfg["out_dir"], "layers" if group == "main" else group, split, f"fold{k}")


def run_fold(cfg, split, k, group):
    od = fold_dir(cfg, split, k, group)
    done = os.path.join(od, "scores.parquet")
    if os.path.exists(done):
        print(f"exists: {done}")
        return
    if not os.path.exists(os.path.join(cfg["out_dir"], "fits", f"hmm_{split}", "scores.parquet")):
        raise SystemExit(f"STOP: no finished HMM for the split {split}: finish plan 08, then run this plan with --rerun-failed")
    os.makedirs(od, exist_ok=True)
    S = Steps(cfg, split, k)
    if not len(S.te):
        raise SystemExit(f"STOP: fold {k} of {split} has no test step")
    A, B = rows(S, S.tr), rows(S, S.te)
    s, parts = S.s, []
    off = {id(R): S.hmm[R["step"], R["col"]] for R in (A, B)}
    df = pd.DataFrame(dict(group_id=S.code[A["step"]], uid=S.u[A["step"]], stratum_id=A["sid"], chosen=A["chosen"]))
    w = s["w"].to_numpy(float)[A["step"]]
    st0, seg, hit = _starts(B["sid"]), B["sid"], B["chosen"] == 1
    test = s.iloc[B["order"]]
    kind_of = {u: f"{r['group_id']}|{'pm' if r['group'] > 0.5 else 'pb'}" for u, r in S.trips.iterrows()}
    known = {kind_of[u] for u in S.train}
    animals = {S.trips.at[u, "group_id"] for u in S.train}
    info = pd.DataFrame(dict(stratum_id=test["ctx"].to_numpy(), uid=test["uid"].to_numpy(), group=test["group_id"].astype(str).to_numpy(),
                             trip_year=test["trip_year"].to_numpy(), same_type=[kind_of[u] in known for u in test["uid"]],
                             any_other=[str(g) in animals for g in test["group_id"]]))
    print(f"{split} fold {k}: {len(A['order'])} training steps with copies, {len(B['order'])} test steps of {len(S.held)} trips", flush=True)

    def score(u, name):
        return info.assign(model=name, logp=_logp(u, st0, seg)[hit])

    for name, spec in models_of(cfg, split, group).items():
        p = os.path.join(od, name)
        if os.path.exists(p + ".parquet"):
            parts.append(pd.read_parquet(p + ".parquet"))
            continue
        st, l2 = {}, float(cfg.get("l2", 1e-3))
        X, names = columns(S, A, spec["terms"], st)
        style = bool(spec.get("style"))
        V = z_move(S, A, st) if style else np.zeros((len(X), 0))
        if X.shape[1]:
            r = fit(df, X, V, ["style"] * V.shape[1], l2, style, offset=off[id(A)], weight=w)
        else:
            r = dict(beta=np.zeros(0), converged=True)
        del X, V
        Xt = columns(S, B, spec["terms"], st)[0]
        u = off[id(B)] + Xt @ r["beta"]
        if not style:
            o = score(u, name)
        else:
            b = {str(S.kinds[a]): v for a, v in r["b"].items()}
            Vt, zero, code = z_move(S, B, st), np.zeros(3), S.kind[B["step"]]
            o = [score(u, f"{name}_typical"), score(u + (Vt * np.stack([b.get(a, zero) for a in code])).sum(1), f"{name}_own")]
            don = donors(S, b, kind_of, int(cfg.get("n_swaps", 20)), int(cfg.get("seed", 0)) + 2)
            uid, n, acc = s["uid"].to_numpy()[B["step"]], int(cfg.get("n_swaps", 20)), []
            for i in range(n):                                    # the i-th exchange partner of every trip at once
                q = {t: b[d[i % len(d)]] for t, d in don.items() if d}
                acc.append(_logp(u + (Vt * np.stack([q.get(t, zero) for t in uid])).sum(1), st0, seg)[hit])
            sw = info.assign(model=f"{name}_swapped", logp=np.mean(acc, 0))
            o = pd.concat([*o, sw[sw["uid"].map(lambda t: bool(don.get(t)))]], ignore_index=True)
        o["fold"], o["converged"] = k, bool(r["converged"])
        with open(p + ".json", "w") as f:
            json.dump(dict(names=names, beta=r["beta"].tolist(), scale=st, terms=spec["terms"], style={a: v.tolist() for a, v in b.items()} if style else {},
                           spread=dict(animal=np.sqrt(r["tau2"][0]).tolist(), trip=np.sqrt(r["tau2"][1]).tolist()) if style else None,
                           test_uids=S.held, converged=bool(r["converged"])), f)
        o.to_parquet(p + ".tmp", index=False)
        os.replace(p + ".tmp", p + ".parquet")
        parts.append(o)
        print("; ".join(f"{a} {v:.4f}" for a, v in o.groupby("model")["logp"].mean().items()), flush=True)
    pd.concat(parts, ignore_index=True).to_parquet(done, index=False)


def z_move(S, R, st):
    return (S.m[R["step"], R["col"]] - np.array(st["move"][0])) / np.array(st["move"][1])


def donors(S, b, kind_of, n, seed):
    """Per held-out trip whose animal has a personal part: other animals on the same trip type, tracked in the same year if at
    least three are."""
    rng, T, out = np.random.default_rng(seed), S.trips, {}
    tr = T.loc[S.train]
    for u in S.held:
        if kind_of[u] not in b:
            continue
        c = tr[(tr["group"] == T.at[u, "group"]) & (tr["group_id"] != T.at[u, "group_id"])]
        y = c[c["trip_year"] == T.at[u, "trip_year"]]
        c = y if y["group_id"].nunique() >= 3 else c
        k = [a for a in dict.fromkeys(kind_of[v] for v in c.index[rng.permutation(len(c))]) if a in b]
        out[u] = k[:n]
    return out


# ---------------------------------------------------------------- simulated trips

@torch.no_grad()
def simulate(cfg, model, split):
    """Held-out trips from their first position, with the full reward: the HMM's state probabilities are updated by the
    simulated steps, not by the observed ones."""
    od = os.path.join(cfg["out_dir"], "simulated")
    done = os.path.join(od, f"{model}_{split}.parquet")
    if os.path.exists(done):
        print(f"exists: {done}")
        return
    os.makedirs(od, exist_ok=True)
    c, n, parts = cfg["simulate"], int(cfg["simulate"]["n"]), []
    for k in range(int(cfg["splits"][split]["folds"])):
        p = os.path.join(fold_dir(cfg, split, k, "main"), model + ".json")
        if not os.path.exists(p):
            raise SystemExit(f"STOP: {p} not found; the fold is not finished")
        with open(p) as f:
            z = json.load(f)
        S = Steps(cfg, split, k)
        S.routes()
        D, s, st, g = S.D, S.s, z["scale"], S.D.g
        beta = dict(zip(z["names"], z["beta"]))
        h = np.load(os.path.join(cfg["out_dir"], "fits", f"hmm_{split}", f"fold{k}.npz"))
        par = [dict(zip(("gamma_shape", "gamma_scale", "vm_kappa", "vm_mu"), v)) for v in h["params"]]
        G, prior = h["trans"], pd.DataFrame(np.exp(h["log_prior"]), index=h["ctx"])
        pos = np.full(g.ny * g.nx, -1)
        pos[D.w] = np.arange(len(D.w))
        rng = np.random.default_rng(int(cfg.get("seed", 0)) + k)
        mm, ms = (np.array(v) for v in st["move"])
        w0 = np.array([beta[f"move:{q}"] for q in MOVE])
        w1 = np.array([beta[f"move:{q}:prev"] for q in MOVE])
        wt = np.array([beta.get(f"type:move:{q}", 0.0) for q in MOVE])
        keep = [i for i, q in enumerate(z["names"]) if not q.startswith(("move:", "type:move:", "sky:"))]
        bmap, W = np.array(z["beta"])[keep], len(D.w)
        o = s[(s["rep"] == 0) & s["uid"].isin(z["test_uids"])].sort_values(["uid", "time_start"])
        for uid, t in o.groupby("uid"):
            run = (t["time_start"] != t["time"].shift()).cumsum()
            t = t[run == run.value_counts().sort_index().idxmax()]           # longest unbroken stretch of the trip
            if len(t) < int(c["min_steps"]):
                continue
            idx, L = t.index.to_numpy(), len(t)
            R = dict(step=np.repeat(idx, W), cell=np.tile(np.arange(W), L))
            X, nn = columns(S, R, z["terms"], st, maps_only=True)
            assert nn == [z["names"][i] for i in keep]
            r = (X @ bmap).reshape(L, W)
            wm = w0 + (S.pm[idx[0]] - 0.5) * wt + np.array(z["style"].get(S.kind[idx[0]], [0.0] * 3))
            la, lo, hd, sp = (np.full(n, float(t[q].iloc[0])) for q in ("lat", "lon", "heading", "sl_prev"))
            pi = np.tile(prior.loc[t["ctx"].iloc[0]].to_numpy(), (n, 1))
            path = [(la, lo)]
            for q in range(L):
                x, lk, m = (v.cpu().numpy() for v in kernel(g, la, lo, hd, par))
                ok, lk = x >= 0, lk.astype(np.float64)
                zz = (m - mm) / ms
                lp = (np.log(sp) - st["prev"][0][0]) / st["prev"][1][0]
                u = np.logaddexp.reduce(lk + np.log(np.clip(pi, 1e-12, None))[:, None], axis=-1) + zz @ wm + (zz @ w1) * lp[:, None]
                u = np.where(ok, u + r[q][np.clip(pos[np.clip(x, 0, None)], 0, None)], -np.inf)
                stay = ~ok.any(1)
                u[stay] = 0
                j = (u + rng.gumbel(size=u.shape)).argmax(1)
                e = lk[np.arange(n), j]
                e = np.exp(e - e.max(1, keepdims=True))
                post = np.where(stay[:, None], pi, pi * e)
                pi = (post / np.maximum(post.sum(1, keepdims=True), 1e-300)) @ G
                r1 = np.floor((g.lat_max - la) / g.res) + g.off[j, 0] + rng.random(n)
                c1 = np.floor((lo - g.lon_min) / g.res) + g.off[j, 1] + rng.random(n)
                la1 = np.where(stay, la, g.lat_max - r1 * g.res)
                lo1 = np.where(stay, lo, g.lon_min + c1 * g.res)
                a1, a2, dl = np.radians(la), np.radians(la1), np.radians(lo1 - lo)
                hd = np.where(stay, hd, np.arctan2(np.sin(dl) * np.cos(a2), np.cos(a1) * np.sin(a2) - np.sin(a1) * np.cos(a2) * np.cos(dl)))
                sp = np.maximum(rc.km(la, lo, la1, lo1), 1.0)
                la, lo = la1, lo1
                path.append((la, lo))
            day = np.r_[t["trip_day"], t["trip_day"].iloc[-1] + float(cfg["step_h"]) / 24]
            home = (t["home_lat"].iloc[0], t["home_lon"].iloc[0])
            near = S.route["route_own"][D.uidx[uid]]
            for who, y, v in (("simulated", np.stack([q[0] for q in path], 1), np.stack([q[1] for q in path], 1)),
                              ("observed", np.r_[t["lat"], t["lat2"].iloc[-1]][None], np.r_[t["lon"], t["lon2"].iloc[-1]][None])):
                cl = g.cell(y, v)
                grp = {a: b for d in rc.track_stats(y, v, day, home, cl) for a, b in d.items()}
                if near.any():
                    wc = np.where(cl >= 0, pos[np.clip(cl, 0, None)], -1)
                    km = np.where(wc >= 0, np.expm1(near[np.clip(wc, 0, None)]), np.nan)
                    grp["km_to_own_route"] = np.nanmean(km, 1)
                for a, b in grp.items():
                    parts.append(pd.DataFrame(dict(source=who, uid=uid, fold=k, statistic=a, value=np.asarray(b, np.float32))))
        print(f"{model} {split} fold {k}: simulated", flush=True)
    if not parts:
        raise SystemExit("STOP: no trip with enough unbroken steps")
    pd.concat(parts, ignore_index=True).to_parquet(done, index=False, compression="zstd")


# ---------------------------------------------------------------- report

def read_scores(cfg, split, group):
    fs = [os.path.join(fold_dir(cfg, split, k, group), "scores.parquet") for k in range(int(cfg["splits"][split]["folds"]))]
    have = [f for f in fs if os.path.exists(f)]
    if len(have) < len(fs):
        print(f"WARNING: {split}: {len(have)} of {len(fs)} folds present")
    return pd.concat([pd.read_parquet(f) for f in have], ignore_index=True) if have else None


def compare(d, a, b, split, cfg, sub="all"):
    have, bs = set(d["model"]), cfg.get("bootstrap") or {}
    if a not in have or b not in have or not len(d):
        return None
    if split == "year":
        d = d.assign(group=d["trip_year"].astype(str))            # years are the held-out units
    g = grouped_bootstrap_gain(d, a, b, int(bs.get("n", 2000)), int(bs.get("seed", 0)))
    return dict(split=split, trips=sub, model=a, reference=b, gain=g["gain"], low=g["ci95"][0], high=g["ci95"][1],
                units=g["n_groups"], steps=g["n_strata"])


def summary(cfg):
    out, least = [], float(cfg.get("min_gain", 0.001))
    conv, co = {}, []
    for split in cfg["splits"]:
        d = read_scores(cfg, split, "main")
        if d is None:
            continue
        conv[split] = sorted(d.loc[~d["converged"].astype(bool), "model"].unique())
        for a, b, sub in cfg["comparisons"][split]:
            out.append(compare(d if sub == "all" else d[d[sub]], a, b, split, cfg, sub))
        for f in glob.glob(os.path.join(cfg["out_dir"], "layers", split, "fold*", "*.json")):
            with open(f) as h:
                z = json.load(h)
            co.append(pd.DataFrame(dict(split=split, model=os.path.basename(f)[:-5], term=z["names"], beta=z["beta"])))
    out = [o for o in out if o]
    if not out:
        raise SystemExit("STOP: no scores yet")
    t = pd.DataFrame(out)
    t.to_csv(os.path.join(cfg["out_dir"], "personal_gains.csv"), index=False, float_format="%.5f")
    print(t.round(4).to_string(index=False))
    pd.concat(co).groupby(["split", "model", "term"])["beta"].agg(["mean", "min", "max"]).reset_index().to_csv(
        os.path.join(cfg["out_dir"], "coefficients_by_fold.csv"), index=False, float_format="%.5f")

    def win(split, a, b, floor=0.0, sub="all"):
        q = t[(t["split"] == split) & (t["model"] == a) & (t["reference"] == b) & (t["trips"] == sub)]
        return None if q.empty else bool(q["low"].iloc[0] > 0 and q["gain"].iloc[0] >= floor)

    def both(*v):
        return None if None in v else all(v)

    v = dict(
        core_beats_hmm={s: win(s, "core", "hmm", least) for s in cfg["splits"]},
        trip_types_differ={s: win(s, "core", "shared", least) for s in cfg["splits"]},
        own_route=both(win("repeat", "route_own", "core", least), win("repeat", "route_own", "route_other")),
        own_style=both(win("repeat", "style_own", "style_typical", least, "same_type"), win("repeat", "style_own", "style_swapped", 0, "same_type")),
        own_style_beyond_route=both(win("repeat", "personal_own", "personal_typical", least, "same_type"),
                                    win("repeat", "personal_own", "personal_swapped", 0, "same_type")),
        personal_beats_core=win("repeat", "personal_own", "core", least))
    for m in ("temperature", "ocean"):
        v[m] = {s: both(win(s, m, "core", least), win(s, m, f"{m}_wrong_year")) for s in cfg["splits"]}
    v["ocean_beyond_personal"] = both(win("repeat", "personal_ocean_own", "personal_own", least),
                                      win("repeat", "personal_ocean_own", "personal_ocean_wrong_year_own"))
    v["not_converged"] = conv
    v["simulated"] = simulated(cfg)
    ocean = v["ocean"].values()
    v["reward_for_known_animals"] = ["hmm", "core", *(["own route"] if v["own_route"] else []),
                                     *(["own style"] if v["own_style_beyond_route"] else []),
                                     *(["ocean"] if v["ocean_beyond_personal"] else [])]
    v["reward_for_new_animals"] = ["hmm", "core", *(["ocean"] if all(x is True for x in ocean) else [])]
    print(json.dumps(v, indent=1))
    if any(conv.values()):
        print("WARNING: some fits did not converge; see not_converged before using their numbers")
    write_json(cfg, "personal_summary.json", v)


def movement_states(cfg):
    """Held-out score of the HMM alone with other numbers of states, against the number used for the rewards. The number is
    chosen with the rule of the terrestrial studies (``map_swirl.choose_k``): from low to high, a larger one only when it beats the
    chosen one on held-out animals."""
    from .map_swirl import choose_k
    used, out, split, bs = int(cfg["hmm"]["states"]), [], "animal", cfg.get("bootstrap") or {}
    fs = {int(os.path.basename(p)[1:]): os.path.join(p, "fits", f"hmm_{split}")
          for p in glob.glob(os.path.join(cfg["out_dir"], "hmm_states", "k*"))}
    fs[used] = os.path.join(cfg["out_dir"], "fits", f"hmm_{split}")
    d = {k: pd.read_parquet(os.path.join(f, "scores.parquet")) for k, f in sorted(fs.items()) if os.path.exists(os.path.join(f, "scores.parquet"))}
    if used not in d or len(d) < 2:
        raise SystemExit("STOP: fewer than two numbers of states are finished")
    a = pd.concat([x.assign(model=f"k{k}", stratum_id=x["ctx"], group=x["group_id"].astype(str)) for k, x in d.items()])
    before = None
    for k in d:
        z = [np.load(f) for f in sorted(glob.glob(os.path.join(fs[k], "fold*.npz")))]
        r = dict(states=k, logp=d[k]["logp"].mean(), folds_converged=sum(bool(q["converged"]) for q in z if "converged" in q.files), folds=len(z),
                 rarest_state_share=float(np.median([np.exp(q["log_prior"]).mean(0).min() for q in z])))
        for name, ref in (("used", used), ("previous", before)):
            g = compare(a, f"k{k}", f"k{ref}", split, cfg) if ref is not None and ref != k else {}
            r.update({f"{c}_over_{name}": g.get(c) for c in ("gain", "low", "high")})
        out.append(r)
        before = k
    t = pd.DataFrame(out)
    t.to_csv(os.path.join(cfg["out_dir"], "hmm_states.csv"), index=False, float_format="%.5f")
    print(t.round(4).to_string(index=False))
    c = choose_k(lambda x, y: grouped_bootstrap_gain(a, f"k{x}", f"k{y}", int(bs.get("n", 2000)), int(bs.get("seed", 0))), list(d))
    v = dict(used=used, tested=[int(k) for k in d], best_score=int(t.loc[t["logp"].idxmax(), "states"]), **c,
             repeat_plan_with=c["chosen_k"] if c["chosen_k"] > used else None,
             not_all_folds_converged=t.loc[t["folds_converged"] < t["folds"], "states"].astype(int).tolist())
    print(json.dumps(v, indent=1))
    write_json(cfg, "hmm_states.json", v)


def with_states(cfg, k):
    """The config of the same work on top of an HMM with k states."""
    base = int((cfg.get("hmm") or {}).get("states", 3))
    if k is None or int(k) == base:
        return cfg
    c = dict(cfg, steps_parquet=rc.steps_path(cfg), out_dir=os.path.join(cfg["out_dir"], "hmm_states", f"k{k}"))
    c["hmm"] = {**(cfg.get("hmm") or {}), "states": int(k), **(cfg.get("hmm_states") or {})}
    return c


def by_states(cfg):
    """Every comparison of ``summary`` on every number of states, and whether its gain changes with that number."""
    base, least = int(cfg["hmm"]["states"]), float(cfg.get("min_gain", 0.001))
    levels = [base, *sorted({int(k) for k in cfg.get("reward_states") or []} - {base})]
    out, sim = [], []
    for k in levels:
        p = os.path.join(with_states(cfg, k)["out_dir"], "personal_simulated.csv")
        if os.path.exists(p):
            sim.append(pd.read_csv(p).assign(states=k))
        else:
            print(f"WARNING: {k} states: no simulated trips (summary --states {k})")
    for split in cfg["splits"]:
        d = {}
        for k in levels:
            x = read_scores(with_states(cfg, k), split, "main")
            if x is not None and x["fold"].nunique() == int(cfg["splits"][split]["folds"]):
                d[k] = x
            else:
                print(f"WARNING: {split}, {k} states: not finished; left out")
        for a, b, sub in cfg["comparisons"][split] if d else []:
            r = {}
            for k, x in d.items():
                x = x if sub == "all" else x[x[sub]]
                g = compare(x, a, b, split, cfg, sub)
                if g is None:
                    continue
                q = x[x["model"].isin([a, b])]
                ok = bool(q["converged"].all())
                w = q.pivot_table(index="stratum_id", columns="model", values="logp")
                one = q[q["model"] == a]
                r[k] = one.assign(model=f"k{k}", logp=one["stratum_id"].map(w[a] - w[b])).dropna(subset=["logp"])
                e = dict(g, states=k, holds=bool(g["low"] > 0 and g["gain"] >= least), converged=ok)
                if base in r and k != base:                       # paired: the same steps on both levels
                    c = compare(pd.concat([r[k], r[base]]), f"k{k}", f"k{base}", split, cfg)
                    e.update(change=c["gain"], change_low=c["low"], change_high=c["high"])
                out.append(e)
        if base in d:                                             # the whole model, not a gain: does it still pay to divide movement finer?
            for a in ("hmm", "core", "ocean", "personal_own"):
                for k in d:
                    x = pd.concat([d[j][d[j]["model"] == a].assign(model=f"k{j}") for j in {k, base}])
                    c = compare(x, f"k{k}", f"k{base}", split, cfg) if k != base else None
                    if c:
                        out.append(dict(c, model=f"{a}, {k} states", reference=f"{a}, {base} states", states=k, whole_model=True))
    if not out:
        raise SystemExit("STOP: no level is finished")
    t = pd.DataFrame(out)
    t["whole_model"] = t["whole_model"].eq(True) if "whole_model" in t else False
    t.to_csv(os.path.join(cfg["out_dir"], "gains_by_states.csv"), index=False, float_format="%.5f")
    v = {}
    for (split, sub, a, b), g in t[~t["whole_model"]].groupby(["split", "trips", "model", "reference"], sort=False):
        h = {int(k): bool(x) for k, x in zip(g["states"], g["holds"])}
        kind = "not all levels finished" if len(h) < len(levels) else "every level" if all(h.values()) else "no level" if not any(h.values()) else "some levels"
        lo, hi = (g[c] if c in g else pd.Series(dtype=float) for c in ("change_low", "change_high"))
        v[f"{split}, {sub}: {a} over {b}"] = dict(holds_on=kind, levels=h, gain={int(k): round(float(x), 5) for k, x in zip(g["states"], g["gain"])},
                                                  gain_changes=[int(k) for k, a_, b_ in zip(g["states"], lo, hi) if a_ > 0 or b_ < 0])
    if sim:
        x = pd.concat(sim, ignore_index=True)
        x.to_csv(os.path.join(cfg["out_dir"], "simulated_by_states.csv"), index=False, float_format="%.4f")
        print(x.pivot_table(index=["run", "statistic"], columns="states", values="distance").round(3).to_string())
    print(t[["split", "trips", "model", "reference", "states", "gain", "low", "high"]].round(4).to_string(index=False))
    print(json.dumps({k: x["holds_on"] for k, x in v.items()}, indent=1))
    write_json(cfg, "rewards_by_states.json", dict(base=base, levels=levels, results=v,
                                                   reading="levels are views of the same steps; 'some levels' means that the result depends on the view"))


def simulated(cfg):
    from scipy.stats import wasserstein_distance
    out, res = [], {}
    for f in sorted(glob.glob(os.path.join(cfg["out_dir"], "simulated", "*.parquet"))):
        d, name, r = pd.read_parquet(f), os.path.basename(f)[:-8], {}
        for q, g in d.dropna().groupby("statistic"):
            a, b = (g.loc[g["source"] == x, "value"].to_numpy(float) for x in ("simulated", "observed"))
            if len(a) and len(b):
                r[q] = wasserstein_distance(a, b) / max(b.std(), 1e-9)
                out.append(dict(run=name, statistic=q, distance=r[q], simulated_median=np.median(a), observed_median=np.median(b)))
        r["place"] = (r["latitude"] + r["longitude"]) / 2
        out.append(dict(run=name, statistic="place", distance=r["place"]))
        ok = [q for q in STATS if r.get(q, np.inf) <= float(cfg["simulate"].get("max_distance", 0.25))]
        res[name] = dict(matched=ok, passes=len(ok) >= int(cfg["simulate"].get("min_matched", 3)))
    if out:
        pd.DataFrame(out).to_csv(os.path.join(cfg["out_dir"], "personal_simulated.csv"), index=False, float_format="%.4f")
    return res


def summary_cues(cfg):
    """A cue counts when it beats the model without it AND the same cue taken from a wrong place or date."""
    c, out, v = cfg["cues"], [], {}
    for split in c["splits"]:
        d = read_scores(cfg, split, "cues")
        if d is None:
            continue
        for cue, ctl in (("magnetic", [f"magnetic_{x}" for x in c["rotations"]]), ("sky", [f"sky_{k + 1}" for k in range(int(c["shifts"]))])):
            q = d[d["model"].isin(ctl)]
            if q.empty:
                continue
            m = q.groupby("stratum_id")["logp"].mean()
            one = d[d["model"] == f"{cue}_0"]
            e = pd.concat([d[d["model"].isin(["base", f"{cue}_0"])], one.assign(model="control", logp=one["stratum_id"].map(m))])
            a = compare(e, f"{cue}_0", "base", split, cfg)
            b = compare(e, f"{cue}_0", "control", split, cfg)
            means, own = q.groupby("model")["logp"].mean(), one["logp"].mean()
            out += [a, dict(b, reference=f"mean of {len(means)} controls")]
            v[f"{cue}_{split}"] = dict(beats_model_without=bool(a["low"] > 0 and a["gain"] >= float(cfg.get("min_gain", 0.001))),
                                       beats_controls=bool(b["low"] > 0), controls_at_least_as_good=int((means >= own).sum()),
                                       controls=len(means), converged=bool(d.loc[d["model"].str.startswith(cue), "converged"].all()))
    if not out:
        raise SystemExit("STOP: no cue scores yet")
    t = pd.DataFrame(out)
    t.to_csv(os.path.join(cfg["out_dir"], "cue_gains.csv"), index=False, float_format="%.5f")
    for cue in ("magnetic", "sky"):
        r = [x for k, x in v.items() if k.startswith(cue)]
        v[f"{cue}_enters_reward"] = bool(r) and all(x["beats_model_without"] and x["beats_controls"] and not x["controls_at_least_as_good"] for x in r)
    print(t.round(4).to_string(index=False))
    print(json.dumps(v, indent=1))
    write_json(cfg, "cue_summary.json", v)


def write_json(cfg, name, v):
    p = os.path.join(cfg["out_dir"], name)
    with open(p + ".tmp", "w") as f:
        json.dump(dict(verdict=v, min_gain=cfg.get("min_gain"), created=now_utc(), code_versions=code_versions()), f, indent=1)
    os.replace(p + ".tmp", p)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["folds", "hmm", "states", "fold", "simulate", "summary", "by_states"])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--split", default="repeat")
    ap.add_argument("--fold", type=int, help="fold: default 0; hmm: only this one")
    ap.add_argument("--group", choices=["main", "cues"], default="main")
    ap.add_argument("--model", default="personal")
    ap.add_argument("--states", type=int, help="on top of an HMM with this number of states")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    if os.environ.get("OMP_NUM_THREADS"):
        torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    for sp in cfg["splits"].values():
        sp["folds_csv"] = cfg["folds_csv"]
    if a.stage == "folds":
        make_folds(cfg)
    elif a.stage == "hmm":
        rc.hmm(with_states(cfg, a.states), a.split, a.fold)
    elif a.stage == "states":
        movement_states(cfg)
    elif a.stage == "by_states":
        by_states(cfg)
    elif a.stage == "fold":
        run_fold(with_states(cfg, a.states), a.split, a.fold or 0, a.group)
    elif a.stage == "simulate":
        simulate(with_states(cfg, a.states), a.model, a.split)
    else:
        (summary if a.group == "main" else summary_cues)(with_states(cfg, a.states))


if __name__ == "__main__":
    main()
