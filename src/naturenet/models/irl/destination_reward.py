"""
Where do animals head? One-step rewards, a seasonal destination, planning ahead and hidden modes on the same steps and map cells.

    python -m naturenet.models.irl.destination_reward fit      -y destination.yaml --states 4 --split animal --fold 0 [--model swirl]
    python -m naturenet.models.irl.destination_reward simulate -y destination.yaml --states 4 --split animal --fold 0
    python -m naturenet.models.irl.destination_reward summary  -y destination.yaml [--suffix _refined]
    python -m naturenet.models.irl.destination_reward refine   -y destination.yaml --states 4 --split animal --fold 0 [--model hiql]
    python -m naturenet.models.irl.destination_reward views    -y destination.yaml --states 3 --split animal --fold 0
    python -m naturenet.models.irl.destination_reward views_summary -y destination.yaml

Every model starts from the movement states (HMM with K states, layered_reward hmm) of the same fold and has to add to them:

  one reward     P(cell) ~ sum_z p(z | past) K_z(cell) . exp( m . a + r(cell, day) + g V(cell, day) )
  modes: own     P(cell) = sum_z p(z | past) K_z(cell) exp( m . a_z + r_z + g V_z + Q_z(place and season, direction) ) / norm_z
                 With all weights at zero this is the movement-state model again.

  terms          homing, seafloor   as in layered_reward, for the day of the trip in bins of one step
                 range              log share of the training animals ever in this area (no timing)
                 destination        log share of the training animals in this area on this day of their trip
                 route_own / _other log km to the animal's other training trips / to those of similar animals (split repeat)
                 place_own / _other log km to where it was / they were on the same day of the same type of trip (split repeat)
                 depart:heading, depart:coast   shared course or coast of the first days (departure)
                 depart:coast@<colonies>        the same for some colonies, added to depart:coast (departure)
                 deadline:date, deadline:length days late for the usual return if it goes home from here (trip_goals)
                 start_own / _other, goal_own / _other   first days and farthest point of earlier trips (departure; split repeat)
  gammas         planning. V is the value of a cell for the moves after this one. It is solved backwards through the days of the trip,
                 so the animal knows how homing and destination change with the season:
                     V(day) = log sum_s' K(s' | s) exp( r(s', day + 1) + g V(s', day + 1) )
                 (K: movement states without a heading). The discount g is chosen on the training steps.
                 deadline terms can stand beside a plan: they have a map per trip, so they act on the step and are not planned with.
  modes: own     map-based SWIRL: every movement state has its own reward (and plan), and the change of state depends on trip type
                 and day. A penalty keeps the modes together unless the steps say otherwise.
  actions: true  HIQL-style: no map at all, but free action values per mode for 8 directions and staying, by place (block) and season.
                 It is not the published HIQL code: the movement states are the reference policy here, so that it is scored on the
                 same cells as the others. It can only know places that training animals visited. With ``terms`` the action values
                 are added to the reward of the terms and show what those leave unexplained. ``block_deg`` in a model overrides the
                 size of its places; 360 = no places, one table of directions per mode, trip type and season (a compass).

Destination and range never use the animal itself: training animals are scored with maps of the other training animals
(``cross_fit`` groups), new animals with maps of all training animals. A known animal's own trips are not in its map either.

Simulated trips start at the first observed position and run without looking at the track again. They are compared with the seal's
position after ``days``: energy score in km (distance of the simulated positions to the seal, less half their distance to each other;
smaller is better and a wide cloud is not rewarded) and the error in latitude. ``crowd_map`` = positions drawn from the destination map
of the day, without any movement model: a model that does not beat it knows nothing beyond the season.
``north_km`` in the scores is the northward move expected at the observed position. When it is right there but simulated trips drift,
the error builds up along the way and does not come from single steps.

Every finished model is a file, so an interrupted job continues where it stopped.

forward  settings of the move between cells (all off by default: the runs of plans 09a and 09a2):
         map_density: true            destination and range as share per area; a share per cell counts the cell area a second
                                      time (the kernel has it already), and 1 degree cells shrink to the north
         landing: kernel              simulated seals land where their movement state goes inside the chosen cell
                                      (landing_points^2 points), not anywhere in it, so the heading of the next step is kept
         lookahead_headings: 8        the look-ahead of the planning models moves between cells entered with a heading
         directions: true_bearing     hiql: directions from the true position, staying = cell centre within stay_km
extends  other.yaml (or a list, read in order): its settings, overridden by this file (one run differing from another in a few
         settings). A missing file in a list is a STOP.
cells    {name: npz}: cell files added to those of the reward yaml, for the views. Steps are still limited to the scenes of
         the reward yaml's files (its ``require``), so fits copied from runs without these files stay comparable.
views    environment views (cell_views): ``view:<name>`` in the terms of a model adds that description of the ocean at the
         cells it can move to, from the scene of the step's own date (value in the cell, mean along the path, fronts and the
         gradient along the move, memory of what it had, the same from the wrong year). They are one-step terms: a planning
         model plans with its maps and adds the view to the step. Simulated seals see the scenes of the trip's own dates.
views_read  after fit (stage views per fold, then views_summary), the views read together rather than ranked:
             models: [<fitted models>]        named: ocean        # the view whose variables name what a reward prefers
             stands: {<model>: [<reference>, <wrong-year twin>]}  # gains of summary that must hold before reading a model
             what: {<model>: "what it stands for"}                 n_shifts: 20
           prefers    within each choice, correlation of the view part of the reward with every named variable, by mode
                      (steps the model puts in that mode), with an interval over animals
           explained  share of that reward the named variables account for (low = it sees what they do not name, or noise)
           agree      do two view models prefer the same cells of the same choice (reward of the views, averaged over modes)?
           modes      do two models with their own modes put the same steps in the same mode? Modes belong to the same
                      movement states, so labels match; adjusted = 0 as after shifting one in time within the animal, 1 always
           weights    the view weights per mode and fold, and how often they keep their sign
         A view that does not stand is not shown to be wrong: these steps, in this form of reward, do not show what it adds.
reuse    {dir, models}, or a list of them: fits copied from earlier runs where the forward settings change nothing (they are
         simulated again).
models   ``states: [3, 4]`` in a model limits it to these numbers of movement states.
use_models  [names]: only these of ``models``, for a run that ``extends`` another one with more models.
compare_with  {label: {dir, suffix}}: summary sets the tables of those runs beside these ones (forward_check_*_<label>.csv).

refine   continues fits that did not converge (``refine.models``) and tries more discounts (``refine.gammas``) for the planning
         models, after ``fit``. A model with its own modes starts from its ``start`` model as it is then, so it follows a new discount
         of planning_destination; with the same discount it continues where it stopped. Long fits save their state every
         ``refine.save_every`` iterations and go on from there after an interruption. The first fits are kept in ``first/``, what changed
         in ``refined/<model>.json``. ``simulate`` then redoes only the models whose fit is newer than their simulated trips.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.optimize import minimize
from scipy.special import gammaln, i0e, logsumexp

from naturenet.models.ssf.layered_choice import partners
from naturenet.models.ssf.run_choice_benchmark import grouped_bootstrap_gain
from naturenet.telemetry.provenance import code_versions, now_utc

from . import cell_views as cv
from . import departure as dp
from . import layered_reward as lr
from . import run_cell_reward as rc
from . import trip_goals as tg
from .cell_reward import R_KM, kernel

PERSONAL = ("route_own", "route_other", "place_own", "place_other") + dp.OWN + tg.TERMS
NEG = -1e9


def model_dir(cfg, k, split, fold):
    return os.path.join(cfg["destination"]["out_dir"], f"k{k}", split, f"fold{fold}")


def km_t(la, lo, La, Lo):
    return rc.km(la[:, None], lo[:, None], La[None], Lo[None]).astype(np.float32)


# ---------------------------------------------------------------- geometry of a move (``forward``)

def bearing(la, lo, La, Lo):
    """km and bearing (rad, clockwise from north, as the headings) from (la, lo) to (La, Lo); numpy, broadcast."""
    a1, a2, dl = np.radians(la), np.radians(La), np.radians(np.asarray(Lo) - lo)
    h = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin(dl / 2) ** 2
    d = 2 * R_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    return d, np.arctan2(np.sin(dl) * np.cos(a2), np.cos(a1) * np.sin(a2) - np.sin(a1) * np.cos(a2) * np.cos(dl))


def centres(g, cell):
    r, c = np.divmod(np.asarray(cell), g.nx)
    return g.lat_max - (r + .5) * g.res, g.lon_min + (c + .5) * g.res


def head_index(b, H):
    return np.rint(np.mod(b, 2 * np.pi) / (2 * np.pi / H)).astype(int) % H


def arrival(g, la, lo, hd, cell, H):
    """(n, C) heading (one of H) on arrival in the candidate cells (ids, -1 = not usable), from the true position to the cell
    centre; a move inside the own cell keeps the heading so far."""
    cell = np.asarray(cell)
    _, b = bearing(la[:, None], lo[:, None], *centres(g, np.clip(cell, 0, None)))
    keep = head_index(np.where(np.isfinite(hd), hd, 0.0), H)
    return np.where(cell == g.cell(la, lo)[:, None], keep[:, None], head_index(b, H))


def true_sectors(g, la, lo, cell, stay_km):
    """0 = stay (cell centre closer than stay_km), 1..8 = direction from the true position to the cell centre."""
    d, b = bearing(la[:, None], lo[:, None], *centres(g, np.clip(np.asarray(cell), 0, None)))
    return np.where(d < stay_km, 0, 1 + head_index(b, 8))


def land(g, la, lo, hd, cell, lw, params, q, rng):
    """Positions inside the chosen cells, drawn from the movement kernel on q x q points (as the kernel integrates them) and
    spread inside their part of the cell; lw (n, K): log weights of the movement states."""
    La, Lo = centres(g, cell)
    u = (np.arange(q) + .5) / q - .5
    uy, ux = (v.ravel() for v in np.meshgrid(u, u, indexing="ij"))
    la2, lo2 = La[:, None] + uy * g.res, Lo[:, None] + ux * g.res
    d, b = bearing(la[:, None], lo[:, None], la2, lo2)
    d, has, turn = np.maximum(d, 1.0), np.isfinite(hd)[:, None], b - np.nan_to_num(hd)[:, None]
    lk = []
    for p in params:
        k, s, kap = float(p["gamma_shape"]), float(p["gamma_scale"]), float(p["vm_kappa"])
        lg = (k - 2) * np.log(d) - d / s - gammaln(k) - k * np.log(s)
        lv = np.where(has, kap * np.cos(turn - float(p.get("vm_mu", 0.0))) - kap - np.log(2 * np.pi * i0e(kap)), -np.log(2 * np.pi))
        lk.append(lg + lv)
    w = logsumexp(np.stack(lk, -1) + lw[:, None, :], axis=2)
    j = (w + rng.gumbel(size=w.shape)).argmax(1)
    i = np.arange(len(j))
    return la2[i, j] + (rng.random(len(j)) - .5) * g.res / q, lo2[i, j] + (rng.random(len(j)) - .5) * g.res / q


# ---------------------------------------------------------------- data

class Problem:
    """Steps, candidate cells and maps by (group, trip type, colony) and day bin for one split and fold."""

    def __init__(self, cfg, k, split, fold):
        self.cfg, self.c, self.k, self.split = cfg, cfg["destination"], k, split
        self.fw = self.c.get("forward") or {}
        self.H = int(self.fw.get("lookahead_headings", 0) or 0)
        base = lr.with_states(cfg, k)
        h = os.path.join(base["out_dir"], "fits", f"hmm_{split}", f"fold{fold}.npz")
        if not os.path.exists(h):
            raise SystemExit(f"STOP: no movement states: {h} (plans 08 and 08c)")
        h = np.load(h)
        self.par = [dict(zip(("gamma_shape", "gamma_scale", "vm_kappa", "vm_mu"), v)) for v in h["params"]]
        self.K, self.G = len(self.par), np.asarray(h["trans"], float)
        D = self.D = rc.Data(cfg)
        self.dev = D.dev
        D.prepare(self.par)
        s = self.s = D.s
        self.step = float(cfg["step_h"]) / 24
        self.tr, self.te = rc.splits(s, cfg["splits"][split], int(cfg.get("seed", 0)))[fold]
        if not len(self.te):
            raise SystemExit(f"STOP: fold {fold} of {split} has no test step")
        # usable cells first, the rest cut off
        o = torch.argsort((D.cand < 0).int(), dim=1, stable=True)
        C = int((D.cand >= 0).sum(1).max())
        o = o[:, :C]
        self.obs = (o == D.obs[:, None]).int().argmax(1)
        self.cand = D.cand.gather(1, o).long()
        self.logK = D.logK.gather(1, o[..., None].expand(-1, -1, self.K)).float()
        self.move = D.mraw.gather(1, o[..., None].expand(-1, -1, 3)).float()
        self.offcol = o.numpy()
        D.logK = D.mraw = D.cand = None
        self.lat, self.lon, self.W = D.g.lat[D.w], D.g.lon[D.w], len(D.w)
        self.prior = pd.DataFrame(h["log_prior"], index=h["ctx"])
        self.lprior = torch.as_tensor(self.prior.reindex(s["ctx"]).to_numpy(np.float32).copy())
        self.pm = (s["pm"].to_numpy(float) > 0.5).astype(int)
        self.bin = np.maximum(np.floor(s["trip_day"].to_numpy(float) / self.step).astype(int), 0)
        self.nb = int(self.bin.max()) + 2
        self.km = km_t(self.lat, self.lon, self.lat, self.lon)
        # forward.map_density: maps as log density (share per area) instead of log share per cell, which counts cell area twice
        a = np.log(np.cos(np.radians(self.lat)))
        self.adj = (a.mean() - a).astype(np.float32) if self.fw.get("map_density") else np.zeros(self.W, np.float32)
        self._groups()
        # scaling of movement terms and trip terms from training steps
        ok = self.cand[self.tr] >= 0
        m = self.move[self.tr][ok]
        lp = np.log(s["sl_prev"].to_numpy(float))
        self.sc = dict(m_mean=m.mean(0).tolist(), m_sd=m.std(0).clamp_min(1e-6).tolist(), lp=[float(lp[self.tr].mean()), float(lp[self.tr].std())])
        z = torch.as_tensor((lp - self.sc["lp"][0]) / self.sc["lp"][1], dtype=torch.float32)
        self.move = rc.move_terms(self.move, z[:, None], self.sc)
        self.lp_prev = z.numpy()
        t = s[rc.TRIP].to_numpy(float)
        self.tm, self.ts = t[self.tr].mean(0), rc.sd1(t[self.tr].std(0))
        self._maps, self._personal, self._P0, self._views = {}, {}, None, None

    def trip_terms(self, pm, day):
        """Standardised trip terms (type, day and day^2 by type) for arrays of type and day."""
        pm, day = np.broadcast_arrays(np.asarray(pm, float), np.asarray(day, float))
        pb = 1 - pm
        return (np.stack([pm, pb * day, pm * day, pb * day ** 2, pm * day ** 2], -1) - self.tm) / self.ts

    def _groups(self):
        """Map groups: cross-fit group (animals not in training: -1) x trip type x colony (rounded to 1 degree)."""
        s, n = self.s, int(self.c.get("cross_fit", 5))
        rng = np.random.default_rng(int(self.cfg.get("seed", 0)) + 3)
        an = np.unique(s["group_id"].astype(str).to_numpy()[self.tr])
        self.cf = dict(zip(rng.permutation(an), np.arange(len(an)) % n))
        g = s["group_id"].astype(str).map(self.cf).fillna(-1).astype(int).to_numpy()
        key = pd.DataFrame(dict(cf=g, pm=self.pm, hl=s["home_lat"].round(), ho=s["home_lon"].round()))
        self.gid = key.groupby(["cf", "pm", "hl", "ho"], sort=True).ngroup().to_numpy()
        a = key.assign(gid=self.gid, la=s["home_lat"], lo=s["home_lon"]).groupby("gid").agg(
            cf=("cf", "first"), pm=("pm", "first"), la=("la", "median"), lo=("lo", "median"))
        self.keys = a

    # ---- views of the environment (cell_views): per step, by the scene of its date
    def views(self):
        if self._views is None:
            self._views = cv.CellViews(self.c.get("views"), self.D.cells, self.D.g, self.s, self.tr, int(self.cfg.get("seed", 0)),
                                      step=self.step)
        return self._views

    def cand_full(self, idx):
        """Full-grid ids of the candidate cells of steps idx (-1 = not usable)."""
        c = self.cand[torch.as_tensor(np.asarray(idx))].numpy()
        return np.where(c >= 0, self.D.w[np.clip(c, 0, None)], -1)

    # ---- maps
    def density(self):
        """log share of the training animals in the area of every cell: by (cf, pm) -> (bins, W); 'range' without time."""
        if hasattr(self, "_dens"):
            return self._dens
        s, c = self.s, self.c
        tr = self.tr[s["rep"].to_numpy()[self.tr] == 0]
        end = self.cand[tr, self.obs[tr]].numpy()
        an = pd.factorize(s["group_id"].astype(str).to_numpy()[tr])
        cf = np.array([self.cf[x] for x in an[1]])
        S = np.exp(-0.5 * (self.km / float(c.get("smooth_km", 200))) ** 2)
        S /= S.sum(0, keepdims=True)
        w, u = int(c.get("window_steps", 2)), 0.05 / self.W
        self._dens, bins = {}, self.bin[tr]
        pmt = self.pm[tr]
        for pm in np.unique(self.pm):
            cnt = np.zeros((int(max(cf)) + 2, self.nb, self.W), np.float32)
            for a in np.unique(an[0][pmt == pm]):
                q = (an[0] == a) & (pmt == pm)
                x = np.zeros((self.nb, self.W), np.float32)
                np.add.at(x, (bins[q], end[q]), 1.0)
                r = np.zeros_like(x)
                for j in range(-w, w + 1):
                    i = np.arange(max(0, -j), min(self.nb, self.nb - j))
                    r[i] += (1 - abs(j) / (w + 1)) * x[i + j]
                n = r.sum(1, keepdims=True)
                cnt[cf[a] + 1] += r / np.maximum(n, 1.0)          # an animal is one vote per day bin
                if not hasattr(self, "_rng"):
                    self._rng = {}
                z = self._rng.setdefault(int(pm), np.zeros((int(max(cf)) + 2, self.W), np.float32))
                z[cf[a] + 1] += x.sum(0) / max(x.sum(), 1.0)
            tot, rt = cnt.sum(0), self._rng[int(pm)].sum(0)
            for g in range(-1, int(max(cf)) + 1):
                q, z = (tot, rt) if g < 0 else (tot - cnt[g + 1], rt - self._rng[int(pm)][g + 1])
                q, n = q @ S.T, q.sum(1, keepdims=True)
                rg = np.log(0.95 * (z @ S.T) / max(z.sum(), 1e-9) + u)
                # days with fewer than three animals: the map without time
                q = np.where(n >= 3, np.log(0.95 * q / np.maximum(n, 1e-9) + u), rg[None])
                self._dens[g, int(pm)] = ((q + self.adj).astype(np.float32), (rg + self.adj).astype(np.float32))
        return self._dens

    def maps(self, terms):
        """(groups, bins, W, F) features of the terms that depend on group and day only, and their names."""
        t = tuple(x for x in terms if x not in PERSONAL and not x.startswith("view:"))
        if t in self._maps:
            return self._maps[t]
        k, out, names = self.keys, [], []
        day = (np.arange(self.nb) + 0.5) * self.step
        for x in t:
            if x == "homing":
                h = rc.km(k["la"].to_numpy()[:, None], k["lo"].to_numpy()[:, None], self.lat[None], self.lon[None]) / 1000
                z = np.concatenate([np.ones((len(k), self.nb, 1)), self.trip_terms(k["pm"].to_numpy()[:, None], day[None])], 2)
                out.append(h[:, None, :, None] * z[:, :, None, :])
                names += ["home"] + [f"home:{q}" for q in rc.TRIP]
            elif x == "seafloor":
                f = self.D.static.cpu().numpy()
                out.append(np.broadcast_to(f[None, None], (len(k), self.nb, *f.shape)))
                names += [f"floor:{q}" for q in self.D.cells[self.cfg["geometry"]]["static_names"]]
            elif x in ("destination", "range"):
                d = self.density()
                v = [d[int(a), int(b)] for a, b in zip(k["cf"], k["pm"])]
                out.append(np.stack([q[0] if x == "destination" else np.broadcast_to(q[1], q[0].shape) for q in v])[..., None])
                names.append(x)
            elif x.split("@")[0] in dp.TERMS:
                v, nm = dp.maps(self, x)
                out.append(v)
                names += nm
            else:
                raise SystemExit(f"STOP: unknown term {x}")
        X = np.concatenate([np.asarray(v, np.float32) for v in out], 3) if out else np.zeros((len(k), self.nb, self.W, 0), np.float32)
        self._maps = {t: (torch.as_tensor(X, device=self.dev), names)}    # only the last one is kept
        return self._maps[t]

    def personal(self, term):
        """route_*: uid -> (W,), place_*: uid -> (bins, W); zeros where the animal has no such trip."""
        if term in self._personal:
            return self._personal[term]
        if term in dp.OWN:
            self._personal.update(dp.personal(self))
            return self._personal[term]
        if term in tg.TERMS:
            self._personal[term] = tg.Deadline(self, term)
            return self._personal[term]
        s = self.s[self.s["rep"] == 0]
        t = s.drop_duplicates("uid").set_index("uid")
        T = pd.DataFrame(dict(group_id=t["group_id"].astype(str), group=t["pm"], trip_year=t["trip_year"]))
        own = set(self.s["uid"].iloc[self.tr])
        train = [u for u in T.index if u in own]
        if term.startswith("route"):
            ns = SimpleNamespace(cfg=self.cfg, trips=T, train=train, uids=np.array(T.index), lat=self.lat, lon=self.lon, route={})
            lr.Steps.routes(ns)
            for q, v in ns.route.items():
                self._personal[q] = dict(zip(T.index, v))
            return self._personal[term]
        w = int(self.c.get("window_steps", 2))
        part, rng = {}, np.random.default_rng(int(self.cfg.get("seed", 0)) + 1)
        for _, q in T.groupby("group"):                          # partners with a trip of the same type
            part.update(partners(q, [v for v in q.index if v in own], int(self.cfg.get("n_swaps", 20)), rng))
        cells = {u: (self.bin[g.index], self.cand[g.index, self.obs[g.index]].numpy()) for u, g in s.groupby("uid")}
        a, b = {}, {}
        for u in T.index:
            mine = [v for v in train if v != u and T.at[v, "group_id"] == T.at[u, "group_id"] and T.at[v, "group"] == T.at[u, "group"]]
            theirs = part.get(u, [])[:len(mine)]
            if not mine or len(theirs) < len(mine):
                continue
            for ref, out in ((mine, a), (theirs, b)):
                bn, ce = (np.concatenate([cells[v][i] for v in ref]) for i in (0, 1))
                r = np.zeros((self.nb, self.W), np.float16)
                for d in range(self.nb):
                    q = np.abs(bn - d) <= w
                    if q.any():
                        r[d] = np.log1p(self.km[ce[q]].min(0))
                out[u] = r
        self._personal.update(place_own=a, place_other=b)
        return self._personal[term]

    def extra(self, terms, idx):
        """(n, C, e) personal terms, then the view terms, at the candidate cells."""
        out, c = [], self.cand[idx].clamp_min(0).numpy()
        u = self.s["uid"].to_numpy()[idx]
        for t in terms:
            if t not in PERSONAL:
                continue
            m, x = self.personal(t), np.zeros(c.shape, np.float32)
            for v, i in pd.Series(np.arange(len(idx))).groupby(u).groups.items():
                i = np.asarray(i)
                if v in m:
                    q = m[v]
                    x[i] = q[c[i]] if q.ndim == 1 else q[self.bin[idx[i]][:, None], c[i]]
            out.append(x[..., None])
        views = [t[5:] for t in terms if t.startswith("view:")]
        if views:
            full = self.cand_full(idx)
            out += [self.views().steps(v, idx, full, self.cand_full) for v in views]
        return torch.as_tensor(np.concatenate(out, 2)) if out else None

    def planning(self):
        """Transition matrices (W, W) of the movement states without a heading, and of their mixture: lists of (matrix, transpose).
        forward.lookahead_headings H: (W H, W H) between cells entered with one of H headings, so the look-ahead keeps
        the persistence of the movement states (index cell * H + heading)."""
        if self._P0 is None and self.H:
            self._P0 = self._planning_headings()
        if self._P0 is None:
            g, D = self.D.g, self.D
            pos = torch.full((g.ny * g.nx,), -1, dtype=torch.long, device=self.dev)
            pos[torch.as_tensor(D.w, device=self.dev)] = torch.arange(self.W, device=self.dev)
            P = torch.zeros((self.K, self.W, self.W), dtype=torch.float64, device=self.dev)
            for a in range(0, self.W, 1024):
                x, lk, _ = kernel(g, self.lat[a:a + 1024], self.lon[a:a + 1024], np.full(len(self.lat[a:a + 1024]), np.nan), self.par)
                i, j = torch.nonzero(x >= 0, as_tuple=True)
                P[:, i + a, pos[x[i, j].long()]] = torch.exp(lk[i, j]).double().T
            P /= P.sum(2, keepdim=True).clamp_min(1e-30)
            v = np.linalg.matrix_power(self.G, 500)[0]                # long-run share of the states
            mix = torch.einsum("k,kij->ij", torch.as_tensor(v, dtype=torch.float64, device=self.dev), P)
            # a move reaches few cells: sparse, with the transpose for the gradient
            self._P0 = tuple([(q.to_sparse_csr(), q.T.contiguous().to_sparse_csr()) for q in x] for x in (P, mix[None]))
        return self._P0

    def _planning_headings(self):
        g, D, H, W = self.D.g, self.D, self.H, self.W
        pos = np.full(g.ny * g.nx, -1)
        pos[D.w] = np.arange(W)
        R, Cc, V = [], [], []
        for h in range(H):
            for a in range(0, W, 1024):
                la, lo = self.lat[a:a + 1024], self.lon[a:a + 1024]
                x, lk, _ = kernel(g, la, lo, np.full(len(la), 2 * np.pi * h / H), self.par)
                x, lk = x.cpu().numpy(), lk.cpu().numpy().astype(float)
                i, j = np.nonzero(x >= 0)
                cell = x[i, j]
                _, b = bearing(la[i], lo[i], *centres(g, cell))
                h2 = np.where(cell == D.w[a + i], h, head_index(b, H))
                R.append((a + i) * H + h), Cc.append(pos[cell] * H + h2), V.append(np.exp(lk[i, j]))
        R, Cc, V = np.concatenate(R), np.concatenate(Cc), np.concatenate(V)
        V = V / np.maximum(np.stack([np.bincount(R, V[:, k], W * H) for k in range(self.K)], 1)[R], 1e-30)
        mix = V @ np.linalg.matrix_power(self.G, 500)[0]
        ix = torch.as_tensor(np.stack([R, Cc]), device=self.dev)

        def pair(v):
            v = torch.as_tensor(v, dtype=torch.float64, device=self.dev)
            return (torch.sparse_coo_tensor(ix, v, (W * H, W * H)).coalesce().to_sparse_csr(),
                    torch.sparse_coo_tensor(ix.flip(0), v, (W * H, W * H)).coalesce().to_sparse_csr())
        print(f"look-ahead with {H} headings: {W * H} cell headings, {len(R)} moves", flush=True)
        return [pair(V[:, k]) for k in range(self.K)], [pair(mix)]

    def arrival(self, idx):
        s = self.s.iloc[idx]
        return arrival(self.D.g, s["lat"].to_numpy(float), s["lon"].to_numpy(float), s["heading"].to_numpy(float),
                       self.cand[idx].numpy(), self.H)

    def sector(self, idx):
        """0 = stay, 1..8 = direction of the candidate cell (north, north-east, ...). forward.directions true_bearing: from the
        true position, staying = cell centre within forward.stay_km."""
        if self.fw.get("directions") == "true_bearing":
            s = self.s.iloc[idx]
            return true_sectors(self.D.g, s["lat"].to_numpy(float), s["lon"].to_numpy(float), self.cand[idx].numpy(),
                                float(self.fw.get("stay_km", 40)))
        return sectors(self.D.g, self.s["lat"].to_numpy(float)[idx], self.offcol[idx])

    def place(self, lat, lon, pm, day, block=None):
        """Index of block x season for the action values; block: degrees, default block_deg."""
        b, g = float(block or self.c.get("block_deg", 5)), self.D.g
        ny, nx = int(np.ceil(g.ny * g.res / b)), int(np.ceil(g.nx * g.res / b))
        r = np.clip(((g.lat_max - np.asarray(lat)) / b).astype(int), 0, ny - 1)
        q = np.clip(((np.asarray(lon) - g.lon_min) / b).astype(int), 0, nx - 1)
        nt = int(self.nb * self.step / float(self.c.get("block_days", 30))) + 1
        t = np.clip((np.asarray(day) / float(self.c.get("block_days", 30))).astype(int), 0, nt - 1)
        return ((np.asarray(pm).astype(int) * nt + t) * ny + r) * nx + q, 2 * nt * ny * nx


def sectors(g, lat, col):
    dy, dx = -g.off[col, 0], g.off[col, 1] * np.cos(np.deg2rad(lat))[:, None]
    return np.where((dy == 0) & (g.off[col, 1] == 0), 0, 1 + np.rint(np.arctan2(dx, dy) / (np.pi / 4)).astype(int) % 8)


# ---------------------------------------------------------------- models

class Expect(torch.autograd.Function):
    """Expected value after a move: x (groups, W, modes), one sparse matrix per mode."""

    @staticmethod
    def forward(ctx, x, T):
        ctx.T = T
        return torch.stack([(a @ x[..., k].T).T for k, (a, _) in enumerate(T)], 2)

    @staticmethod
    def backward(ctx, g):
        return torch.stack([(b @ g[..., k].T).T for k, (_, b) in enumerate(ctx.T)], 2), None


class Model:
    """One reward or one per movement state. Parameters are in coordinates scaled by the curvature at the movement states."""

    def __init__(self, P, spec, gamma, scale=None):
        self.P, self.spec, self.gamma = P, spec, float(gamma)
        self.own, self.act = spec.get("modes") == "own", bool(spec.get("actions"))
        self.terms = list(spec.get("terms") or [])
        self.X, self.names = P.maps(self.terms)
        self.pn = [t for t in self.terms if t in PERSONAL]
        if gamma and any(t not in tg.TERMS for t in self.pn):     # a deadline acts on the step, beside the plan
            raise SystemExit("STOP: personal terms cannot be planned with (a map per trip and day)")
        self.block = spec.get("block_deg")
        # views: one-step terms of the date of the step; a planning model plans with its maps only, the view is added to the step
        self.vn = [t[5:] for t in self.terms if t.startswith("view:")]
        self.vnames = [f"view:{v}:{x}" for v in self.vn for x in P.views().names(v)]
        self.nm = 6 if spec.get("move", True) else 0
        self.nf, self.ne = self.X.shape[3], len(self.pn) + len(self.vnames)
        self.H = P.H if (self.gamma and self.nf) else 0          # values by the heading on arrival (forward.lookahead_headings)
        self.n, self.K = self.nm + self.nf + self.ne, P.K
        self.nq = P.place([0], [0], [0], [0], self.block)[1] if self.act else 0
        self.C = torch.eye(self.n, device=P.dev) if scale is None else torch.as_tensor(scale, dtype=torch.float32, device=P.dev)
        self.size = self.n if not self.own else self.K * self.n + self.K * self.K + self.K * 5 + self.K * self.nq * 9
        self.lG = torch.as_tensor(np.log(np.clip(P.G, 1e-6, None)), dtype=torch.float32, device=P.dev)

    # ---- pieces
    def unpack(self, z):
        if not self.own:
            return dict(th=(self.C @ z)[None])
        K, i, out = self.K, 0, {}
        for k, sh in (("z", (K, self.n)), ("A", (K, K)), ("S", (K, 5)), ("Q", (K, self.nq, 9))):
            m = int(np.prod(sh))
            out[k] = z[i:i + m].reshape(sh)
            i += m
        out["th"] = out["z"] @ self.C.T
        return out

    def value_maps(self, th):
        """(groups, bins, W, modes): r + gamma V; with headings (groups, bins, W H, modes)."""
        r = self.X @ th[:, self.nm:self.nm + self.nf].T
        if self.gamma == 0 or not self.nf:
            return r
        PK, mix = self.P.planning()
        T = PK if self.own else mix
        r = r.double()                                            # far cells are e^-100 below the best one
        H = self.H or 1
        out = [r[:, -1].repeat_interleave(H, 1)]
        for b in range(r.shape[1] - 2, -1, -1):                   # the value after a move on day bin b: choices from b + 1 on
            u = out[-1]
            top = u.detach().amax(1, keepdim=True)
            V = torch.log(Expect.apply(torch.exp(u - top), T).clamp_min(1e-300)) + top
            V = V - V.mean(1, keepdim=True)
            out.append(r[:, b].repeat_interleave(H, 1) + self.gamma * V)
        return torch.stack(out[::-1], 1).float()

    def prepare(self, idx):
        """Arrays of the steps idx on the device; sequences for the change of states."""
        P, d = self.P, {}
        s = P.s.iloc[idx]
        if self.own:
            o = np.lexsort((s["time_start"].to_numpy(), s["rep"].to_numpy(), s["uid"].to_numpy()))
            idx, s = np.asarray(idx)[o], s.iloc[o]
            new = (s["uid"] != s["uid"].shift()) | (s["rep"] != s["rep"].shift()) | (s["time_start"] != s["time"].shift())
            q = np.cumsum(new.to_numpy()) - 1
            t = np.arange(len(q)) - np.flatnonzero(new.to_numpy())[q]
            pad = np.full((q[-1] + 1, t.max() + 1), -1)
            pad[q, t] = np.arange(len(q))
            d["pad"] = torch.as_tensor(pad, device=P.dev)
            d["x"] = torch.as_tensor(P.trip_terms(P.pm[idx], (P.bin[idx] + .5) * P.step), dtype=torch.float32, device=P.dev)
            if self.act:
                d["sec"] = torch.as_tensor(P.sector(idx), device=P.dev).long()
                d["pl"] = torch.as_tensor(P.place(s["lat"], s["lon"], P.pm[idx], (P.bin[idx] + .5) * P.step, self.block)[0], device=P.dev).long()
        ix = torch.as_tensor(np.array(idx))
        c = P.cand[ix].to(P.dev)
        lk, lp = P.logK[ix].to(P.dev), P.lprior[ix].to(P.dev)
        d.update(idx=np.asarray(idx), cand=c.clamp_min(0), bad=c < 0, obs=P.obs[ix].to(P.dev), lp=lp,
                 base=lk if self.own else torch.logsumexp(lk + lp[:, None], 2)[..., None], move=P.move[ix].to(P.dev)[..., :self.nm],
                 g=torch.as_tensor(P.gid[idx], device=P.dev), b=torch.as_tensor(P.bin[idx], device=P.dev),
                 w=torch.as_tensor(P.s["w"].to_numpy()[idx], dtype=torch.float32, device=P.dev))
        if self.H:
            d["hs"] = torch.as_tensor(P.arrival(np.asarray(idx)), device=P.dev).long()
        if self.own:                                              # share of every state's moves that ends on usable cells
            d["mass"] = torch.logsumexp(lk.masked_fill(d["bad"][..., None], NEG), 1)
        e = P.extra(self.terms, idx)
        d["E"] = e.to(P.dev) if e is not None else None
        return d

    def logits(self, p, d, U, a, b):
        """(n, C, modes) log probability of the candidate cells in every mode, steps a..b."""
        th = p["th"]
        x = d["base"][a:b] + d["move"][a:b] @ th[:, :self.nm].T
        if self.nf:
            c = d["cand"][a:b] * self.H + d["hs"][a:b] if self.H else d["cand"][a:b]
            x = x + U[d["g"][a:b, None], d["b"][a:b, None], c]
        if self.ne:
            x = x + d["E"][a:b] @ th[:, self.nm + self.nf:].T
        if self.act:
            x = x + p["Q"][:, d["pl"][a:b, None], d["sec"][a:b]].permute(1, 2, 0)
        return torch.log_softmax(x.masked_fill(d["bad"][a:b][..., None], NEG), 1)

    def filter(self, p, d, le):
        """log p(mode | earlier steps, this one ends on a usable cell); le = (n, K) log probability of the chosen cell in every mode."""
        lT = torch.log_softmax(self.lG[None] + p["A"][None] + (d["x"] @ p["S"].T)[:, None], 2)
        le = le + d["mass"]
        pred = d["lp"][d["pad"][:, 0]]
        out = []
        for t in range(d["pad"].shape[1]):
            i = d["pad"][:, t]
            on = i >= 0
            j = i.clamp_min(0)
            if t:
                pred = torch.logsumexp(post[:, :, None] + lT[j], 1)
            out.append(pred[on])
            post = torch.log_softmax(pred + torch.where(on[:, None], le[j], torch.zeros_like(le[j])), 1)
        order = torch.cat([d["pad"][:, t][d["pad"][:, t] >= 0] for t in range(d["pad"].shape[1])])
        return torch.log_softmax(torch.cat(out)[torch.argsort(order)] + d["mass"], 1)

    # ---- fitting
    def curvature(self, d):
        """Inverse root of the Fisher information when nothing but the movement states act."""
        H, W, n = torch.zeros(self.n, self.n, dtype=torch.float64, device=self.P.dev), float(d["w"].sum()), len(d["obs"])
        for a in range(0, n, 4096):
            b = min(a + 4096, n)
            base = d["base"][a:b] if not self.own else torch.logsumexp(d["base"][a:b] + d["lp"][a:b, None], 2)[..., None]
            F = [d["move"][a:b]]
            if self.nf:
                F.append(self.X[d["g"][a:b, None], d["b"][a:b, None], d["cand"][a:b]])
            if self.ne:
                F.append(d["E"][a:b])
            F = torch.cat(F, 2)
            q = base[..., 0].masked_fill(d["bad"][a:b], NEG).softmax(1)
            F = F - (q[..., None] * F).sum(1, keepdim=True)
            F = (F * (q * d["w"][a:b, None]).sqrt()[..., None]).reshape(-1, self.n).double()
            H += F.T @ F
        H = H / W
        H = H + 1e-6 * torch.eye(self.n, device=H.device, dtype=H.dtype) * H.diagonal().mean()
        self.C = torch.linalg.inv(torch.linalg.cholesky(H)).T.float()

    def loss(self, z, d, start):
        """Mean negative log likelihood per step, with penalties, and its gradient."""
        z = torch.as_tensor(z, dtype=torch.float32, device=self.P.dev).requires_grad_(True)
        p, W, n, bs = self.unpack(z), d["w"].sum(), len(d["obs"]), 8192
        U = self.value_maps(p["th"]) if self.nf else None
        # the large sums over cells are done in parts: gradients with respect to the small arrays first
        leaf = [v.detach().requires_grad_(True) for v in ([p["th"]] + ([U] if U is not None else []) + ([p["Q"]] if self.act else []))]
        pp = dict(p, th=leaf[0], **(dict(Q=leaf[-1]) if self.act else {}))
        UU = leaf[1] if U is not None else None

        def chosen(a):
            b = min(a + bs, n)
            return self.logits(pp, d, UU, a, b).gather(1, d["obs"][a:b, None, None].expand(-1, 1, self.K if self.own else 1))[:, 0]
        with torch.no_grad():
            le = torch.cat([chosen(a) for a in range(0, n, bs)])
        le = le.detach().requires_grad_(True)
        if self.own:
            lik = torch.logsumexp(self.filter(p, d, le) + le, 1)
        else:
            lik = le[:, 0]
        f = -(lik.double() * d["w"]).sum() / W
        c = self.P.c
        if self.own:
            pen = float(c.get("l2_modes", 10)) * ((p["z"] - start) ** 2).sum() + float(c.get("l2_switch", 1)) * ((p["A"] ** 2).sum() + (p["S"] ** 2).sum())
            pen = pen + float(c.get("l2_actions", 1)) * (p["Q"] ** 2).sum()
        else:
            pen = float(self.P.cfg.get("l2", 1e-3)) * (z ** 2).sum()
        f = f + 0.5 * pen / W
        gz, ge = torch.autograd.grad(f, [z, le], retain_graph=True, allow_unused=True)
        gl = [torch.zeros_like(v) for v in leaf]
        for a in range(0, n, bs):
            q = chosen(a)
            for i, v in enumerate(torch.autograd.grad((q * ge[a:a + bs]).sum(), leaf, allow_unused=True)):
                if v is not None:
                    gl[i] += v
        up = [p["th"]] + ([U] if U is not None else []) + ([p["Q"]] if self.act else [])
        g2 = torch.autograd.grad(up, z, grad_outputs=gl)[0]
        return float(f.detach()), (gz + g2).double().cpu().numpy()

    def fit(self, idx, z0=None, x0=None, most=None, every=None, state=None):
        """z0: start (own modes: the parameters of the start model; else a reward in the original units); x0: own modes, where to
        go on from. every / state: save (x, iterations, value at the last stop) to the file ``state`` every ``every`` iterations
        and go on from it when it exists."""
        d = self.prepare(idx)
        if self.size == 0:
            return np.zeros(0), dict(converged=True, iterations=0, nll=self.loss_empty(d))
        start = None
        if self.own:
            start = torch.as_tensor(z0[:self.n], dtype=torch.float32, device=self.P.dev)[None]
            x = np.zeros(self.size)
            x[:self.K * self.n] = np.tile(z0[:self.n], self.K)
            if x0 is not None:
                x = np.array(x0, float)
        else:
            self.curvature(d)
            x = np.zeros(self.size) if z0 is None else np.linalg.solve(self.C.double().cpu().numpy(), z0)
        it, ok, v, f = 0, False, np.inf, np.inf
        most = int(most or self.P.c.get("max_iter", 400))
        if state and os.path.exists(state):
            q = np.load(state)
            if q["x"].shape == x.shape and float(q["gamma"]) == self.gamma:
                x, it, v = q["x"], int(q["iterations"]), float(q["at_stop"])
                print(f"  going on from {it} iterations", flush=True)
        while it < most:                                          # restarted until a restart gains nothing (sums are single precision)
            lim = min(most - it, int(every or most))
            o = minimize(self.loss, x, args=(d, start), jac=True, method="L-BFGS-B", options=dict(maxiter=lim, maxcor=20, ftol=1e-8, gtol=1e-5))
            it += max(int(o.nit), 1)
            x, f = o.x, float(o.fun)
            stopped = int(o.nit) < lim or not every
            if stopped:
                gain, v = v - f, f
                if gain < 1e-5:
                    ok = True
            if state:
                save(state, x=x, iterations=it, at_stop=v, gamma=self.gamma)
                print(f"  {it} iterations: {-f:.5f}", flush=True)
            if ok:
                break
        return x, dict(converged=ok, iterations=it, nll=f)

    def loss_empty(self, d):
        return -float((self.score(np.zeros(0), d)[0] * d["w"]).sum() / d["w"].sum())

    @torch.no_grad()
    def score(self, z, d):
        """Per step: log probability of the chosen cell, expected moves to north and east (km), in the order of d['idx']."""
        z = torch.as_tensor(z, dtype=torch.float32, device=self.P.dev)
        p = self.unpack(z)
        U, n, P = self.value_maps(p["th"]) if self.nf else None, len(d["obs"]), self.P
        La, Lo = (torch.as_tensor(v, dtype=torch.float32, device=P.dev) for v in (P.lat, P.lon))
        s = P.s.iloc[d["idx"]]
        la, lo = (torch.as_tensor(s[c].to_numpy(np.float32), device=P.dev) for c in ("lat", "lon"))
        le, no, ea = [], [], []
        for a in range(0, n, 8192):
            b = min(a + 8192, n)
            x = self.logits(p, d, U, a, b)
            q = x.exp()
            le.append(x.gather(1, d["obs"][a:b, None, None].expand(-1, 1, x.shape[2]))[:, 0])
            c = d["cand"][a:b]
            no.append((q * ((La[c] - la[a:b, None]) * 111.2)[..., None]).sum(1))
            ea.append((q * ((Lo[c] - lo[a:b, None]) * 111.2 * torch.cos(torch.deg2rad(la[a:b, None])))[..., None]).sum(1))
        le, no, ea = torch.cat(le), torch.cat(no), torch.cat(ea)
        pr = self.filter(p, d, le) if self.own else torch.zeros_like(le)
        return torch.logsumexp(pr + le, 1), (pr.exp() * no).sum(1), (pr.exp() * ea).sum(1), pr.exp()


def specs(cfg, split, k=None):
    use = cfg["destination"].get("use_models")
    return {n: m for n, m in cfg["destination"]["models"].items() if (not use or n in use) and split in m.get("splits", ["animal"])
            and (k is None or not m.get("states") or int(k) in [int(x) for x in m["states"]])}


def save(path, **k):
    np.savez_compressed(path + ".tmp.npz", **k)
    os.replace(path + ".tmp.npz", path)


def fit(cfg, k, split, fold, only=None):
    od = model_dir(cfg, k, split, fold)
    os.makedirs(od, exist_ok=True)
    todo = specs(cfg, split, k)
    if only:
        need = todo[only].get("start") if only in todo else None  # a model started from another one needs that fit first
        todo = {n: m for n, m in todo.items() if n in (only, need)}
        if not todo:
            raise SystemExit(f"STOP: the split {split} has no model {only}")
    ru, sp, src = cfg["destination"].get("reuse") or [], specs(cfg, split, k), {}
    for r in [ru] if isinstance(ru, dict) else ru:                # fits the forward settings do not change; the last folder that has one
        for n in r.get("models", []):
            q = os.path.join(r["dir"], f"k{k}", split, f"fold{fold}", n)
            if n not in src or all(os.path.exists(q + e) for e in (".npz", ".parquet")):
                src[n] = q
    for n, src in [(n, q) for n, q in src.items() if n in sp and not os.path.exists(os.path.join(od, n + ".parquet"))]:
        if all(os.path.exists(src + e) for e in (".npz", ".parquet")):
            for e in (".npz", ".parquet"):                        # whole files only: other jobs of the fold may look
                shutil.copy2(src + e, os.path.join(od, f"{n}.{os.getpid()}.tmp"))
                os.replace(os.path.join(od, f"{n}.{os.getpid()}.tmp"), os.path.join(od, n + e))
            print(f"{n}: reused from {src}")
        elif n in todo:
            print(f"WARNING: no {src}.npz: fitted here")
    if all(os.path.exists(os.path.join(od, n + ".parquet")) for n in todo):
        print(f"exists: all models in {od}")
        return
    P = Problem(cfg, k, split, fold)
    info = test_info(P)
    print(f"{k} states, {split} fold {fold}: {len(P.tr)} training steps with copies, {len(P.te)} test steps; {P.W} cells, "
          f"{len(P.keys)} map groups x {P.nb} days", flush=True)
    for name, spec in todo.items():
        p = os.path.join(od, name)
        if os.path.exists(p + ".parquet"):
            continue
        g, best, th0, note, t0 = [float(x) for x in spec.get("gammas", [0])], None, None, "", time.time()
        if spec.get("modes") == "own":                            # starts at the one-reward model of the same terms
            q = np.load(os.path.join(od, spec["start"] + ".npz"))
            m = Model(P, spec, float(q["gamma"]), q["scale"])
            st = os.path.join(od, name + ".state.npz")
            x, rep = m.fit(P.tr, q["z"], every=cfg["destination"].get("save_every"), state=st if cfg["destination"].get("save_every") else None)
            best = (rep["nll"], m, x, rep)
        else:
            for gm in g:
                m = Model(P, spec, gm)
                x, rep = m.fit(P.tr, th0)
                th0 = m.C.double().cpu().numpy() @ x if len(x) else None
                note += f" g {gm:g}: {-rep['nll']:.4f}"
                if best is None or rep["nll"] < best[0]:
                    best = (rep["nll"], m, x, rep)
        _, m, x, rep = best
        lp = write(P, od, name, m, x, rep, info, fold)
        if os.path.exists(os.path.join(od, name + ".state.npz")):
            os.remove(os.path.join(od, name + ".state.npz"))
        print(f"{name}: held out {lp:.4f} per step, g {m.gamma:g}, {rep['iterations']} iterations, {(time.time() - t0) / 60:.0f} min;{note}",
              flush=True)


def test_info(P):
    info = P.s.iloc[P.te][["ctx", "uid", "group_id", "trip_year", "trip_day", "pm"]].rename(columns=dict(ctx="stratum_id", group_id="group"))
    same = P.s.iloc[P.tr][["group_id", "pm"]].astype(str).agg("|".join, axis=1).unique()
    h = P.s.iloc[P.te]
    info["home"] = h["home_lat"].round().astype(int).astype(str) + " " + h["home_lon"].round().astype(int).astype(str)
    if any(t in dp.OWN for m in specs(P.cfg, P.split, P.k).values() for t in m.get("terms") or []):
        info["has_earlier"] = info["uid"].isin(set(P.personal("start_own"))).to_numpy()
    info["same_type"] = P.s.iloc[P.te][["group_id", "pm"]].astype(str).agg("|".join, axis=1).isin(set(same)).to_numpy()
    return info


def write(P, od, name, m, x, rep, info, fold):
    """Scores of the test steps (<name>.parquet) and the fit (<name>.npz); returns the mean held-out log score."""
    p = os.path.join(od, name)
    if not rep["converged"]:
        print(f"WARNING: {name} did not converge in {rep['iterations']} iterations")
    d = m.prepare(P.te)
    lp, no, ea, pr = (v.cpu().numpy() for v in m.score(x, d))
    o = info.loc[d["idx"]].copy()
    t = P.s.iloc[d["idx"]]
    e = P.cand[torch.as_tensor(d["idx"]), P.obs[torch.as_tensor(d["idx"])]].numpy()
    o["north_km"], o["east_km"] = no, ea
    o["north_seen"], o["east_seen"] = (P.lat[e] - t["lat"]) * 111.2, (P.lon[e] - t["lon"]) * 111.2 * np.cos(np.radians(t["lat"]))
    o = o.assign(model=name, logp=lp, fold=fold, gamma=m.gamma, converged=rep["converged"])
    if m.own:
        for i in range(P.K):
            o[f"mode{i}"] = pr[:, i].astype(np.float32)
    th = m.unpack(torch.as_tensor(x, dtype=torch.float32, device=P.dev))["th"].cpu().numpy() if len(x) else np.zeros((1, 0))
    save(p + ".npz", z=x, scale=m.C.cpu().numpy(), gamma=m.gamma, theta=th, converged=rep["converged"], train_nll=rep["nll"],
         names=np.array((["move:dist", "move:log_dist", "move:cos_turn", "move:dist:prev", "move:log_dist:prev", "move:cos_turn:prev"][:m.nm]
                         + m.names + m.pn + m.vnames), dtype=str))
    o.to_parquet(p + ".tmp", index=False)
    os.replace(p + ".tmp", p + ".parquet")
    return float(lp.mean())


def refine(cfg, k, split, fold, only=None):
    """Continue fits that did not converge and try more discounts; see the module notes."""
    c, od = cfg["destination"], model_dir(cfg, k, split, fold)
    r, sp = c.get("refine") or {}, specs(cfg, split, k)
    todo = [n for n in r.get("models", []) if n in sp and (only is None or n == only)]
    if not todo:
        raise SystemExit(f"STOP: nothing to refine for {split}" + (f" called {only}" if only else ""))
    rd, first = os.path.join(od, "refined"), os.path.join(od, "first")
    todo = [n for n in todo if not os.path.exists(os.path.join(rd, n + ".json"))]
    if not todo:
        print(f"exists: refined models in {rd}")
        return
    need = [n for n in todo if not os.path.exists(os.path.join(od, n + ".npz"))]
    need += [sp[n]["start"] for n in todo if sp[n].get("modes") == "own" and not os.path.exists(os.path.join(od, sp[n]["start"] + ".npz"))]
    if need:
        raise SystemExit(f"STOP: not fitted yet: {sorted(set(need))} (stage fit)")
    os.makedirs(rd, exist_ok=True)
    os.makedirs(first, exist_ok=True)
    P = Problem(cfg, k, split, fold)
    info, extra, every = test_info(P), [float(g) for g in r.get("gammas", [])], int(r.get("save_every", 50))
    for name in todo:
        spec, p, t0 = sp[name], os.path.join(od, name), time.time()
        for e in (".npz", ".parquet"):                            # the first fit is kept once
            if not os.path.exists(os.path.join(first, name + e)):
                shutil.copy2(p + e, os.path.join(first, name + e))
        q = np.load(os.path.join(first, name + ".npz"))
        g0 = float(q["gamma"])
        before = dict(gamma=g0, converged=bool(q["converged"]), logp=float(pd.read_parquet(os.path.join(first, name + ".parquet"), columns=["logp"])["logp"].mean()))
        if spec.get("modes") == "own":
            s = np.load(os.path.join(od, spec["start"] + ".npz"))
            m = Model(P, spec, float(s["gamma"]), s["scale"])
            same = float(s["gamma"]) == g0 and q["scale"].shape == s["scale"].shape and np.allclose(q["scale"], s["scale"])
            how = "continued" if same else f"refitted from {spec['start']} at g {float(s['gamma']):g}"
            x, rep = m.fit(P.tr, s["z"], q["z"] if same else None, int(r.get("max_iter", 1500)), every, os.path.join(rd, name + ".state.npz"))
            new = True
        else:                                                     # one reward: more discounts, warm-started; kept only when better
            m0 = Model(P, spec, g0, q["scale"])
            d = m0.prepare(P.tr)
            nll0 = float(q["train_nll"]) if "train_nll" in q.files else m0.loss(q["z"], d, None)[0]
            del d
            th0 = m0.C.double().cpu().numpy() @ q["z"]
            best, how = (nll0, m0, q["z"], dict(converged=bool(q["converged"]), iterations=0, nll=nll0)), "kept"
            tried = {float(v) for v in spec.get("gammas", [0])}
            for gm in [v for v in extra if v not in tried]:
                m = Model(P, spec, gm)
                x, rep = m.fit(P.tr, th0)
                print(f"  {name} g {gm:g}: training {-rep['nll']:.4f} (g {g0:g}: {-nll0:.4f})", flush=True)
                if rep["nll"] < best[0]:
                    best, how = (rep["nll"], m, x, rep), f"g {gm:g} better than g {g0:g}"
            _, m, x, rep = best
            new = how != "kept"
        lp = write(P, od, name, m, x, rep, info, fold) if new else before["logp"]
        out = dict(model=name, states=k, split=split, fold=fold, how=how, before=before,
                   after=dict(gamma=m.gamma, converged=bool(rep["converged"]), logp=lp, iterations=int(rep["iterations"])),
                   minutes=round((time.time() - t0) / 60, 1), created=now_utc())
        with open(os.path.join(rd, name + ".json.tmp"), "w") as f:
            json.dump(out, f, indent=1)
        os.replace(os.path.join(rd, name + ".json.tmp"), os.path.join(rd, name + ".json"))
        if os.path.exists(os.path.join(rd, name + ".state.npz")):
            os.remove(os.path.join(rd, name + ".state.npz"))
        print(f"{name}: {how}; held out {before['logp']:.4f} -> {lp:.4f}, converged {before['converged']} -> {rep['converged']}, "
              f"{out['minutes']:.0f} min", flush=True)


# ---------------------------------------------------------------- simulated trips

def stretches(P, least):
    """Longest unbroken stretch of every test trip."""
    s = P.s.iloc[P.te].sort_values(["uid", "time_start"])
    out = []
    for u, t in s.groupby("uid"):
        run = (t["time_start"] != t["time"].shift()).cumsum()
        t = t[run == run.value_counts().sort_index().idxmax()]
        if len(t) >= least:
            out.append(t)
    return sorted(out, key=lambda t: -len(t))


@torch.no_grad()
def walk(P, m, z, trips, n, seed, tilt=None):
    """Simulated positions (trips, n, steps + 1) x 2; all trips at once, longest first. tilt(rows, lat, lon, cells, day bins)
    adds to the reward of the candidate cells (trip_goals: every simulated trip keeps its own aim)."""
    g, D, dev = P.D.g, P.D, P.dev
    rng = np.random.default_rng(seed)
    p = m.unpack(torch.as_tensor(z, dtype=torch.float32, device=dev))
    U = m.value_maps(p["th"]) if m.nf else None
    pos = np.zeros(g.ny * g.nx, int)
    pos[D.w] = np.arange(P.W)
    L = np.array([len(t) for t in trips])
    f = pd.DataFrame([t.iloc[0] for t in trips])
    ix = np.array([t.index[0] for t in trips])
    la, lo, hd, sp = (np.repeat(f[c].to_numpy(float), n) for c in ("lat", "lon", "heading", "sl_prev"))
    gid, pm, b0, tid = np.repeat(P.gid[ix], n), np.repeat(P.pm[ix], n), np.repeat(P.bin[ix], n), np.repeat(np.arange(len(trips)), n)
    lpi = np.repeat(P.lprior[ix].numpy().astype(float), n, 0)
    lG = np.log(np.clip(P.G, 1e-12, None))
    A, S = (p[c].cpu().numpy().astype(float) for c in "AS") if m.own else (0, 0)
    path = np.full((2, len(trips) * n, L.max() + 1), np.nan)
    path[:, :, 0] = la, lo
    per = [P.personal(t) for t in m.pn]
    V, scen, mem = (P.views() if m.vn else None), {}, {}
    for v in m.vn:                                                # scenes of the trip's own dates, memory from the start
        col = V._col(V.spec[v])
        sc = np.full((len(trips), L.max() + 1), -1, np.int64)
        for t, tr in enumerate(trips):
            sc[t, :len(tr)] = tr[col].to_numpy()
            sc[t, len(tr):] = sc[t, len(tr) - 1]
        scen[v] = sc
        if V.spec[v].get("memory"):
            m0 = np.repeat(V.memory(v)[ix], n, 0).astype(float)
            mem[v] = [m0, m0.copy(), np.ones_like(m0), 0.5 ** (1.0 / float(V.spec[v]["memory"].get("half_life_steps", 3)))]
    wv = p["th"][:, m.nm + m.nf + len(m.pn):].cpu().numpy().astype(float) if m.vn else None
    for q in range(L.max()):
        N = int((L > q).sum()) * n
        b = np.minimum(b0[:N] + q, P.nb - 1)
        x = P.trip_terms(pm[:N], (b + .5) * P.step)
        if m.own and q:                                            # change of state on the way into this step
            u = lG[None] + A[None] + (x @ S.T)[:, None]
            u = u - np.logaddexp.reduce(u, axis=2, keepdims=True)
            lpi[:N] = np.logaddexp.reduce(lpi[:N, :, None] + u, axis=1)
        j, stay, lk1, cid = np.zeros(N, int), np.zeros(N, bool), np.zeros((N, P.K)), np.zeros(N, int)
        for a in range(0, N, 1024):
            i = slice(a, min(a + 1024, N))
            c, lk, mv = kernel(g, la[i], lo[i], hd[i], P.par)
            c, lk = c.cpu().numpy(), lk.cpu().numpy().astype(float)
            ok, ce = c >= 0, pos[np.clip(c, 0, None)]
            zl = torch.as_tensor((np.log(sp[i]) - P.sc["lp"][0]) / P.sc["lp"][1], dtype=torch.float32, device=dev)
            v = torch.zeros((*c.shape, P.K if m.own else 1), device=dev)
            if m.nm:
                v = v + rc.move_terms(mv, zl[:, None], P.sc) @ p["th"][:, :m.nm].T
            if m.nf:
                ch = ce * m.H + arrival(g, la[i], lo[i], hd[i], c, m.H) if m.H else ce
                v = v + U[torch.as_tensor(gid[i][:, None], device=dev), torch.as_tensor(b[i][:, None], device=dev), torch.as_tensor(ch, device=dev)]
            v = v.cpu().numpy().astype(float)
            for e, r in enumerate(per):
                w = p["th"][:, m.nm + m.nf + e].cpu().numpy().astype(float)     # one weight, or one per mode
                for t in np.unique(tid[i]):
                    k = np.flatnonzero(tid[i] == t)
                    y = r.get(trips[t]["uid"].iloc[0])
                    if y is not None:
                        v[k] += (y[ce[k]] if y.ndim == 1 else y[b[i][k][:, None], ce[k]])[..., None] * w
            if m.vn:
                E = np.concatenate([V.moves(x, la[i], lo[i], c, ok, scen[x][tid[i], q], mem[x][0][i] if x in mem else None, P.cand_full,
                                            (b[i] + .5) * P.step)
                                    for x in m.vn], 2)
                v = v + E.astype(float) @ wv.T
            if tilt is not None:
                v = v + tilt(np.arange(N)[i], la[i], lo[i], ce, b[i])[..., None]
            if m.act:
                Q = p["Q"].cpu().numpy()
                pl = P.place(la[i], lo[i], pm[i], (b[i] + .5) * P.step, m.block)[0]
                if P.fw.get("directions") == "true_bearing":
                    sec = true_sectors(g, la[i], lo[i], c, float(P.fw.get("stay_km", 40)))
                else:
                    sec = sectors(g, la[i], np.tile(np.arange(len(g.off)), (len(c), 1)))
                v += Q[:, pl[:, None], sec].transpose(1, 2, 0)
            if m.own:
                v = np.where(ok[..., None], lk + v, -np.inf)
                mass = np.logaddexp.reduce(np.where(ok[..., None], lk, -1e3), axis=1)
                mode = (lpi[i] + mass + rng.gumbel(size=lpi[i].shape)).argmax(1)
                v = v[np.arange(len(c)), :, mode]
            else:
                v = np.where(ok, np.logaddexp.reduce(lk + lpi[i][:, None], axis=2) + v[..., 0], -np.inf)
            st = ~ok.any(1)
            v[st] = 0
            jj = (v + rng.gumbel(size=v.shape)).argmax(1)
            j[i], stay[i], cid[i] = jj, st, np.clip(c[np.arange(len(c)), jj], 0, None)
            if m.own:
                lpi[i] = np.where(np.arange(P.K)[None] == mode[:, None], 0.0, -1e3)
            else:
                lk1[i] = lk[np.arange(len(c)), jj]
        lw = lpi[:N].copy() if m.own else lpi[:N] + lk1              # states of this move, for the landing point
        if not m.own:
            u = np.where(stay[:, None], lpi[:N], lpi[:N] + lk1)
            u = u - np.logaddexp.reduce(u, axis=1, keepdims=True)
            lpi[:N] = np.log(np.clip(np.exp(u) @ P.G, 1e-12, None))
        r1 = np.floor((g.lat_max - la[:N]) / g.res) + g.off[j, 0] + rng.random(N)
        c1 = np.floor((lo[:N] - g.lon_min) / g.res) + g.off[j, 1] + rng.random(N)
        la1, lo1 = np.where(stay, la[:N], g.lat_max - r1 * g.res), np.where(stay, lo[:N], g.lon_min + c1 * g.res)
        if P.fw.get("landing") == "kernel":                       # not anywhere in the cell, but where the movement state goes
            mv = ~stay
            if mv.any():
                a, o = land(g, la[:N][mv], lo[:N][mv], hd[:N][mv], cid[mv], lw[mv], P.par, int(P.fw.get("landing_points", 5)), rng)
                la1[mv], lo1[mv] = a, o
        a1, a2, dl = np.radians(la[:N]), np.radians(la1), np.radians(lo1 - lo[:N])
        h1 = np.arctan2(np.sin(dl) * np.cos(a2), np.cos(a1) * np.sin(a2) - np.sin(a1) * np.cos(a2) * np.cos(dl))
        hd[:N] = np.where(stay, hd[:N], h1)
        sp[:N] = np.maximum(rc.km(la[:N], lo[:N], la1, lo1), 1.0)
        la[:N], lo[:N] = la1, lo1
        path[:, :N, q + 1] = la1, lo1
        for v, (mm, had, Nw, dec) in mem.items():                 # what it has had: the new position in the next step's scene
            h = V.here(v, la1, lo1, scen[v][tid[:N], q + 1])
            k = np.isfinite(h)
            had[:N], Nw[:N] = dec * had[:N] + np.where(k, h, 0), dec * Nw[:N] + k
            mm[:N] = np.where(Nw[:N] > 0, had[:N] / np.maximum(Nw[:N], 1e-9), mm[:N])
    return path.reshape(2, len(trips), n, -1)


def crowd(P, trips, n, seed):
    """Positions drawn from the destination map of the day."""
    rng, L = np.random.default_rng(seed), max(len(t) for t in trips)
    out = np.full((2, len(trips), n, L + 1), np.nan)
    for i, t in enumerate(trips):
        k = t.index[0]
        d = np.exp(P.density()[int(P.keys["cf"].iloc[P.gid[k]]), int(P.pm[k])][0].astype(float) - P.adj)   # share per cell
        for q in range(1, len(t) + 1):
            w = d[min(P.bin[k] + q - 1, P.nb - 1)]
            c = rng.choice(P.W, n, p=w / w.sum())
            out[:, i, :, q] = P.lat[c] + (rng.random(n) - .5) * P.D.g.res, P.lon[c] + (rng.random(n) - .5) * P.D.g.res
    return out


def judge(P, path, trips, days, routes):
    """Per trip and day: energy score, error in latitude and longitude, distance; day 0 = averages over the whole stretch."""
    rows = []
    for i, t in enumerate(trips):
        la, lo = path[0, i], path[1, i]
        y = np.r_[t["lat"], t["lat2"].iloc[-1]], np.r_[t["lon"], t["lon2"].iloc[-1]]
        info = dict(uid=t["uid"].iloc[0], group=str(t["group_id"].iloc[0]), trip_year=t["trip_year"].iloc[0], pm=t["pm"].iloc[0],
                    first_day=t["trip_day"].iloc[0])
        home = float(t["home_lat"].iloc[0]), float(t["home_lon"].iloc[0])
        for d in days:
            q = int(round(d / P.step))
            if q > len(t):
                continue
            e, x = rc.km(la[:, q], lo[:, q], y[0][q], y[1][q]), rc.km(la[:, None, q], lo[:, None, q], la[None, :, q], lo[None, :, q])
            n = len(e)
            rows.append(dict(info, day=d, energy_km=e.mean() - x.sum() / (2 * n * (n - 1)), distance_km=e.mean(), spread_km=x.sum() / (n * (n - 1)),
                             lat_error=la[:, q].mean() - y[0][q], lon_error=lo[:, q].mean() - y[1][q],
                             home_error_km=rc.km(la[:, q], lo[:, q], *home).mean() - rc.km(y[0][q], y[1][q], *home)))
        k = slice(1, len(t) + 1)
        r = dict(info, day=0, lat_error=la[:, k].mean() - y[0][1:].mean(), lon_error=lo[:, k].mean() - y[1][1:].mean())
        near = routes.get(info["uid"]) if routes else None
        if near is not None and near.any():
            pos = np.full(P.D.g.ny * P.D.g.nx, -1)
            pos[P.D.w] = np.arange(P.W)
            for who, a, b in (("route_km", la[:, k], lo[:, k]), ("route_km_seen", y[0][1:], y[1][1:])):
                c = P.D.g.cell(a, b)
                c = np.where(c >= 0, pos[np.clip(c, 0, None)], -1)
                r[who] = float(np.expm1(near[c[c >= 0]]).mean()) if (c >= 0).any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def simulate(cfg, k, split, fold):
    od, c = model_dir(cfg, k, split, fold), cfg["destination"]
    done, rec = os.path.join(od, "simulated.parquet"), os.path.join(od, "simulated.json")
    names = [n for n, m in specs(cfg, split, k).items() if m.get("simulate", True)]
    miss = [n for n in names if not os.path.exists(os.path.join(od, n + ".npz"))]
    if miss:
        print(f"WARNING: not fitted yet, left out: {miss}")
    fits = {n: os.path.getmtime(os.path.join(od, n + ".npz")) for n in names if n not in miss}
    old, seen = None, {}
    if os.path.exists(done):
        old = pd.read_parquet(done)
        if os.path.exists(rec):
            with open(rec) as f:
                seen = json.load(f)
        else:                                                     # simulated before this record existed
            t = os.path.getmtime(done)
            seen = {n: v for n, v in fits.items() if v <= t}
        seen = {n: v for n, v in seen.items() if n in set(old["model"])}
    redo = [n for n in fits if seen.get(n) != fits[n]]
    if not redo and old is not None:
        print(f"exists: {done}")
        with open(rec + ".tmp", "w") as f:
            json.dump(fits, f)
        os.replace(rec + ".tmp", rec)
        return
    part, prec = os.path.join(od, "simulated.part.parquet"), os.path.join(od, "simulated.part.json")
    kept = None
    if os.path.exists(part) and os.path.exists(prec):             # models finished by a run that stopped, if their fits are unchanged
        with open(prec) as f:
            pseen = json.load(f)
        kept = pd.read_parquet(part)
        kept = kept[kept["model"].isin([m for m in redo if pseen.get(m) == fits[m]])]
        redo = [m for m in redo if m not in set(kept["model"])]
        if len(kept):
            print(f"kept from the last run: {sorted(set(kept['model']))}")
    print(f"simulating {redo}", flush=True)
    P = Problem(cfg, k, split, fold)
    trips = stretches(P, int(c["simulate"]["min_steps"]))
    if not trips:
        raise SystemExit("STOP: no trip with enough unbroken steps")
    n, days, seed = int(c["simulate"]["n"]), c["simulate"]["days"], 100 * fold + int(cfg.get("seed", 0))
    routes = P.personal("route_own") if split == "repeat" and c["simulate"].get("routes", True) else None
    if old is not None and "crowd_map" in set(old["model"]):
        out = [old[~old["model"].isin(redo)].drop(columns="fold")]
    else:
        out = [judge(P, crowd(P, trips, n, seed), trips, days, routes).assign(model="crowd_map")]
        if old is not None:
            out.append(old[~old["model"].isin(redo + ["crowd_map"])].drop(columns="fold"))
    new = [kept.drop(columns="fold", errors="ignore")] if kept is not None and len(kept) else []
    for name in redo:
        q = np.load(os.path.join(od, name + ".npz"))
        m = Model(P, specs(cfg, split, k)[name], float(q["gamma"]), q["scale"])
        new.append(judge(P, walk(P, m, q["z"], trips, n, seed), trips, days, routes).assign(model=name))
        a = new[-1]
        got = pd.concat(new, ignore_index=True)
        got.to_parquet(part + ".tmp", index=False)
        os.replace(part + ".tmp", part)
        with open(prec + ".tmp", "w") as f:
            json.dump({m: fits[m] for m in got["model"].unique()}, f)
        os.replace(prec + ".tmp", prec)
        print(f"{name}: " + ", ".join(f"day {d} {g['energy_km'].mean():.0f} km" for d, g in a[a["day"] > 0].groupby("day"))
              + f"; latitude {a.loc[a['day'] == 0, 'lat_error'].mean():+.1f}", flush=True)
    pd.concat(out + new, ignore_index=True).assign(fold=fold).to_parquet(done + ".tmp", index=False)
    os.replace(done + ".tmp", done)
    with open(rec + ".tmp", "w") as f:
        json.dump(fits, f)
    os.replace(rec + ".tmp", rec)
    for f in (part, prec):
        if os.path.exists(f):
            os.remove(f)


# ---------------------------------------------------------------- report

def interval(v, group, n, seed=0):
    g = pd.DataFrame(dict(v=np.asarray(v, float), g=np.asarray(group))).dropna().groupby("g")["v"].agg(["sum", "size"])
    i = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    b = g["sum"].to_numpy()[i].sum(1) / g["size"].to_numpy()[i].sum(1)
    return g["sum"].sum() / g["size"].sum(), *np.quantile(b, [.025, .975])


def summary(cfg, suffix=""):
    c, n = cfg["destination"], int((cfg.get("bootstrap") or {}).get("n", 2000))
    least, out, bias, step, unfinished = float(cfg.get("min_gain", 1e-3)), [], [], [], []
    seen = {}
    for k in c["states"]:
        for split in c["splits"]:
            sc, si = [], []
            for f in range(int(cfg["splits"][split]["folds"])):
                od = model_dir(cfg, k, split, f)
                sc += [pd.read_parquet(p) for m in specs(cfg, split, k) if os.path.exists(p := os.path.join(od, m + ".parquet"))]
                if os.path.exists(p := os.path.join(od, "simulated.parquet")):
                    si.append(pd.read_parquet(p))
            if not sc:
                print(f"WARNING: {k} states, {split}: no scores")
                continue
            d, z = pd.concat(sc, ignore_index=True), pd.concat(si, ignore_index=True) if si else pd.DataFrame(columns=["model", "day"])
            folds = d.groupby("model")["fold"].nunique()
            bad = sorted(folds.index[folds < int(cfg["splits"][split]["folds"])]) + [m for m in specs(cfg, split, k) if m not in folds]
            if bad:
                print(f"WARNING: {k} states, {split}: folds missing for {bad}; left out")
                unfinished += [f"{k} states, {split}: {m}" for m in bad]
            for m in folds.index.difference(bad):
                q = d[d["model"] == m]
                step.append(dict(states=k, split=split, model=m, logp=q["logp"].mean(), gammas=" ".join(f"{x:g}" for x in sorted(q["gamma"].unique())),
                                 north_expected_km=q["north_km"].mean(), north_seen_km=q["north_seen"].mean(), converged=bool(q["converged"].all())))
            for m, q in z.groupby("model"):
                if m in bad:
                    continue
                for day, x in q.groupby("day"):
                    v, lo, hi = interval(x["lat_error"], x["group"], n)
                    bias.append(dict(states=k, split=split, model=m, day=day, lat_error=v, low=lo, high=hi, lon_error=x["lon_error"].mean(),
                                     energy_km=x["energy_km"].mean(), distance_km=x["distance_km"].mean(), trips=len(x),
                                     route_km=x["route_km"].mean() if "route_km" in x else np.nan,
                                     route_km_seen=x["route_km_seen"].mean() if "route_km_seen" in x else np.nan))
            for a, b, sub in c["comparisons"][split]:
                if a in bad or b in bad:
                    continue
                sets = [("next step", d if sub == "all" else d[d[sub]])]
                sets += [(f"day {t}", q.assign(logp=-q["energy_km"], stratum_id=q["uid"])) for t, q in z[z["day"] > 0].groupby("day")]
                for what, q in sets:
                    if not {a, b} <= set(q["model"]):
                        continue
                    g = grouped_bootstrap_gain(q, a, b, n, 0)
                    seen.setdefault((split, a, b, sub, what), {})[k] = bool(g["ci95"][0] > 0 and (what != "next step" or g["gain"] >= least))
                    out.append(dict(states=k, split=split, model=a, reference=b, trips=sub if what == "next step" else "all", what=what, gain=g["gain"], low=g["ci95"][0],
                                    high=g["ci95"][1], unit="log score per step" if what == "next step" else "km closer", animals=g["n_groups"], n=g["n_strata"]))
    if not step:
        raise SystemExit("STOP: nothing finished yet")
    od = c["out_dir"]
    t, b, s = pd.DataFrame(out), pd.DataFrame(bias), pd.DataFrame(step)
    for name, x in (("gains", t), ("places", b), ("models", s)):
        x.to_csv(os.path.join(od, f"{name}{suffix}.csv"), index=False, float_format="%.5f")
    rf = []
    for k in c["states"]:
        for split in c["splits"]:
            for f in range(int(cfg["splits"][split]["folds"])):
                d = os.path.join(model_dir(cfg, k, split, f), "refined")
                for j in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                    if j.endswith(".json"):
                        with open(os.path.join(d, j)) as h:
                            q = json.load(h)
                        rf.append(dict({x: q[x] for x in ("model", "states", "split", "fold", "how", "minutes")},
                                       **{f"{w}_{x}": q[w][x] for w in ("before", "after") for x in ("gamma", "converged", "logp")}))
    if rf:
        rf = pd.DataFrame(rf)
        rf.to_csv(os.path.join(od, f"refine_changes{suffix}.csv"), index=False, float_format="%.5f")
        print(rf.groupby(["model", "states"]).agg(converged=("after_converged", "mean"), logp_before=("before_logp", "mean"),
                                                   logp_after=("after_logp", "mean"), minutes=("minutes", "mean")).round(4).to_string())
    check = compare(c, b, s, suffix)
    nk, v = len(c["states"]), {}
    for (split, a, r, sub, what), h in seen.items():
        v[f"{split}, {sub}: {a} over {r}, {what}"] = dict(
            holds_on="not all levels finished" if len(h) < nk else "every level" if all(h.values()) else "no level" if not any(h.values()) else "some levels",
            levels={str(i): j for i, j in h.items()})
    fixed = {}
    if len(b):
        for (k, split, m), x in b.groupby(["states", "split", "model"]):
            r = x[x["day"].isin([0, 30, 60])]
            fixed.setdefault(f"{split}, {m}", {})[str(k)] = bool((r["lat_error"].abs() <= float(c.get("max_lat_error", 1.0))).all())
    p = os.path.join(od, f"destination_summary{suffix}.json")
    with open(p + ".tmp", "w") as f:
        json.dump(dict(results=v, latitude_within_limit=fixed, forward_check=check, unfinished=unfinished, max_lat_error=c.get("max_lat_error", 1.0), min_gain=least,
                       created=now_utc(), code_versions=code_versions()), f, indent=1)
    os.replace(p + ".tmp", p)
    pd.set_option("display.width", 200)
    print(s.round(4).to_string(index=False))
    if len(b):
        print(b[b["day"].isin([0, 30, 60])][["states", "split", "model", "day", "energy_km", "lat_error", "low", "high", "route_km"]].round(1).to_string(index=False))
    print(json.dumps({q: x["holds_on"] for q, x in v.items()}, indent=1))


def compare(c, places, models, suffix):
    """compare_with: {label: {dir, suffix}}, earlier runs (e.g. before the forward settings) whose tables are set beside these
    ones: forward_check_{places,models}<suffix>_<label>.csv. Share of the latitude error at day ``check_day`` that is gone
    (only where it was at least ``min_bias`` degrees), and whether it is at least ``main_cause_share``."""
    res = {}
    for label, cw in (c.get("compare_with") or {}).items():
        res[label] = compare_one(c, places, models, f"{suffix}_{label}", cw)
    return res or None


def compare_one(c, places, models, suffix, cw):
    out, od, keys = {}, c["out_dir"], ["states", "split", "model"]
    print(f"compared with {cw['dir']} ({suffix[1:]}):")
    for name, new, cols, on in (("places", places, ["lat_error", "low", "high", "energy_km"], keys + ["day"]),
                                ("models", models, ["logp", "north_expected_km", "converged"], keys)):
        p = os.path.join(cw["dir"], f"{name}{cw.get('suffix', '')}.csv")
        if not os.path.exists(p) or not len(new):
            print(f"WARNING: nothing to compare for {name}: {p}")
            continue
        j = new[on + cols].merge(pd.read_csv(p)[on + cols], on=on, how="left", suffixes=("", "_before"))
        j.to_csv(os.path.join(od, f"forward_check_{name}{suffix}.csv"), index=False, float_format="%.5f")
        if name == "places":
            day, least = int(c.get("check_day", 30)), float(c.get("main_cause_share", 0.5))
            x = j[j["day"] == day].dropna(subset=["lat_error_before"])
            big = x["lat_error_before"].abs() >= float(c.get("min_bias", 0.5))
            x = x.assign(share_gone=np.where(big, 1 - x["lat_error"].abs() / x["lat_error_before"].abs().clip(lower=1e-9), np.nan))
            out = {f"{r.split}, {r.model}": {} for r in x.itertuples()}
            for r in x.itertuples():
                ok = bool(np.isfinite(r.share_gone))
                out[f"{r.split}, {r.model}"][str(r.states)] = dict(before=round(r.lat_error_before, 2), after=round(r.lat_error, 2),
                                                                  share_gone=round(float(r.share_gone), 2) if ok else None,
                                                                  main_cause=bool(r.share_gone >= least) if ok else None)
            print(f"latitude error at day {day}, before -> after:")
            print(x[["states", "model", "lat_error_before", "lat_error", "share_gone", "energy_km_before", "energy_km"]].round(2).to_string(index=False))
        else:
            print(j[on + ["logp_before", "logp", "north_expected_km_before", "north_expected_km"]].round(4).to_string(index=False))
    return out


# ---------------------------------------------------------------------------------------------------------------------------
# Reading the views together (stage views, then views_summary)
# ---------------------------------------------------------------------------------------------------------------------------

def within_corr(a, b, ok):
    """Correlation over the usable candidate cells of every step (n,); NaN with fewer than 3 cells or no spread."""
    w = ok.astype(float)
    n = w.sum(1)
    ma, mb = (a * w).sum(1) / np.maximum(n, 1), (b * w).sum(1) / np.maximum(n, 1)
    da, db = (a - ma[:, None]) * w, (b - mb[:, None]) * w
    sa, sb = np.sqrt((da ** 2).sum(1)), np.sqrt((db ** 2).sum(1))
    r = (da * db).sum(1) / np.maximum(sa * sb, 1e-12)
    return np.where((n >= 3) & (sa > 1e-9) & (sb > 1e-9), r, np.nan)


def by_group(rows, keys, v, group):
    """Sum and count of v per animal group, added to rows with the fields of keys."""
    q = pd.DataFrame(dict(v=v, group=group)).dropna().groupby("group")["v"].agg(["sum", "size"])
    for g, r in q.iterrows():
        rows.append(dict(keys, group=g, sum=float(r["sum"]), size=int(r["size"])))


def read_views(cfg, k, split, fold):
    """Per fold: what every view model prefers in named variables, how much of its reward they explain, whether two views
    prefer the same cells, and whether their modes group the same steps. See views_read in the module notes."""
    c, od = cfg["destination"], model_dir(cfg, k, split, fold)
    r = c.get("views_read") or {}
    sp, want = specs(cfg, split, k), list(r.get("models") or [])
    have = [m for m in want if m in sp and os.path.exists(os.path.join(od, m + ".npz"))]
    if len(have) < len(want):
        print(f"WARNING: not fitted yet, left out: {sorted(set(want) - set(have))}")
    if not have:
        print("WARNING: no view model fitted; nothing read")
        return
    outs = {x: os.path.join(od, f"views_read_{x}.csv") for x in ("prefers", "agree", "explained", "modes", "weights")}
    newest = max(os.path.getmtime(os.path.join(od, m + ".npz")) for m in have)
    if all(os.path.exists(p) and os.path.getmtime(p) > newest for p in outs.values()):
        done = pd.read_csv(outs["weights"])["model"].unique() if os.path.getsize(outs["weights"]) > 1 else []
        if set(have) <= set(done):
            print(f"exists: views read in {od}")
            return
    P = Problem(cfg, k, split, fold)
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + 5)
    te = np.sort(P.te[P.s["rep"].to_numpy()[P.te] == 0]) if "rep" in P.s else np.sort(P.te)
    ok = P.cand[torch.as_tensor(te)].numpy() >= 0
    group = P.s["group_id"].astype(str).to_numpy()[te]
    uid = P.s["uid"].astype(str).to_numpy()[te]
    named = r.get("named", "ocean")
    X = P.views().steps(named, te, P.cand_full(te), P.cand_full) if P.views().has(named) else None
    xn = P.views().names(named) if X is not None else []
    if X is None:
        print(f"WARNING: no view {named} to name preferences with; prefers and explained left out")
    got, pref, agree, expl, modes, wts = {}, [], [], [], [], []
    for name in have:
        q = np.load(os.path.join(od, name + ".npz"))
        m = Model(P, sp[name], float(q["gamma"]), q["scale"])
        d = m.prepare(te)
        o = np.argsort(d["idx"])
        _, _, _, pr = m.score(q["z"], d)
        pr = pr.cpu().numpy()[o]
        th = m.unpack(torch.as_tensor(q["z"], dtype=torch.float32, device=P.dev))["th"].cpu().numpy()
        hard = pr.argmax(1) if m.own else np.zeros(len(te), int)
        rv = None
        if m.vn:
            E = d["E"].cpu().numpy()[o][..., len(m.pn):]
            w = th[:, m.nm + m.nf + len(m.pn):]
            rv = E @ w.T                                          # (n, C, modes): the part of the reward the views make
            for z in range(w.shape[0]):
                for j, f in enumerate(m.vnames):
                    wts.append(dict(states=k, split=split, fold=fold, model=name, mode=z if m.own else -1, feature=f, weight=float(w[z, j])))
        got[name] = dict(own=m.own, pr=pr, hard=hard, rv=rv)
        if rv is None or X is None:
            continue
        for z in (range(rv.shape[2]) if m.own else [0]):
            sel = hard == z
            if not sel.any():
                continue
            a = rv[sel, :, z]
            for j, v in enumerate(xn):
                by_group(pref, dict(states=k, split=split, fold=fold, model=name, mode=z if m.own else -1, variable=v),
                         within_corr(a, X[sel, :, j], ok[sel]), group[sel])
            u = ok[sel]                                               # pooled within-step R2 of the reward on the named ones
            ya = (a - (a * u).sum(1, keepdims=True) / np.maximum(u.sum(1, keepdims=True), 1))[u]
            Xa = X[sel]
            Xa = (Xa - (Xa * u[..., None]).sum(1, keepdims=True) / np.maximum(u.sum(1, keepdims=True), 1)[..., None])[u]
            if len(ya) > Xa.shape[1] + 2 and ya.std() > 1e-9:
                b = np.linalg.lstsq(Xa, ya, rcond=None)[0]
                expl.append(dict(states=k, split=split, fold=fold, model=name, mode=z if m.own else -1, steps=int(sel.sum()),
                                 explained_by_named=float(1 - ((ya - Xa @ b) ** 2).sum() / (ya ** 2).sum())))
    names = list(got)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            A, B = got[a], got[b]
            if A["rv"] is not None and B["rv"] is not None:          # the reward of the views, averaged over the modes
                ra = (A["rv"] * A["pr"][:, None, :]).sum(2) if A["own"] else A["rv"][..., 0]
                rb = (B["rv"] * B["pr"][:, None, :]).sum(2) if B["own"] else B["rv"][..., 0]
                by_group(agree, dict(states=k, split=split, fold=fold, model=a, other=b), within_corr(ra, rb, ok), group)
            if A["own"] and B["own"]:                                # modes belong to the same movement states, so labels match
                same = float((A["hard"] == B["hard"]).mean())
                ch = []
                for _ in range(int(r.get("n_shifts", 20))):
                    h = B["hard"].copy()
                    for u in np.unique(uid):
                        j = np.flatnonzero(uid == u)
                        if len(j) > 1:
                            h[j] = np.roll(h[j], int(rng.integers(1, len(j))))
                    ch.append(float((A["hard"] == h).mean()))
                ch = float(np.mean(ch))
                modes.append(dict(states=k, split=split, fold=fold, model=a, other=b, same_mode=same, after_shifts=ch,
                                  adjusted=(same - ch) / max(1 - ch, 1e-9), steps=len(te)))
    for x, rows in (("prefers", pref), ("agree", agree), ("explained", expl), ("modes", modes), ("weights", wts)):
        pd.DataFrame(rows).to_csv(outs[x] + ".tmp", index=False, float_format="%.5f")
        os.replace(outs[x] + ".tmp", outs[x])
    print(f"views read for {len(have)} models, {len(te)} test steps -> {od}/views_read_*.csv")


def views_summary(cfg, suffix=""):
    """Folds together: preferences and agreement with intervals over animals, explained shares, modes, weights; and for every
    view model whether it stands (views_read.stands, from the gains of summary)."""
    c, n = cfg["destination"], int((cfg.get("bootstrap") or {}).get("n", 2000))
    r, od, least = c.get("views_read") or {}, c["out_dir"], float(cfg.get("min_gain", 1e-3))
    parts = {x: [] for x in ("prefers", "agree", "explained", "modes", "weights")}
    for k in c["states"]:
        for split in c["splits"]:
            for f in range(int(cfg["splits"][split]["folds"])):
                for x in parts:
                    p = os.path.join(model_dir(cfg, k, split, f), f"views_read_{x}.csv")
                    if os.path.exists(p) and os.path.getsize(p) > 1:
                        parts[x].append(pd.read_csv(p))
    if not any(parts.values()):
        raise SystemExit("STOP: no views read yet (stage views)")
    rng = np.random.default_rng(int(cfg.get("seed", 0)))

    def boot(q):
        s, z = q["sum"].to_numpy(), q["size"].to_numpy()
        i = rng.integers(0, len(q), (n, len(q)))
        b = s[i].sum(1) / z[i].sum(1)
        return s.sum() / z.sum(), *np.quantile(b, [.025, .975])

    out = {}
    for x, keys in (("prefers", ["states", "split", "model", "mode", "variable"]), ("agree", ["states", "split", "model", "other"])):
        if parts[x]:
            d = pd.concat(parts[x], ignore_index=True)
            rows = []
            for kk, q in d.groupby(keys):
                v, lo, hi = boot(q.groupby("group")[["sum", "size"]].sum().reset_index())
                rows.append(dict(zip(keys, kk), corr=v, low=lo, high=hi, animals=q["group"].nunique(), steps=int(q["size"].sum())))
            out[x] = pd.DataFrame(rows)
    if parts["explained"]:
        d = pd.concat(parts["explained"], ignore_index=True)
        out["explained"] = d.groupby(["states", "split", "model", "mode"]).agg(explained_by_named=("explained_by_named", "mean"),
                                                                               lowest=("explained_by_named", "min"), highest=("explained_by_named", "max"),
                                                                               folds=("fold", "nunique")).reset_index()
    if parts["modes"]:
        d = pd.concat(parts["modes"], ignore_index=True)
        out["modes"] = d.groupby(["states", "split", "model", "other"]).agg(same_mode=("same_mode", "mean"), after_shifts=("after_shifts", "mean"),
                                                                            adjusted=("adjusted", "mean"), lowest=("adjusted", "min"),
                                                                            folds=("fold", "nunique")).reset_index()
    if parts["weights"]:
        d = pd.concat(parts["weights"], ignore_index=True)
        out["weights"] = d.groupby(["states", "split", "model", "mode", "feature"]).agg(
            weight=("weight", "mean"), sd=("weight", "std"), same_sign=("weight", lambda w: float(max((w > 0).mean(), (w < 0).mean()))),
            folds=("fold", "nunique")).reset_index()
    stands = {}
    g = os.path.join(od, f"gains{suffix}.csv")
    if r.get("stands") and os.path.exists(g):
        gains = pd.read_csv(g)
        gains = gains[gains["what"] == "next step"]
        for m, refs in r["stands"].items():
            for ref in refs:
                q = gains[(gains["model"] == m) & (gains["reference"] == ref)]
                stands.setdefault(m, {})[ref] = {str(int(a.states)): bool(a.low > 0 and a.gain >= least) for a in q.itertuples()} or "not compared"
    elif r.get("stands"):
        print(f"WARNING: {g} missing: run summary first; stands left out")
    for m, x in stands.items():
        stands[m]["stands"] = all(isinstance(v, dict) and v and all(v.values()) for v in x.values())
    for x, t in out.items():
        if stands and "model" in t:
            t["model_stands"] = t["model"].map(lambda m: stands.get(m, {}).get("stands"))
        t.to_csv(os.path.join(od, f"views_{x}{suffix}.csv"), index=False, float_format="%.5f")
    p = os.path.join(od, f"views_read{suffix}.json")
    res = dict(stands=stands, what=r.get("what") or {}, named=r.get("named", "ocean"), min_gain=least, created=now_utc(), code_versions=code_versions())
    if "modes" in out:
        res["modes"] = {f"{a.model} / {a.other} ({a.states} states)": round(float(a.adjusted), 3) for a in out["modes"].itertuples()}
    if "explained" in out:
        res["explained_by_named"] = {f"{a.model}, mode {a.mode} ({a.states} states)": round(float(a.explained_by_named), 3)
                                     for a in out["explained"].itertuples()}
    with open(p + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(p + ".tmp", p)
    pd.set_option("display.width", 200)
    if "explained" in out:
        print(out["explained"].round(3).to_string(index=False))
    if "modes" in out:
        print(out["modes"].round(3).to_string(index=False))
    print(json.dumps({m: x.get("stands") for m, x in stands.items()}, indent=1))


def merged(a, b):
    """b over a; dictionaries are merged, everything else replaced."""
    out = dict(a)
    for k, v in b.items():
        out[k] = merged(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return out


def read_settings(path):
    """A settings file; ``extends: other.yaml`` (next to it) is read first and overridden by this one."""
    with open(path) as f:
        c = yaml.safe_load(f)
    if c.get("extends"):
        e, base = c.pop("extends"), {}
        for x in ([e] if isinstance(e, str) else list(e)):
            x = x if os.path.isabs(x) else os.path.join(os.path.dirname(os.path.abspath(path)), x)
            if not os.path.exists(x):
                raise SystemExit(f"STOP: {path} extends {x}, which does not exist")
            base = merged(base, read_settings(x))
        c = merged(base, c)
    return c


def load(path):
    c = read_settings(path)
    r = c["reward_yaml"]
    r = r if os.path.isabs(r) else os.path.join(os.path.dirname(os.path.abspath(path)), r)
    with open(r) as f:
        cfg = yaml.safe_load(f)
    for sp in cfg["splits"].values():
        sp["folds_csv"] = cfg["folds_csv"]
    if c.get("cells"):                                            # more cell files for the views; the steps stay those of the
        cfg.setdefault("require", list(cfg["cells"]))             # reward yaml's own files, so earlier fits remain comparable
        cfg["cells"] = dict(cfg["cells"], **c["cells"])
    return dict(cfg, destination=c)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["fit", "refine", "simulate", "summary", "views", "views_summary"])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--states", type=int, default=3)
    ap.add_argument("--split", default="animal")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--model", help="fit, refine: only this model")
    ap.add_argument("--suffix", default="", help="summary: added to the names of the tables")
    a = ap.parse_args(argv)
    cfg = load(a.yaml)
    if os.environ.get("OMP_NUM_THREADS"):
        torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    os.makedirs(cfg["destination"]["out_dir"], exist_ok=True)
    if a.stage == "fit":
        fit(cfg, a.states, a.split, a.fold, a.model)
    elif a.stage == "refine":
        refine(cfg, a.states, a.split, a.fold, a.model)
    elif a.stage == "simulate":
        simulate(cfg, a.states, a.split, a.fold)
    elif a.stage == "views":
        read_views(cfg, a.states, a.split, a.fold)
    elif a.stage == "views_summary":
        views_summary(cfg, a.suffix)
    else:
        summary(cfg, a.suffix)


if __name__ == "__main__":
    main()
