"""
When does an animal turn for home, and what does it steer by on the way out? Two additions to the one-step models of
destination_reward, each with a competing explanation of the same size.

    python -m naturenet.models.irl.trip_goals aim     -y destination.yaml --states 3 --split animal --fold 0 --base swirl_coast
    python -m naturenet.models.irl.trip_goals summary -y destination.yaml

Return deadline (terms of a model, fitted with the other weights)

  deadline:date     days late if the animal went home from this cell at the usual speed, against the DATE other animals return
  deadline:length   the same against the LENGTH of their trips, whatever the date of departure
      late(cell) = mean over the returns R of the training animals of max(0, now + km to home / speed - R)
      It is 0 while there is time and grows with the distance to home once time runs out. The animal's own trips are never used, only
      its date of departure. Usual speed: the crossing from half the farthest distance to the first arrival near home, median of the
      returned training trips of the type. A trip ends at that arrival.

Aims (stage aim; a layer on a finished model, whose weights stay as they are)

  Every trip has one of ``goals`` aims that it keeps; which one is not known beforehand and is learned from the steps made so far.
  goal       pulled to a place: after a push off the course it aims anew
  course     holds the constant compass course (rhumb line) from home to that place: after a push it goes on parallel to the old course
  course_reset   the same, but the course is taken once more, from where the animal is ``course_from`` days after departure
  course_day<D>  course_reset with its own day D, e.g. course_day30: is one day special, or does any recent position do?
  heading    holds the bearing with which the SHORTEST line to the place starts. Over thousands of km this passes the place on its
             poleward side, so it is no fair rival of goal on long trips; kept for the runs that have it. Use course.
      P(trip) = sum_g p(g) prod_t P(step t | model, exp(w(window) * progress_g(cell))),  progress in 100 km
  Aims are clusters of the farthest points of the training trips, by trip type. All kinds have the same aims, shares and number
  of weights (one per window of days and trip type), so only the geometry differs. The gain of either over its base model only says
  that trips differ; the comparison of the two says how they steer. A step is scored with the aims as known BEFORE it, simulated
  trips draw their aim from the shares.

Config (destination yaml)::

    trip_goals:
      near_km: 300            # a track ending closer to home than this has returned
      goals: 8
      kinds: [goal, course, course_reset]     # without it: [goal, heading]
      course_from: 12         # day on which course_reset takes its course again
      days: [12, 30, 60, 120, 180]       # ends of the windows of the aim weights (and of the reading)
      regions: {mexico: {lat: [0, 31]}}  # colonies read together; all others are called ``other``
      types: {"0": short, "1": long}
      read: {animal: [{model: m, reference: r, check: {short: 30, long: 60}}, ...]}
                              # also ``region: mexico`` or ``window: 30-60`` (30-inf): step is read there; without ``check`` step alone decides

summary writes, with intervals over animals:
  plan_timing.csv, plan_timing_trips.csv   does the date of return follow the date of departure? slope 0 = fixed date, 1 = fixed length
  plan_steps.csv    score and mean move by window, trip type and region     plan_trips.csv   simulated trips by day and type
  plan_summary.json per comparison: step (gain of at least min_gain, interval above 0), closer (simulated trips closer on
                    the ``check`` day of every type, intervals above 0), home_error (error of the distance to home), passes
"""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np
import pandas as pd
import torch
from scipy.cluster.vq import kmeans2
from scipy.optimize import minimize

from . import departure as dp

TERMS = ("deadline:date", "deadline:length")
KINDS = ("goal", "heading", "course", "course_reset")
AGAIN = re.compile(r"course_day(\d+)$")
YEAR = 365.25


def km(la1, lo1, la2, lo2):
    return dp.km_chord(np.linalg.norm(dp.xyz(la1, lo1) - dp.xyz(la2, lo2), axis=-1))


def wrap(d):
    return (np.asarray(d, float) + YEAR / 2) % YEAR - YEAR / 2


# ---------------------------------------------------------------- dates of departure and return

def timing(s, step, near_km=300.0):
    """One row per trip (uid): type, animal, day of year of departure, length, returned (the track ends near home and not
    early), and the usual homeward speed (km per day) by type in .attrs."""
    s = s[s["rep"] == 0].sort_values("time_start")
    g = s.groupby("uid")
    a, z = g.first(), g.last()
    t = pd.DataFrame(dict(group=a["group_id"].astype(str), pm=(a["pm"] > 0.5).astype(int), trip_year=a["trip_year"],
                          home_lat=a["home_lat"], home_lon=a["home_lon"]))
    dep = pd.to_datetime(a["time_start"]) - pd.to_timedelta(a["trip_day"], unit="D")
    t["depart"] = dep.dt.day_of_year + dep.dt.hour / 24
    t["length"] = z["trip_day"] + step
    t["end_km"] = km(z["lat2"], z["lon2"], z["home_lat"], z["home_lon"])
    q = s.assign(end=s["trip_day"] + step, h=km(s["lat2"], s["lon2"], s["home_lat"], s["home_lon"]))
    far = q.loc[q.groupby("uid")["h"].idxmax()].set_index("uid")
    t["far_km"], t["far_lat"], t["far_lon"], t["far_day"] = far["h"], far["lat2"], far["lon2"], far["end"]
    near = t["end_km"] <= near_km
    usual = t[near].groupby("pm")["length"].median()
    t["returned"] = near & (t["length"] >= 0.5 * t["pm"].map(usual).fillna(np.inf)) & (t["far_km"] > 2 * near_km)
    q = q.join(t[["far_km", "far_day"]], on="uid")
    q = q[(q["end"] >= q["far_day"]) & q["uid"].isin(t.index[t["returned"]])]
    home = q[q["h"] <= near_km].groupby("uid")[["end", "h"]].first()                # first arrival; time near home after it is not travel
    half = q[q["h"] >= 0.5 * q["far_km"]].groupby("uid")[["end", "h"]].last()
    half = half[half["end"] < home["end"].reindex(half.index)]
    one = ((half["h"] - home["h"]) / (home["end"] - half["end"])).dropna()
    v = {int(pm): float(x.median()) for pm, x in one.groupby(t["pm"].reindex(one.index))}
    t.attrs["speed"] = v
    t["length"] = (home["end"] + home["h"] / t["pm"].map(v).reindex(home.index)).reindex(t.index).fillna(t["length"])
    t["depart_from_usual"] = np.nan
    for pm, r in t.groupby("pm"):
        w = np.exp(2j * np.pi * r["depart"].to_numpy() / YEAR).mean()
        t.loc[r.index, "depart_from_usual"] = wrap(r["depart"] - np.angle(w) / (2 * np.pi) * YEAR)
    return t


def settings(c):
    return c.get("trip_goals") or {}


class Deadline:
    """{uid: (bins, W)} of one deadline term, in units of 10 days; filled when asked for."""

    def __init__(self, P, term):
        o = settings(P.c)
        self.P, self.kind, self._d = P, term.split(":")[1], {}
        t = self.t = timing(P.s, P.step, float(o.get("near_km", 300)))
        tr = set(P.s["uid"].iloc[P.tr])
        # the usual date of departure and the speed come from training trips only
        q = timing(P.s[P.s["uid"].isin(tr)], P.step, float(o.get("near_km", 300)))
        self.v, self.R = q.attrs["speed"], q[q["returned"]]
        for pm in np.unique(P.pm):
            n = int((self.R["pm"] == pm).sum())
            if n < 10 or not self.v.get(int(pm), 0) > 0:
                raise SystemExit(f"STOP: {term}: only {n} training trips of type {pm} that return, or no approach to home")
        print(f"{term}: {len(self.R)} training trips return, speed home " + ", ".join(f"type {a}: {b:.0f} km per day" for a, b in self.v.items()), flush=True)
        self.ref = {int(pm): float((r["depart"] - r["depart_from_usual"]).iloc[0]) for pm, r in q.groupby("pm")}
        self.R = self.R.assign(rel=[float(wrap(a - self.ref[p])) for a, p in zip(self.R["depart"], self.R["pm"])])

    def __contains__(self, u):
        return u in self.t.index

    def get(self, u, other=None):
        return self[u] if u in self else other

    def __getitem__(self, u):
        if u not in self._d:
            P, r = self.P, self.t.loc[u]
            pm = int(r["pm"])
            q = self.R[(self.R["pm"] == pm) & (self.R["group"] != r["group"])]
            R = q["length"].to_numpy(float)
            if self.kind == "date":
                R = R + q["rel"].to_numpy(float) - float(wrap(r["depart"] - self.ref[pm]))
            x = np.arange(0.0, P.nb * P.step + 400.0)
            late = np.maximum(x[:, None] - R[None], 0).mean(1) / 10
            home = km(P.lat, P.lon, r["home_lat"], r["home_lon"]) / self.v[pm]
            now = (np.arange(P.nb) + 1) * P.step
            self._d[u] = np.interp(now[:, None] + home[None], x, late).astype(np.float16)
        return self._d[u]


# ---------------------------------------------------------------- aims

def aim_windows(c):
    d = [float(x) for x in settings(c).get("days", [12, 30, 60, 120, 180])]
    return list(zip([0.0] + d, d + [np.inf]))


class Aims:
    """Progress of a move towards every aim of its trip type (100 km), as a place or along a compass course."""

    def __init__(self, P, kind):
        day = AGAIN.match(kind)
        if kind not in KINDS and not day:
            raise SystemExit(f"STOP: aims are {KINDS} and course_day<D>, not {kind}")
        o = settings(P.c)
        self.P, self.kind, self.G = P, kind, int(o.get("goals", 8))
        t = self.t = timing(P.s, P.step, float(o.get("near_km", 300)))
        tr = t[t.index.isin(set(P.s["uid"].iloc[P.tr]))]
        self.goals, self.share = {}, {}
        for pm in np.unique(P.pm):
            q = tr[(tr["pm"] == pm)]
            q = q[q["length"] >= 0.5 * q["length"].median()]        # the farthest point of a short piece is not its aim
            if len(q) < 3 * self.G:
                raise SystemExit(f"STOP: {len(q)} training trips of type {pm} for {self.G} aims")
            c, lab = kmeans2(dp.xyz(q["far_lat"], q["far_lon"]), self.G, minit="++", seed=int(P.cfg.get("seed", 0)) + 1, iter=50)
            n = np.bincount(lab, minlength=self.G)
            c = np.where(n[:, None] > 0, c, dp.xyz(q["far_lat"], q["far_lon"])[: self.G])
            c = c / np.linalg.norm(c, axis=1, keepdims=True)
            self.goals[int(pm)] = np.stack([np.degrees(np.arcsin(c[:, 2])), np.degrees(np.arctan2(c[:, 1], c[:, 0]))], 1)
            self.share[int(pm)] = (n + 1) / (n + 1).sum()
        self.to_goal = {pm: np.stack([km(P.lat, P.lon, a, b) for a, b in g]) / 100 for pm, g in self.goals.items()}
        self.day = (np.arange(P.nb) + 0.5) * P.step
        w = aim_windows(P.c)
        self.win = np.array([next(i for i, (lo, hi) in enumerate(w) if lo <= d < hi) for d in self.day])
        self.nw = len(w)
        self.again = self.day >= (float(day.group(1)) if day else float(o.get("course_from", 12)) if kind == "course_reset" else np.inf)     # by day bin

    def course(self, pm, lat, lon):
        """(n, aims) compass course (rad) from these places to the aims."""
        from .destination_reward import bearing
        g, la, lo = self.goals[pm], np.asarray(lat, float)[:, None], np.asarray(lon, float)[:, None]
        if self.kind == "heading":
            return bearing(la, lo, g[None, :, 0], g[None, :, 1])[1]
        up = [np.arctanh(np.sin(np.radians(x))) for x in (g[None, :, 0], la)]      # rhumb line: straight on a Mercator map
        return np.arctan2(np.radians((g[None, :, 1] - lo + 180) % 360 - 180), up[0] - up[1])

    def progress(self, pm, g, la, lo, cell, course=None):
        """(n, C) for the aim g (one number, or one per row); cell: model cells."""
        P = self.P
        if self.kind == "goal":
            m = self.to_goal[pm]
            at = km(la, lo, self.goals[pm][g, 0], self.goals[pm][g, 1]) / 100
            return at[:, None] - (m[g][cell] if np.ndim(g) == 0 else m[np.asarray(g)[:, None], cell])
        north = (P.lat[cell] - la[:, None]) * dp.KM / 100
        east = (P.lon[cell] - lo[:, None]) * dp.KM / 100 * np.cos(np.radians(la))[:, None]
        return north * np.cos(course)[:, None] + east * np.sin(course)[:, None]


class Layer:
    """Aim weights on the finished model m (weights x), for the steps idx."""

    def __init__(self, P, A, m, x, idx):
        self.P, self.A = P, A
        d = m.prepare(np.asarray(idx))
        with torch.no_grad():
            z = torch.as_tensor(x, dtype=torch.float32, device=P.dev)
            p, n = m.unpack(z), len(d["obs"])
            U = m.value_maps(p["th"]) if m.nf else None
            lg = torch.cat([m.logits(p, d, U, a, min(a + 8192, n)) for a in range(0, n, 8192)])
            le = lg.gather(1, d["obs"][:, None, None].expand(-1, 1, lg.shape[2]))[:, 0]
            pr = m.filter(p, d, le) if m.own else torch.zeros_like(le)
        self.lg, self.pr, self.idx = lg, pr, d["idx"]
        self.cell, self.obs, self.w = d["cand"], d["obs"], d["w"]
        s = self.s = P.s.iloc[self.idx]
        self.pm, self.b = P.pm[self.idx], P.bin[self.idx]
        self.trip = pd.factorize(s["uid"].astype(str) + "|" + s["rep"].astype(str))[0]
        la, lo, c = s["lat"].to_numpy(float), s["lon"].to_numpy(float), self.cell.cpu().numpy()
        fa, fo = s["home_lat"].to_numpy(float).copy(), s["home_lon"].to_numpy(float).copy()
        i = np.flatnonzero(A.again[self.b])
        if len(i):                                                # from the first step of the trip on or after that day
            q = pd.DataFrame(dict(trip=self.trip[i], t=s["time_start"].to_numpy()[i], la=la[i], lo=lo[i])).sort_values("t", kind="stable")
            q = q.groupby("trip")[["la", "lo"]].first().loc[self.trip[i]]
            fa[i], fo[i] = q["la"].to_numpy(), q["lo"].to_numpy()
        F = np.zeros((A.G, *c.shape), np.float32)
        for pm in np.unique(self.pm):
            i = np.flatnonzero(self.pm == pm)
            co = A.course(int(pm), fa[i], fo[i])
            for g in range(A.G):
                F[g, i] = A.progress(int(pm), g, la[i], lo[i], c[i], co[:, g])
        self.F = torch.as_tensor(F, device=P.dev)

    @torch.no_grad()
    def steps(self, W, slope=False, moves=None):
        """(steps, aims) log probability of the observed cell; with slope its derivative by the weight of the step; with moves
        = (north, east) of the candidate cells (km) the expected moves."""
        v = torch.as_tensor(W[self.pm, self.A.win[self.b]], dtype=torch.float32, device=self.P.dev)
        L, D, M, n = [], [], [], len(self.obs)
        for g in range(self.A.G):
            l1, d1, m1 = [], [], []
            for a in range(0, n, 8192):
                k = slice(a, min(a + 8192, n))
                f, o = self.F[g, k], self.obs[k, None]
                u = self.lg[k] + (v[k, None] * f)[..., None]
                Z = torch.logsumexp(u, 1)
                fo = f.gather(1, o)
                h = self.pr[k] + self.lg[k].gather(1, o[..., None].expand(-1, 1, u.shape[2]))[:, 0] + v[k, None] * fo - Z
                l1.append(torch.logsumexp(h, 1))
                if slope or moves is not None:
                    q = torch.exp(u - Z[:, None])
                if slope:
                    d1.append((h.softmax(1) * (fo - (q * f[..., None]).sum(1))).sum(1))
                if moves is not None:
                    q = (q * self.pr[k].exp()[:, None]).sum(2)
                    m1.append(torch.stack([(q * x[k]).sum(1) for x in moves], 1))
            L.append(torch.cat(l1))
            D.append(torch.cat(d1) if slope else None)
            M.append(torch.cat(m1) if moves is not None else None)
        return (torch.stack(L, 1).double().cpu().numpy(), torch.stack(D, 1).double().cpu().numpy() if slope else None,
                torch.stack(M, 1).double().cpu().numpy() if moves is not None else None)

    def fit(self, l2=1.0):
        """Weights (types, windows) and shares of the aims (types, aims), maximum likelihood of whole trips."""
        A, nt = self.A, self.trip.max() + 1
        w = self.w.cpu().numpy().astype(float)
        tp = np.zeros(nt, int)
        tp[self.trip] = self.pm
        cw = np.bincount(self.trip, w) / np.bincount(self.trip)     # copies of a trip share one vote
        kinds = sorted(A.goals)
        sh = (max(kinds) + 1, A.nw)
        p0 = np.log(np.stack([A.share.get(i, np.full(A.G, 1 / A.G)) for i in range(sh[0])]))

        def loss(x):
            W, a = x[:sh[0] * sh[1]].reshape(sh), x[sh[0] * sh[1]:].reshape(p0.shape)
            lp = a - np.logaddexp.reduce(a, axis=1, keepdims=True)
            L, D, _ = self.steps(W, slope=True)
            S = np.stack([np.bincount(self.trip, L[:, g], nt) for g in range(A.G)], 1) + lp[tp]
            t = np.logaddexp.reduce(S, axis=1)
            r = np.exp(S - t[:, None])
            gW = np.zeros(sh)
            np.add.at(gW, (self.pm, A.win[self.b]), ((r * cw[:, None])[self.trip] * D).sum(1))
            ga = np.zeros_like(p0)
            np.add.at(ga, tp, cw[:, None] * (r - np.exp(lp)[tp]))
            n = w.sum()
            f = -(cw * t).sum() + 0.5 * l2 * (W ** 2).sum() + 0.5 * l2 * ((a - p0) ** 2).sum()
            return f / n, np.r_[(-gW + l2 * W).ravel(), (-ga + l2 * (a - p0)).ravel()] / n
        o = minimize(loss, np.r_[np.full(sh[0] * sh[1], 0.05), p0.ravel()], jac=True, method="L-BFGS-B", options=dict(maxiter=200, ftol=1e-9, gtol=1e-6))
        W, a = o.x[:sh[0] * sh[1]].reshape(sh), o.x[sh[0] * sh[1]:].reshape(p0.shape)
        return W, a - np.logaddexp.reduce(a, axis=1, keepdims=True), dict(converged=bool(o.success), iterations=int(o.nit), nll=float(o.fun))

    def score(self, W, lp):
        """Per step: log probability with the aims known before it, expected move to north and east (km), largest aim share."""
        P, s, c = self.P, self.s, self.cell
        La, Lo = (torch.as_tensor(v, dtype=torch.float32, device=P.dev)[c] for v in (P.lat, P.lon))
        la, lo = (torch.as_tensor(s[x].to_numpy(np.float32), device=P.dev)[:, None] for x in ("lat", "lon"))
        mv = ((La - la) * dp.KM, (Lo - lo) * dp.KM * torch.cos(torch.deg2rad(la)))
        L, _, M = self.steps(W, moves=mv)
        q = np.zeros_like(L)
        for i in pd.Series(np.arange(len(s))).groupby(self.trip).groups.values():
            i = np.asarray(i)
            i = i[np.argsort(s["time_start"].to_numpy()[i], kind="stable")]
            x = lp[self.pm[i[0]]] + np.r_[np.zeros((1, L.shape[1])), np.cumsum(L[i], 0)[:-1]]
            q[i] = x - np.logaddexp.reduce(x, axis=1, keepdims=True)
        e = np.exp(q)
        return np.logaddexp.reduce(q + L, axis=1), (e * M[..., 0]).sum(1), (e * M[..., 1]).sum(1), e.max(1)


def tilt(A, W, lp, trips, n, seed):
    """Function for destination_reward.walk: every simulated trip draws an aim and keeps it."""
    rng = np.random.default_rng(seed + 77)
    f = pd.DataFrame([t.iloc[0] for t in trips])
    pm = np.repeat((f["pm"].to_numpy(float) > 0.5).astype(int), n)
    g = np.array([rng.choice(A.G, p=np.exp(lp[k])) for k in pm])
    hl, ho = (np.repeat(f[c].to_numpy(float), n) for c in ("home_lat", "home_lon"))
    co = np.zeros(len(pm))
    for k in np.unique(pm):
        i = pm == k
        co[i] = A.course(int(k), hl[i], ho[i])[np.arange(i.sum()), g[i]]

    old = np.ones(len(pm), bool)                                  # still on the course from home

    def add(i, la, lo, cell, b):
        out = np.zeros(cell.shape)
        for k in np.unique(pm[i]):
            j = np.flatnonzero((pm[i] == k) & old[i] & A.again[b])
            co[i[j]] = A.course(int(k), la[j], lo[j])[np.arange(len(j)), g[i[j]]]
            old[i[j]] = False
        for k in np.unique(pm[i]):
            j = np.flatnonzero(pm[i] == k)
            out[j] = W[k, A.win[b[j]]][:, None] * A.progress(int(k), g[i][j], la[j], lo[j], cell[j], co[i][j])
        return out
    return add


def aim(cfg, k, split, fold, base, kinds=None):
    from . import destination_reward as dr
    c, od = cfg["destination"], dr.model_dir(cfg, k, split, fold)
    sp = dr.specs(cfg, split, k)
    if base not in sp:
        raise SystemExit(f"STOP: no model {base} for {split}, {k} states")
    src = os.path.join(od, base + ".npz")
    if not os.path.exists(src):
        raise SystemExit(f"STOP: not fitted yet: {src}")
    names = {x: f"{base}_aim_{x}" for x in kinds or settings(c).get("kinds") or KINDS[:2]}
    done = {x: os.path.join(od, n + ".sim.parquet") for x, n in names.items()}
    todo = [x for x in names if not (os.path.exists(done[x]) and os.path.getmtime(done[x]) > os.path.getmtime(src))]
    if not todo:
        print(f"exists: aims on {base} in {od}")
        return
    P = dr.Problem(cfg, k, split, fold)
    q, info = np.load(src), dr.test_info(P)
    m = dr.Model(P, sp[base], float(q["gamma"]), q["scale"])
    trips = dr.stretches(P, int(c["simulate"]["min_steps"]))
    n, seed = int(c["simulate"]["n"]), 100 * fold + int(cfg.get("seed", 0))
    ref = pd.read_parquet(os.path.join(od, base + ".parquet")).set_index("stratum_id")
    for x in todo:
        A, p = Aims(P, x), os.path.join(od, names[x])
        W, lp, rep = Layer(P, A, m, q["z"], P.tr).fit(float(settings(c).get("l2", 1.0)))
        if not rep["converged"]:
            print(f"WARNING: {names[x]} did not converge in {rep['iterations']} iterations")
        T = Layer(P, A, m, q["z"], P.te)
        logp, no, ea, top = T.score(W, lp)
        o = info.loc[T.idx].copy()
        seen = ref.loc[o["stratum_id"]]
        o = o.assign(north_km=no, east_km=ea, north_seen=seen["north_seen"].to_numpy(), east_seen=seen["east_seen"].to_numpy(),
                     model=names[x], logp=logp, fold=fold, gamma=m.gamma, converged=rep["converged"], aim_share=top)
        dr.save(p + ".npz", weights=W, log_share=lp, windows=np.array(aim_windows(c)), types=np.array(sorted(A.goals)),
                goals=np.stack([A.goals[i] for i in sorted(A.goals)]), nll=rep["nll"], converged=rep["converged"])
        o.to_parquet(p + ".tmp", index=False)
        os.replace(p + ".tmp", p + ".parquet")
        print(f"{names[x]}: held out {logp.mean():.4f} per step, base {ref['logp'].mean():.4f}; weights by window "
              + "; ".join(f"type {i}: " + " ".join(f"{v:+.2f}" for v in W[i]) for i in sorted(A.goals)), flush=True)
        path = dr.walk(P, m, q["z"], trips, n, seed, tilt(A, W, lp, trips, n, seed))
        dr.judge(P, path, trips, c["simulate"]["days"], None).assign(model=names[x], fold=fold).to_parquet(done[x] + ".tmp", index=False)
        os.replace(done[x] + ".tmp", done[x])


# ---------------------------------------------------------------- reading

def read_timing(cfg, n):
    """Slope of the date of return on the date of departure, by trip type, with an interval over animals."""
    from . import run_cell_reward as rc
    o = settings(cfg["destination"])
    t = timing(rc.Data(cfg).s, float(cfg["step_h"]) / 24, float(o.get("near_km", 300)))
    t["return_from_usual"] = t["depart_from_usual"] + t["length"]
    rows, rng = [], np.random.default_rng(0)
    for pm, q in t[t["returned"]].groupby("pm"):
        x, y, g = q["depart_from_usual"].to_numpy(), q["return_from_usual"].to_numpy(), pd.factorize(q["group"])
        if len(g[1]) < 10 or x.std() < 1e-6:
            continue
        w = rng.multinomial(len(g[1]), np.ones(len(g[1])) / len(g[1]), n)[:, g[0]].astype(float)
        w = np.vstack([np.ones(len(x)), w])
        mx, my = (w @ x) / w.sum(1), (w @ y) / w.sum(1)
        b = ((w * (x - mx[:, None]) * (y - my[:, None])).sum(1)) / np.maximum((w * (x - mx[:, None]) ** 2).sum(1), 1e-9)
        lo, hi = np.quantile(b[1:], [.025, .975])
        rows.append(dict(pm=int(pm), trips=len(q), animals=len(g[1]), slope=b[0], low=lo, high=hi, length_days=q["length"].median(),
                         sd_departure=x.std(), sd_return=y.std(), sd_length=q["length"].std(), homeward_km_per_day=t.attrs["speed"].get(int(pm)),
                         reads="fixed date" if hi < 0.5 else "fixed length" if lo > 0.5 else "not decided"))
    return pd.DataFrame(rows), t.reset_index()


def home_errors(z, m, ref, rng, n):
    a, b = (z[(z["model"] == x) & (z["day"] > 0)].set_index(["uid", "day"]) for x in (m, ref))
    i = a.index.intersection(b.index)
    a, b, rows = a.loc[i].reset_index(), b.loc[i].reset_index(), []
    for (pm, day), q in a.groupby(["pm", "day"]):
        r, g = b.loc[q.index], pd.factorize(q["group"])
        if len(g[1]) < 5:
            continue
        w = np.vstack([np.ones(len(g[1])), rng.multinomial(len(g[1]), np.ones(len(g[1])) / len(g[1]), n)])[:, g[0]]
        x, y = ((w @ v["home_error_km"].to_numpy(float)) / w.sum(1) for v in (q, r))
        d = np.abs(y) - np.abs(x)
        rows.append(dict(trips=float(pm), day=int(day), home_error_km=x[0], home_error_reference_km=y[0], home_smaller_km=d[0],
                         home_smaller_low=np.quantile(d[1:], .025), home_smaller_high=np.quantile(d[1:], .975)))
    return pd.DataFrame(rows, columns=["trips", "day", "home_error_km", "home_error_reference_km", "home_smaller_km", "home_smaller_low",
                                       "home_smaller_high"]).astype({"trips": object})      # joined with read_trips, which also has "all"


def region(home, regions):
    la = float(str(home).split()[0])
    return next((k for k, v in (regions or {}).items() if v["lat"][0] <= la < v["lat"][1]), "other")


def summary(cfg, suffix=""):
    from . import destination_reward as dr
    c, n = cfg["destination"], int((cfg.get("bootstrap") or {}).get("n", 2000))
    o, least = settings(c), float(cfg.get("min_gain", 1e-3))
    types = {float(a): b for a, b in (o.get("types") or {"0": "short", "1": "long"}).items()}
    wins, steps, trips, res, weights = aim_windows(c), [], [], {}, []
    for split, pairs in (o.get("read") or {}).items():
        for k in c["states"]:
            dirs = [dr.model_dir(cfg, k, split, f) for f in range(int(cfg["splits"][split]["folds"]))]
            have, sim = {}, []
            for m in dict.fromkeys(x for r in pairs for x in (r["model"], r["reference"])):
                p = [os.path.join(d, m + ".parquet") for d in dirs]
                if not all(os.path.exists(x) for x in p):
                    print(f"WARNING: {k} states, {split}: folds missing for {m}; left out")
                    continue
                q = have[m] = pd.concat([pd.read_parquet(x) for x in p]).set_index("stratum_id").sort_index()
                q["trip_day"] = (np.floor(q["trip_day"] / (float(cfg["step_h"]) / 24)) + 0.5) * float(cfg["step_h"]) / 24
                q["home"] = q["home"].map({h: region(h, o.get("regions")) for h in q["home"].unique()})
                for f, d in enumerate(dirs):
                    if "_aim_" in m:
                        y = np.load(os.path.join(d, m + ".npz"))
                        weights += [dict(states=k, split=split, model=m, fold=f, trips=types.get(float(t), t), window=f"{lo:g}-{hi:g}", weight=y["weights"][t, i])
                                    for t in y["types"] for i, (lo, hi) in enumerate(y["windows"])]
            for d in dirs:
                f = [os.path.join(d, "simulated.parquet")] + [os.path.join(d, m + ".sim.parquet") for m in have if "_aim_" in m]
                sim += [pd.read_parquet(x) for x in f if os.path.exists(x)]
            sim = pd.concat(sim, ignore_index=True) if sim else pd.DataFrame(dict(model=[]))
            for r in pairs:
                m, ref, check = r["model"], r["reference"], r.get("check") or {}
                if m not in have or ref not in have:
                    continue
                a, b = have[m], have[ref]
                i = a.index.intersection(b.index)
                if len(i) < len(a.index.union(b.index)):
                    print(f"WARNING: {m} and {ref}: {len(a.index.union(b.index)) - len(i)} steps are not in both")
                a, b, rng, key = a.loc[i], b.loc[i], np.random.default_rng(0), dict(states=k, split=split, model=m, reference=ref)
                every = [(0.0, np.inf)] + wins
                if r.get("window"):                              # also one that joins several windows, e.g. 30-inf
                    w = tuple(float(y) for y in str(r["window"]).split("-"))
                    every += [w] if w not in every else []
                x = pd.DataFrame(dp.read_steps(b, a, every, rng, n))
                x["trips"] = x["trips"].map(lambda v: types.get(v, v))
                steps.append(x.assign(**key))
                f = x[(x["window"] == (r.get("window") or "0-inf")) & (x["trips"] == "all") & (x["home"] == (r.get("region") or "all"))]
                if f.empty:
                    print(f"WARNING: {m} and {ref}: under 5 animals in region {r.get('region')}, window {r.get('window')}")
                    continue
                f = f.iloc[0]
                v = dict(step=bool(f.score_low > 0 and f.score_gain >= least), step_gain=[round(float(y), 4) for y in (f.score_gain, f.score_low, f.score_high)])
                if {m, ref} <= set(sim["model"]):
                    t = pd.DataFrame(dp.read_trips(sim, m, ref, rng, n)).merge(home_errors(sim, m, ref, rng, n), on=["trips", "day"], how="left")
                    t["trips"] = t["trips"].map(lambda y: types.get(y, y))
                    trips.append(t.assign(**key))
                    v["closer_km"], v["home_error_km"], ok = {}, {}, []
                    for y, day in check.items():                 # a day without simulated trips of the type does not count as passed
                        q = t[(t["trips"] == y) & (t["day"] == int(day))]
                        if len(q):
                            q = q.iloc[0]
                            v["closer_km"][f"{y} day {day}"] = [round(float(h), 1) for h in (q.closer_km, q.closer_low, q.closer_high)]
                            v["home_error_km"][f"{y} day {day}"] = [round(float(h)) for h in (q.home_error_reference_km, q.home_error_km)]
                            ok.append(q.closer_low > 0)
                    v["closer"] = bool(len(ok) == len(check) > 0 and all(ok))
                v["passes"] = bool(v["step"] and (not check or v.get("closer", False)))
                where = "".join(f", {y} {r[y]}" for y in ("region", "window") if r.get(y))
                res.setdefault(f"{split}: {m} over {ref}{where}", {})[str(k)] = v
    if not steps:
        raise SystemExit("STOP: no comparison has both models finished")
    od, first = c["out_dir"], ["states", "split", "model", "reference"]
    tm, each = read_timing(cfg, n)
    tabs = dict(steps=pd.concat(steps, ignore_index=True), timing=tm, timing_trips=each)
    if trips:
        tabs["trips"] = pd.concat(trips, ignore_index=True)
    if weights:
        tabs["aim_weights"] = pd.DataFrame(weights)
    for x, t in tabs.items():
        f = [q for q in first if q in t]
        t[f + [q for q in t if q not in f]].to_csv(os.path.join(od, f"plan_{x}{suffix}.csv"), index=False, float_format="%.5f")
    out = {q: dict(holds_on="every level" if len(v) == len(c["states"]) and all(y["passes"] for y in v.values())
                   else "no level" if not any(y["passes"] for y in v.values()) else "some levels", levels=v) for q, v in res.items()}
    p = os.path.join(od, f"plan_summary{suffix}.json")
    with open(p + ".tmp", "w") as f:
        json.dump(dict(results=out, timing=tm.to_dict("records"), min_gain=least, created=dr.now_utc(), code_versions=dr.code_versions()), f, indent=1)
    os.replace(p + ".tmp", p)
    pd.set_option("display.width", 220)
    print(tm.round(2).to_string(index=False))
    for q, v in out.items():
        print(f"{q}: {v['holds_on']}")
        for k, y in v["levels"].items():
            print(f"  {k} states: step {y['step_gain']}, closer {y.get('closer_km')}, distance to home off by (before, after) {y.get('home_error_km')}")


def main(argv=None):
    from . import destination_reward as dr
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["aim", "summary"])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--states", type=int, default=3)
    ap.add_argument("--split", default="animal")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--base", help="aim: the finished model that gets the layer")
    ap.add_argument("--kinds", nargs="+", help="aim: these kinds instead of trip_goals.kinds")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args(argv)
    if os.environ.get("OMP_NUM_THREADS"):
        torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    cfg = dr.load(a.yaml)
    if a.stage == "summary":
        return summary(cfg, a.suffix)
    if not a.base:
        raise SystemExit("STOP: aim needs --base")
    aim(cfg, a.states, a.split, a.fold, a.base, a.kinds)


if __name__ == "__main__":
    main()
