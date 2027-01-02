"""
Views of the environment at the cells an animal can move to, for the models on map cells (destination_reward): the same ocean
described in different ways, each entered as reward terms of every step. Read together, not as rivals for one best score
(environment_views does the same for the models on drawn cells).

Config (``views`` in the destination yaml; a model uses one with the term ``view:<name>``)::

    views:
      ocean:       {cells: ocean}                                   # value in the cell: every variable of the cell file
      ocean_wy:    {of: ocean, wrong_year: true}                    # the same from the scene of the wrong year (t_wrong)
      ocean_path:  {cells: ocean, where: path, path_points: 5}      # mean along the straight move from here to the cell
      fronts:      {cells: ocean, columns: [sst, adt], where: none, gradient: true}
      memory:      {cells: ocean, columns: [sst], where: none, memory: {half_life_steps: 3}}
      encoder:     {cells: sitfuse, columns: ["emb_*"]}             # SIT-FUSE encoder output (environment.point_cells)
      soft_states: {cells: sitfuse, columns: ["head_*"]}            # its cluster probabilities, the soft version of the label

      fronts_mean: {of: fronts, average: {days: 15}, until_day: 12} # the average of other years, only in the first 12 days

``average``: every scene is replaced by the mean of the scenes of OTHER years within ``days`` of its day of the year: what an
animal could know without seeing this year's ocean. ``until_day``: the features are 0 from this day of the trip on (middle of the
day bin), so the view describes the departure only. ``from_day``: 0 before this day; with both, a window of its own weights.
``cells`` names a file of ``cells`` in the reward yaml (cell_stack or point_cells layout); ``columns``: names or patterns, all
by default. ``of`` copies another view; its own keys win.

Features, in this order::

    <c>            where: end (default)  value in the cell
    path:<c>       where: path           mean of the cells passed on the straight line to the cell (path_points points,
                                         the last one in the cell; points on land or outside the map are left out)
    front:<c>      gradient: true        size of the gradient in the cell (per 100 km): fronts and edges
    uphill:<c>     gradient: true        gradient in the animal's cell along the direction to the cell: does it move
                                         towards more of <c>? (0 for staying)
    familiar:<c>   memory                -(value in the cell - m)^2, m = mean of <c> where the animal was at the start of
                                         this and the earlier steps of the run, each in its own scene, weights halving every
                                         half_life_steps: does it seek what it has just had?

Only conditions known before the step are used: the scene of the step start (column t of the steps) and earlier positions.
The variables are standardised over the scenes of the training steps, every feature then over the candidate cells of
training steps (up to 4000), so weights are comparable within a view. A scene missing from a view's file gives zeros and
a warning with the share of steps concerned.
"""
from __future__ import annotations

import fnmatch

import numpy as np

KM_PER_DEG = 111.195


def sd1(x):
    x = np.asarray(x, float)
    return np.where(np.isfinite(x) & (x > 1e-9), x, 1.0)


def resolve(views):
    """Views with ``of`` filled in."""
    out = {}

    def one(n, seen=()):
        if n in out:
            return out[n]
        if n not in views:
            raise SystemExit(f"STOP: unknown view {n}")
        v = dict(views[n])
        if v.get("of"):
            if v["of"] in seen:
                raise SystemExit(f"STOP: views refer to each other: {n}")
            b = dict(one(v.pop("of"), seen + (n,)))
            b.update(v)
            v = b
        out[n] = v
        return v

    for n in views:
        one(n)
    return out


def pick(names, columns):
    names = [str(x) for x in names]
    if not columns:
        return list(range(len(names)))
    out = []
    for c in columns:
        hit = [i for i, x in enumerate(names) if fnmatch.fnmatchcase(x, str(c))]
        if not hit:
            print(f"WARNING: no column {c} in the cell file; left out")
        out += [i for i in hit if i not in out]
    if not out:
        raise SystemExit(f"STOP: none of the columns {columns} is in the cell file")
    return out


def gradients(X, g):
    """(T, cells, F) on the full grid -> north and east gradients per 100 km; one-sided at coasts, 0 without neighbours."""
    T, _, F = X.shape
    A = np.where(g.water[None, :, None], X, np.nan).reshape(T, g.ny, g.nx, F)
    dy = g.res * KM_PER_DEG
    dx = dy * np.cos(np.deg2rad(g.lat.reshape(g.ny, g.nx)[:, 0]))[None, :, None, None]

    def diff(lo, hi, mid, h):
        both = np.isfinite(lo) & np.isfinite(hi)
        return np.where(both, (hi - lo) / (2 * h), np.where(np.isfinite(hi), hi - mid, np.where(np.isfinite(lo), mid - lo, 0)) / h)

    pad = np.full((T, 1, g.nx, F), np.nan, np.float32)
    up, down = np.concatenate([pad, A[:, :-1]], 1), np.concatenate([A[:, 1:], pad], 1)      # row - 1 is north
    gn = diff(down, up, A, dy)
    pad = np.full((T, g.ny, 1, F), np.nan, np.float32)
    left, right = np.concatenate([pad, A[:, :, :-1]], 2), np.concatenate([A[:, :, 1:], pad], 2)
    ge = diff(left, right, A, dx)
    out = [np.nan_to_num(v * 100, nan=0.0).reshape(T, -1, F).astype(np.float32) for v in (gn, ge)]
    return out


class CellViews:
    """Features of the views at candidate cells (full-grid ids), for observed steps and simulated moves."""

    def __init__(self, views, cells, grid, steps, train, seed=0, step=None):
        self.spec, self.cells, self.g, self.s = resolve(views or {}), cells, grid, steps
        self.train = np.asarray(train)
        self.seed, self._f, self._sc, self._mem = int(seed), {}, {}, {}
        self.step = float(step) if step else None
        self.slat, self.slon = steps["lat"].to_numpy(float), steps["lon"].to_numpy(float)
        sc = self.g.cell(self.slat, self.slon)
        self.scell = np.where((sc >= 0) & self.g.water[np.clip(sc, 0, None)], sc, -1)

    def has(self, name):
        return name in self.spec

    def _col(self, v):
        return "t_wrong" if v.get("wrong_year") else "t"

    def _timed(self, name):
        return any(self.spec[name].get(x) is not None for x in ("from_day", "until_day"))

    def _on(self, name, day):
        """Does the view act on this day of the trip?"""
        v, day = self.spec[name], np.asarray(day)
        return (day >= float(v.get("from_day") or 0)) & (day < float(np.inf if v.get("until_day") is None else v["until_day"]))

    def _day(self, idx):
        d = self.s["trip_day"].to_numpy(float)[idx]
        return (np.floor(d / self.step) + 0.5) * self.step if self.step else d

    def average(self, X, t, days):
        """Mean of the scenes of other years at the same time of year; dates of the scenes from the steps that use them."""
        q = self.s.drop_duplicates("t").set_index("t")["time_start"].reindex(t)
        day, year = q.dt.dayofyear.to_numpy(float), q.dt.year.to_numpy(float)
        out, few = np.full_like(X, np.nan), 0
        for i in np.flatnonzero(np.isfinite(day)):
            d = np.abs(day - day[i])
            j = np.flatnonzero((np.minimum(d, 365.25 - d) <= days) & (year != year[i]))
            if not len(j):
                few += 1
                continue
            v = X[j]
            n = np.isfinite(v).sum(0)
            out[i] = np.where(n > 0, np.nansum(v, 0) / np.maximum(n, 1), np.nan)
        if few:
            print(f"WARNING: {few} scenes have no other year within {days:g} days of their date; their average is missing")
        return out

    def field(self, name):
        """Standardised fields of a view: dict(X, gn, ge, row (scene id -> row), names, cols)."""
        v = self.spec[name]
        key = (v["cells"], tuple(v.get("columns") or ()), self._col(v), bool(v.get("gradient")),
               float((v.get("average") or {}).get("days", 15)) if v.get("average") is not None else None)
        if key in self._f:
            return self._f[key]
        if v["cells"] not in self.cells:
            raise SystemExit(f"STOP: view {name}: cell file {v['cells']} missing")
        z = self.cells[v["cells"]]
        if tuple(z["shape"]) != (self.g.ny, self.g.nx):
            raise SystemExit(f"STOP: view {name}: the cells of {v['cells']} are not those of the model grid")
        cols = pick(z["names"], v.get("columns"))
        X = np.asarray(z["X"][:, :, cols], np.float32)
        t = np.asarray(z["t"]).astype(np.int64)
        row = {int(a): i for i, a in enumerate(t)}
        if key[4] is not None:
            if v.get("wrong_year"):
                raise SystemExit(f"STOP: view {name}: average and wrong_year exclude each other")
            X = self.average(X, t, key[4])
        used = np.isin(t, self.s[self._col(v)].to_numpy()[self.train])
        w = self.g.water
        ref = X[used][:, w] if used.any() else X[:, w]
        m, sd = np.nanmean(ref, (0, 1)), sd1(np.nanstd(ref, (0, 1)))
        X = np.nan_to_num((X - m) / sd, nan=0.0).astype(np.float32)
        f = dict(X=X, row=row, names=[str(z["names"][i]) for i in cols])
        if v.get("gradient"):
            f["gn"], f["ge"] = gradients(X, self.g)
        st = self.s[self._col(v)].to_numpy()
        miss = ~np.isin(st, t)
        if miss.any():
            print(f"WARNING: view {name}: {miss.mean():.1%} of the steps have no scene in {v['cells']}; their features are 0")
        self._f[key] = f
        return f

    def names(self, name):
        v, f = self.spec[name], self.field(name)
        w, out = v.get("where", "end"), []
        if w == "end":
            out += f["names"]
        elif w == "path":
            out += [f"path:{c}" for c in f["names"]]
        elif w != "none":
            raise SystemExit(f"STOP: view {name}: where must be end, path or none")
        if v.get("gradient"):
            out += [f"front:{c}" for c in f["names"]] + [f"uphill:{c}" for c in f["names"]]
        if v.get("memory"):
            out += [f"familiar:{c}" for c in f["names"]]
        if not out:
            raise SystemExit(f"STOP: view {name} has no feature")
        return out

    def rows(self, name, scenes):
        r = self.field(name)["row"]
        return np.array([r.get(int(t), -1) for t in np.asarray(scenes)], np.int64)

    # ---- raw features
    def raw(self, name, la, lo, cand, ok, scenes, mem=None, start=None, day=None):
        """(n, C, F) unscaled features. cand: full-grid ids (n, C); ok: usable; scenes: scene ids (n,); mem: (n, F) or None;
        start: full-grid cell of the animal (-1 = unknown); day: of the trip."""
        v, f = self.spec[name], self.field(name)
        r = self.rows(name, scenes)
        has = r >= 0
        if self._timed(name):
            if day is None:
                raise SystemExit(f"STOP: view {name}: from_day and until_day need the day of the trip")
            has = has & self._on(name, day)
        rr = np.clip(r, 0, None)
        c = np.clip(cand, 0, None)
        X, n, C = f["X"], *cand.shape
        F, out = X.shape[2], []
        w = v.get("where", "end")
        if w == "end":
            out.append(X[rr[:, None], c])
        elif w == "path":
            p = int(v.get("path_points", 5))
            fr = (np.arange(1, p + 1) / p)[None, None, :]
            clat, clon = self.g.lat[c][..., None], self.g.lon[c][..., None]
            pc = self.g.cell(la[:, None, None] + fr * (clat - la[:, None, None]), lo[:, None, None] + fr * (clon - lo[:, None, None]))
            good = (pc >= 0) & self.g.water[np.clip(pc, 0, None)]
            pc = np.where(good, pc, c[..., None])                        # the cell itself where a point is on land
            vals = X[rr[:, None, None], pc]                              # (n, C, p, F)
            out.append(vals.mean(2))
        if v.get("gradient"):
            gn, ge = f["gn"], f["ge"]
            out.append(np.hypot(gn[rr[:, None], c], ge[rr[:, None], c]))
            s0 = np.clip(start, 0, None) if start is not None else np.zeros(n, int)
            known = (start >= 0) if start is not None else np.zeros(n, bool)
            a1, a2 = np.radians(la)[:, None], np.radians(self.g.lat[c])
            dl = np.radians(self.g.lon[c] - lo[:, None])
            b = np.arctan2(np.sin(dl) * np.cos(a2), np.cos(a1) * np.sin(a2) - np.sin(a1) * np.cos(a2) * np.cos(dl))
            d = np.hypot((self.g.lat[c] - la[:, None]) * KM_PER_DEG, (self.g.lon[c] - lo[:, None]) * KM_PER_DEG * np.cos(a1))
            u = gn[rr, s0][:, None] * np.cos(b)[..., None] + ge[rr, s0][:, None] * np.sin(b)[..., None]
            out.append(np.where((known[:, None] & (d > 1.0))[..., None], u, 0.0))
        if v.get("memory"):
            here = X[rr[:, None], c]
            m = np.zeros((n, F), np.float32) if mem is None else np.nan_to_num(mem)
            out.append(-(here - m[:, None]) ** 2)
        x = np.concatenate(out, 2).astype(np.float32)
        x[~has] = 0
        x[~ok] = 0
        return x

    # ---- scaling and observed steps
    def scale(self, name, cand_of):
        """mean and sd of every feature over the candidates of up to 4000 training steps. cand_of(idx) -> full-grid ids."""
        if name not in self._sc:
            s = self.s
            tr = self.train[s["rep"].to_numpy()[self.train] == 0] if "rep" in s else self.train
            if self._timed(name):                                 # scaled on the steps it acts on
                tr = tr[self._on(name, self._day(tr))]
            rng = np.random.default_rng(self.seed + 11)
            i = np.sort(rng.choice(tr, min(4000, len(tr)), replace=False)) if len(tr) else tr
            x = self._steps_raw(name, i, cand_of(i))
            ok = cand_of(i) >= 0
            q = x[ok]
            self._sc[name] = (q.mean(0) if len(q) else np.zeros(x.shape[2]), sd1(q.std(0)) if len(q) else np.ones(x.shape[2]))
        return self._sc[name]

    def memory(self, name):
        """(steps, F) remembered mean at every observed step: this and the earlier step starts of the run."""
        v = self.spec[name]
        if not v.get("memory"):
            return None
        if name in self._mem:
            return self._mem[name]
        f, s = self.field(name), self.s
        q = 0.5 ** (1.0 / float(v["memory"].get("half_life_steps", 3)))
        r = self.rows(name, s[self._col(v)].to_numpy())
        val = f["X"][np.clip(r, 0, None), np.clip(self.scell, 0, None)]
        val[(r < 0) | (self.scell < 0)] = np.nan
        o = np.lexsort((s["time_start"].to_numpy(), s["rep"].to_numpy() if "rep" in s else np.zeros(len(s)), s["uid"].to_numpy()))
        ss = s.iloc[o]
        rep = ss["rep"] if "rep" in ss else 0
        new = ((ss["uid"] != ss["uid"].shift()) | (rep != (ss["rep"].shift() if "rep" in ss else 0))
               | (ss["time_start"] != ss["time"].shift())).to_numpy()
        out = np.zeros((len(s), val.shape[1]), np.float32)
        S, N = np.zeros(val.shape[1]), np.zeros(val.shape[1])
        for j, i in enumerate(o):
            if new[j]:
                S[:], N[:] = 0, 0
            x = val[i]
            k = np.isfinite(x)
            S, N = q * S, q * N
            S[k] += x[k]
            N[k] += 1
            out[i] = np.where(N > 0, S / np.maximum(N, 1e-9), 0)
        self._mem[name] = out
        return out

    def _steps_raw(self, name, idx, cand):
        idx = np.asarray(idx)
        v = self.spec[name]
        mem = self.memory(name)
        return self.raw(name, self.slat[idx], self.slon[idx], cand, cand >= 0, self.s[self._col(v)].to_numpy()[idx],
                        None if mem is None else mem[idx], self.scell[idx], self._day(idx))

    def steps(self, name, idx, cand, cand_of):
        """(n, C, F) scaled features of observed steps idx; cand: full-grid ids (-1 = not usable)."""
        m, sd = self.scale(name, cand_of)
        x = (self._steps_raw(name, idx, cand) - m) / sd
        x[cand < 0] = 0
        if self._timed(name):
            x[~self._on(name, self._day(np.asarray(idx)))] = 0
        return x.astype(np.float32)

    def moves(self, name, la, lo, cand, ok, scenes, mem, cand_of, day=None):
        """The same for simulated positions; mem: (n, F) remembered means or None."""
        m, sd = self.scale(name, cand_of)
        st = self.g.cell(la, lo)
        st = np.where((st >= 0) & self.g.water[np.clip(st, 0, None)], st, -1)
        x = (self.raw(name, la, lo, cand, ok, scenes, mem, st, day) - m) / sd
        x[~ok] = 0
        if self._timed(name):
            x[~self._on(name, day)] = 0
        return x.astype(np.float32)

    def here(self, name, la, lo, scenes):
        """(n, F) values of the memory columns where simulated animals are (NaN = unknown), for the memory update."""
        f = self.field(name)
        r = self.rows(name, scenes)
        c = self.g.cell(la, lo)
        good = (r >= 0) & (c >= 0) & self.g.water[np.clip(c, 0, None)]
        x = f["X"][np.clip(r, 0, None), np.clip(c, 0, None)].astype(float)
        x[~good] = np.nan
        return x
