"""
Planning lattice: cells of a (coarsened) north-up environment grid with NatureNet's 9 actions.

Action a moves (d_row, d_col) = STEP[a] (rows grow southward, see grid_utils.ACTION_FROM_STEP). Moves that leave
the grid or enter a barrier cell become self-loops, so the lattice transition is a deterministic gather
``nbr[cell, a]``. Each cell carries an abstract state (SIT-FUSE cluster -> NatureNet abstract env state) taken as
the majority over the fine cells it covers; cells with no valid state get -1 (treated as barriers by default).
"""
from __future__ import annotations

import dataclasses
import json

import numpy as np

from naturenet.environment.grid_utils import ACTION_FROM_STEP, N_ACTIONS

STEP = np.zeros((N_ACTIONS, 2), np.int64)
for (_dr, _dc), _a in ACTION_FROM_STEP.items():
    STEP[_a] = (_dr, _dc)
R_EARTH_KM = 6371.0088


@dataclasses.dataclass
class Lattice:
    lon_min: float
    lat_max: float
    res: float                 # degrees per lattice cell
    ny: int
    nx: int
    state: np.ndarray          # (ny*nx,) abstract state per cell, -1 = none
    barrier: np.ndarray        # (ny*nx,) bool

    def __post_init__(self):
        self.state = np.asarray(self.state, np.int64).ravel()
        self.barrier = np.asarray(self.barrier, bool).ravel()
        self.n_cells = self.ny * self.nx
        self.nbr = self._neighbours()

    # geometry --------------------------------------------------------------------------------------------------
    def _neighbours(self):
        r, c = np.divmod(np.arange(self.n_cells), self.nx)
        rr = r[:, None] + STEP[None, :, 0]
        cc = c[:, None] + STEP[None, :, 1]
        inside = (rr >= 0) & (rr < self.ny) & (cc >= 0) & (cc < self.nx)
        tgt = np.where(inside, rr * self.nx + cc, np.arange(self.n_cells)[:, None])
        blocked = self.barrier[np.clip(tgt, 0, self.n_cells - 1)]
        return np.where(blocked, np.arange(self.n_cells)[:, None], tgt).astype(np.int64)

    def blocked_moves(self):
        """(n_cells, 9) True where a non-stay action is converted to a self-loop (boundary or barrier)."""
        b = self.nbr == np.arange(self.n_cells)[:, None]
        b[:, 0] = False
        return b

    def cell_of(self, lat, lon):
        r = np.floor((self.lat_max - np.asarray(lat, float)) / self.res).astype(np.int64)
        c = np.floor((np.asarray(lon, float) - self.lon_min) / self.res).astype(np.int64)
        ok = (r >= 0) & (r < self.ny) & (c >= 0) & (c < self.nx)
        return np.where(ok, r * self.nx + c, -1)

    def latlon(self, cell):
        r, c = np.divmod(np.asarray(cell, np.int64), self.nx)
        return self.lat_max - (r + 0.5) * self.res, self.lon_min + (c + 0.5) * self.res

    def xy_km(self, cell, lat0=None):
        """Local equirectangular km coordinates (for distances / energy scores)."""
        la, lo = self.latlon(cell)
        lat0 = np.deg2rad(self.lat_max - self.ny * self.res / 2 if lat0 is None else lat0)
        k = np.pi / 180 * R_EARTH_KM
        return np.stack([lo * k * np.cos(lat0), la * k], -1)

    def with_barrier(self, extra):
        b = self.barrier | np.asarray(extra, bool).ravel()
        return Lattice(self.lon_min, self.lat_max, self.res, self.ny, self.nx, self.state.copy(), b)

    def with_states(self, state):
        return Lattice(self.lon_min, self.lat_max, self.res, self.ny, self.nx, np.asarray(state), self.barrier.copy())

    def to_npz(self, path):
        np.savez(path, lon_min=self.lon_min, lat_max=self.lat_max, res=self.res, ny=self.ny, nx=self.nx,
                 state=self.state, barrier=self.barrier)

    @classmethod
    def from_npz(cls, path):
        z = np.load(path)
        return cls(float(z["lon_min"]), float(z["lat_max"]), float(z["res"]), int(z["ny"]), int(z["nx"]),
                   z["state"], z["barrier"])


def majority_coarsen(states, k, invalid=-1):
    """(H, W) int states -> (ceil(H/k), ceil(W/k)) majority state per k x k block (ignoring invalid)."""
    H, W = states.shape
    h, w = -(-H // k), -(-W // k)
    pad = np.full((h * k, w * k), invalid, np.int64)
    pad[:H, :W] = states
    blk = pad.reshape(h, k, w, k).transpose(0, 2, 1, 3).reshape(h * w, k * k)
    out = np.full(h * w, invalid, np.int64)
    for i, row in enumerate(blk):
        v = row[row != invalid]
        if len(v):
            vals, cnt = np.unique(v, return_counts=True)
            out[i] = vals[np.argmax(cnt)]
    return out.reshape(h, w)


def load_state_map(path, value_scale=None, mapper_json=None, band=1):
    """
    Abstract state per env-grid pixel. ``.npy`` holds integer states directly; a GeoTIFF holds SIT-FUSE cluster
    output (cluster id = rint(value * value_scale), as env_data_format) optionally mapped to NatureNet abstract
    states with a ``{cluster_id: state}`` JSON. Returns (states (H, W) int, transform-or-None).
    """
    if any(c in str(path) for c in "*?["):  # SIT-FUSE names carry the cluster count: resolve a unique match
        import glob
        hits = sorted(glob.glob(str(path)))
        if len(hits) != 1:
            raise FileNotFoundError(f"state_map {path}: {len(hits)} matches")
        path = hits[0]
    if str(path).endswith(".npy"):
        a, tr = np.load(path), None
    else:
        import rasterio
        with rasterio.open(path) as src:
            a = src.read(band).astype(np.float64)
            tr = src.transform
            if src.nodata is not None:
                a[a == src.nodata] = np.nan
    if value_scale:
        a = np.rint(a * float(value_scale))
    a = np.where(np.isfinite(a), a, -1).astype(np.int64)
    if mapper_json:
        if str(mapper_json).endswith(".pkl"):  # env_data_format <output_uid>_class_mapper.pkl {id: state}
            import pickle
            with open(mapper_json, "rb") as f:
                m = {int(round(float(k))): int(v) for k, v in pickle.load(f).items()}
        else:
            with open(mapper_json) as f:
                m = {int(float(k)): int(v) for k, v in json.load(f).items()}
        lut = np.vectorize(lambda x: m.get(int(x), -1), otypes=[np.int64])
        a = lut(a)
    return a, tr


def build_lattice(state_map, lon_min, lat_max, res_deg, coarsen=1, invalid_is_barrier=True, barrier_mask=None):
    st = majority_coarsen(state_map, coarsen) if coarsen > 1 else np.asarray(state_map, np.int64)
    ny, nx = st.shape
    bar = (st < 0) if invalid_is_barrier else np.zeros(st.shape, bool)
    if barrier_mask is not None:
        bm = np.asarray(barrier_mask, bool)
        bar |= (majority_coarsen(bm.astype(np.int64), coarsen, invalid=-1) == 1) if coarsen > 1 else bm
    return Lattice(float(lon_min), float(lat_max), float(res_deg) * coarsen, ny, nx, st.ravel(), bar.ravel())
