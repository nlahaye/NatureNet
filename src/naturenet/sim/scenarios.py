"""
Counterfactual scenarios. Each returns (lattice, label, interpretation) so results are reported with the right
claim strength:

* barrier   (``dynamics_only``)            cells become impassable (fence, road closure, new development). Reward
                                           unchanged; the planned policy is re-solved on the new dynamics.
* relabel   (``conditional_sensitivity``)  cells of abstract state a are relabelled b (e.g. forest -> cut block)
                                           inside a mask. Valid only as "if the model's reward for b applied there";
                                           not a prediction that the representation would assign b.
* alt_scenes (``representation_consistent``) states recomputed from a different scene (another year / season) with
                                           the SAME cluster vocabulary (same SIT-FUSE model + mapper); refused when
                                           the state vocabularies differ.
"""
from __future__ import annotations

import numpy as np

from .lattice import build_lattice, load_state_map


def barrier(lattice, mask):
    return lattice.with_barrier(mask), "barrier", "dynamics_only"


def relabel(lattice, mapping, mask=None):
    st = lattice.state.copy()
    m = np.ones_like(st, bool) if mask is None else np.asarray(mask, bool).ravel()
    for a, b in mapping.items():
        st[(st == int(a)) & m] = int(b)
    return lattice.with_states(st), "relabel", "conditional_sensitivity"


def alt_scenes(lattice, state_map_path, lon_min, lat_max, res_deg, coarsen, value_scale=None, mapper_json=None,
               n_states=None):
    sm, _ = load_state_map(state_map_path, value_scale, mapper_json)
    new = build_lattice(sm, lon_min, lat_max, res_deg, coarsen)
    if (new.ny, new.nx) != (lattice.ny, lattice.nx):
        raise ValueError("alternative scene is on a different lattice")
    if n_states is not None and new.state.max() >= n_states:
        raise ValueError("alternative scene uses states outside the fitted vocabulary (different representation)")
    # keep the original barriers (land / water masks) and add the new invalid cells
    return lattice.with_states(new.state).with_barrier(new.barrier), "alt_scenes", "representation_consistent"


def apply(lattice, spec, grid=None):
    kind = spec["kind"]
    if kind == "barrier":
        mask = np.zeros(lattice.n_cells, bool)
        if "mask_npy" in spec:
            mask = np.load(spec["mask_npy"]).astype(bool).ravel()
        for box in spec.get("boxes", []):          # [lon0, lon1, lat0, lat1]
            la, lo = lattice.latlon(np.arange(lattice.n_cells))
            mask |= (lo >= box[0]) & (lo <= box[1]) & (la >= box[2]) & (la <= box[3])
        if "line" in spec:                          # vertical / horizontal fence: {lon: x} or {lat: y}
            la, lo = lattice.latlon(np.arange(lattice.n_cells))
            if "lon" in spec["line"]:
                mask |= np.abs(lo - spec["line"]["lon"]) <= lattice.res / 2
            if "lat" in spec["line"]:
                mask |= np.abs(la - spec["line"]["lat"]) <= lattice.res / 2
        return barrier(lattice, mask)
    if kind == "relabel":
        mask = np.load(spec["mask_npy"]) if spec.get("mask_npy") else None
        return relabel(lattice, {int(k): int(v) for k, v in spec["mapping"].items()}, mask)
    if kind == "alt_scenes":
        g = grid or {}
        return alt_scenes(lattice, spec["state_map"], g["lon_min"], g["lat_max"], g["res_deg"], g.get("coarsen", 1),
                          spec.get("value_scale"), spec.get("mapper_json"), spec.get("n_states"))
    raise ValueError(f"unknown scenario kind {kind!r}")
