"""
Synthetic known-reward landscape for end-to-end tests of the simulator, evaluation and file contracts.

    python -m naturenet.sim.synthetic --out /tmp/naturenet_sim_synth [--seed 0]

Writes (all in NatureNet formats):
    state_map.npy                         (H, W) abstract state per env pixel
    grid.json                             lon_min, lat_max, res_deg
    synth_movement.csv                    uid, timestamp, latitude, longitude, group_id (regular 2 h tracks)
    synth_<uid>_states_abstract_env.pkl   per-animal list of state arrays (len T, incl. initial fix)
    synth_<uid>_actions.pkl               per-animal list of action arrays (len T - 1)
    synth_trans_prob_abstract_env.npz     pooled sparse (S, 9, S) abstract T
    synth_2_0_naturenet_iter2_S1_temp_2_KF_0.npz   oracle S-1 file (true pi0, log_Ps, Rs, reward, temps)
    truth.json                            generating parameters
"""
from __future__ import annotations

import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd

from naturenet.environment.grid_utils import N_ACTIONS, accumulate_counts, counts_to_trans_prob

from .lattice import build_lattice
from .modes import ModeModel
from .policies import PlannedLatticePolicy
from .rollout import simulate


def landscape(H=40, W=40, S=6, seed=0):
    rng = np.random.default_rng(seed)
    cy, cx = rng.uniform(0, H, S), rng.uniform(0, W, S)
    yy, xx = np.mgrid[0:H, 0:W]
    d = (yy[None] - cy[:, None, None]) ** 2 + (xx[None] - cx[:, None, None]) ** 2
    return np.argmin(d, 0).astype(np.int64)            # Voronoi patches = clusters


def truth(S=6, K=2, seed=0):
    rng = np.random.default_rng(seed + 1)
    reward = np.zeros((K, 1, S))
    reward[0, 0] = np.linspace(-1, 1, S)               # mode 0 prefers high-index states
    reward[1, 0] = np.linspace(1, -1, S)               # mode 1 prefers low-index states
    log_Ps = np.log(np.array([[0.95, 0.05], [0.05, 0.95]]))[:K, :K]
    Hh = 4
    Rs = (rng.normal(0, .1, (S, Hh)), np.zeros(Hh), rng.normal(0, .1, (Hh, K)), np.zeros(K))
    return dict(reward=reward, log_Ps=log_Ps, logpi0=np.log(np.full(K, 1.0 / K)), Rs=Rs, temps=np.array([0.5, 0.5])[:K])


def make(out, seed=0, H=40, W=40, S=6, n_animals=12, n_steps=60, res=0.01, lon_min=-116.0, lat_max=52.0):
    os.makedirs(out, exist_ok=True)
    sm = landscape(H, W, S, seed)
    np.save(os.path.join(out, "state_map.npy"), sm)
    json.dump(dict(lon_min=lon_min, lat_max=lat_max, res_deg=res), open(os.path.join(out, "grid.json"), "w"))
    tr = truth(S, 2, seed)
    lat = build_lattice(sm, lon_min, lat_max, res)
    pol = PlannedLatticePolicy(lat, tr["reward"], tr["temps"])
    mm = ModeModel(tr["logpi0"], tr["log_Ps"], tr["Rs"])
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, lat.n_cells, n_animals)
    ro = simulate(lat, pol, starts, n_steps, n_reps=1, mode_model=mm, seed=seed)
    rows = []
    t0 = pd.Timestamp("2010-06-01")
    counts, sa = {}, {}
    for i in range(n_animals):
        uid = f"a{i:02d}"
        cells = ro.cells[i]
        la, lo = lat.latlon(cells)
        for t, (y, x) in enumerate(zip(la, lo)):
            rows.append(dict(uid=uid, timestamp=t0 + pd.Timedelta(hours=2 * t), latitude=y, longitude=x,
                             group_id=f"pack{i % 4}", mode=int(ro.modes[i, t])))
        st = lat.state[cells]
        acts = ro.actions[i].copy()
        # NatureNet actions are sign-based moves between consecutive fixes; a blocked move is a stay
        acts[ro.blocked[i]] = 0
        acts[cells[1:] == cells[:-1]] = 0
        segs_s, segs_a = [st[:31], st[30:]], [acts[:30], acts[30:]]
        for s, a in zip(segs_s, segs_a):
            counts, sa = accumulate_counts(s, a, counts=counts, sa_counts=sa)
        pickle.dump(segs_s, open(os.path.join(out, f"synth_{uid}_states_abstract_env.pkl"), "wb"))
        pickle.dump(segs_a, open(os.path.join(out, f"synth_{uid}_actions.pkl"), "wb"))
    pd.DataFrame(rows).to_csv(os.path.join(out, "synth_movement.csv"), index=False)
    import sparse
    T = counts_to_trans_prob(counts, sa, S, N_ACTIONS, fill_unobserved="self_loop", fill_states=range(S))
    sparse.save_npz(os.path.join(out, "synth_trans_prob_abstract_env.npz"), T)
    s1 = os.path.join(out, "synth_2_0_naturenet_iter2_S1_temp_2_KF_0.npz")
    np.savez(s1, new_logpi0=tr["logpi0"], new_log_Ps=tr["log_Ps"], new_Rs=np.array(tr["Rs"], dtype=object),
             new_reward=tr["reward"], temps=tr["temps"])
    json.dump(dict(seed=seed, H=H, W=W, S=S, n_animals=n_animals, n_steps=n_steps,
                   reward=tr["reward"].tolist(), temps=tr["temps"].tolist()),
              open(os.path.join(out, "truth.json"), "w"), indent=1)
    return dict(out=out, s1=s1, lattice=lat)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    make(a.out, a.seed)


if __name__ == "__main__":
    main()
