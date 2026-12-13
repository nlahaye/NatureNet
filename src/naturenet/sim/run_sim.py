"""
Forward simulation / evaluation CLI.

    python -m naturenet.sim.run_sim -y naturenet-terrestrial-studies/config/sim/canada_wolves_k2_fold0.yaml [--force]

Config::

    experiment: {name: wolves_k2_fold0, question: "...", claim: forecast_skill}   # copied into run_meta.json
    run_mode: solve_and_rollout          # replay_policy | solve_and_rollout | scenario_compare
    bundle:
      s1_npz: /data/.../wolves_2h_k2_2_0_naturenet_iter2_S1_temp_2_KF_0.npz
      states_glob: /data/.../wolves_2h_*_states_abstract_env.pkl     # train-only abstract T (preferred), or
      actions_glob: /data/.../wolves_2h_*_actions.pkl
      trans_prob_npz: null                                           # pooled T (flagged: includes test animals)
    lattice:
      state_map: /data/.../sitfuse/canada_clusters_2012.tif   # or .npy of abstract states on the env grid
      value_scale: 1000                  # SIT-FUSE cluster id = rint(value * 1000), as env_data_format
      mapper_json: /data/.../class_mapper.json
      env_meta_json: /data/.../canada_env_meta.json            # grid (or grid: {lon_min, lat_max, res_deg})
      coarsen: 2
      barrier_npy: null
    tracks:
      movement_csv: /data/.../canada_wolves_movement_2h.csv
      folds_json: /data/.../folds/wolves_2h/folds_5_seed0.json
      fold: 0
      df_run_uid: wolves_2h
    policies: [persistence_rw, swirl_abstract, swirl_planned]    # + clogit: {coefficients_csv, model, cell_features_npz}
    sim: {n_reps: 50, horizons: [1, 6, 12, 24], stride: 12, seed: 0, step_lengths: empirical, max_cells: 4}
    scenarios: []                         # scenario_compare: [{name: fence, kind: barrier, line: {lon: -116.5}}]
    bootstrap: {n: 1000, seed: 0}
    out_dir: /data/.../sim/wolves_k2_fold0

Outputs (each skipped when present unless --force): ``sims_<policy>[__<scenario>].npz``, ``per_start_<policy>.csv``,
``pooled_<policy>.csv``, ``summary.csv`` (grouped-bootstrap means), ``paired_vs_<baseline>.csv``,
``scenario_effects.csv`` and ``run_meta.json`` (config, bundle provenance, code versions, test-leakage flags).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from naturenet.telemetry.provenance import code_versions, now_utc

from . import evaluate as ev
from .bundle import load_swirl_bundle
from .lattice import build_lattice, load_state_map
from .modes import FixedMode, ModeModel
from .policies import AbstractStatePolicy, ClogitLatticePolicy, PersistenceRandomWalk, PlannedLatticePolicy
from .rollout import Rollouts, StepLengths, simulate
from .scenarios import apply as apply_scenario

DEFAULT_POLICIES = dict(replay_policy=["persistence_rw", "swirl_abstract"],
                        solve_and_rollout=["persistence_rw", "swirl_abstract", "swirl_planned"],
                        scenario_compare=["swirl_planned"])


def _grid(lcfg):
    if lcfg.get("grid"):
        return lcfg["grid"]
    meta = json.load(open(lcfg["env_meta_json"]))["grid"]
    return dict(lon_min=meta["lon_bounds"][0], lat_max=meta["lat_bounds"][1], res_deg=meta["res_deg"])


def make_lattice(lcfg):
    g = _grid(lcfg)
    sm, _ = load_state_map(lcfg["state_map"], lcfg.get("value_scale"), lcfg.get("mapper_json"))
    bm = np.load(lcfg["barrier_npy"]) if lcfg.get("barrier_npy") else None
    lat = build_lattice(sm, g["lon_min"], g["lat_max"], g["res_deg"], int(lcfg.get("coarsen", 1)), barrier_mask=bm)
    return lat, dict(g, coarsen=int(lcfg.get("coarsen", 1)))


def split_tracks(tcfg):
    tr = pd.read_csv(tcfg["movement_csv"], parse_dates=["timestamp"])
    tr["uid"] = tr["uid"].astype(str).str.strip()
    if not tcfg.get("folds_json"):
        print("WARNING: no folds_json; evaluating on every animal (in-sample)")
        return tr, tr, False
    folds = json.load(open(tcfg["folds_json"]))
    pre = f"{tcfg['df_run_uid']}_"
    test = {g[len(pre):] if g.startswith(pre) else g for g in folds[int(tcfg.get("fold", 0))]}
    te = tr[tr["uid"].isin(test)]
    trn = tr[~tr["uid"].isin(test)]
    if not len(te):
        raise ValueError("no test animals of the fold are in movement_csv (check df_run_uid)")
    return trn, te, True


def train_actions_and_steps(lat, train, max_cells):
    from naturenet.environment.grid_utils import compute_actions
    seqs, cheb = [], []
    for _, g in train.sort_values("timestamp").groupby("uid", sort=False):
        c = lat.cell_of(g["latitude"].to_numpy(), g["longitude"].to_numpy())
        c = c[c >= 0]
        if len(c) < 2:
            continue
        r, k = np.divmod(c, lat.nx)
        seqs.append(compute_actions(r, k))
        d = np.maximum(np.abs(np.diff(r)), np.abs(np.diff(k)))
        cheb.append(d[d > 0])
    cheb = np.concatenate(cheb) if cheb else np.array([1])
    return seqs, StepLengths.from_steps(cheb, K=1, max_n=max_cells)


class _SharedSteps(StepLengths):
    """One empirical step-length distribution shared by every mode."""

    def __init__(self, base):
        super().__init__(base.p)
        self.base = base.p[0] if base.p else None

    def sample(self, mode, rng):
        if self.base is None:
            return np.ones(len(mode), np.int64)
        return rng.choice(len(self.base), size=len(mode), p=self.base) + 1


def build_policy(name, spec, lat, b, train_seqs):
    if name == "persistence_rw":
        return PersistenceRandomWalk(train_seqs), FixedMode()
    mm = ModeModel(b["logpi0"], b["log_Ps"], b["Rs"])
    if name == "swirl_abstract":
        if b["T"] is None:
            raise ValueError("swirl_abstract needs the abstract T (states/actions globs or trans_prob_npz)")
        return AbstractStatePolicy(b["T"], b["reward"], b["temps"]), mm
    if name == "swirl_planned":
        return PlannedLatticePolicy(lat, b["reward"], b["temps"], slip=float((spec or {}).get("slip", 0.0))), mm
    if name == "clogit":
        co = pd.read_csv(spec["coefficients_csv"])
        co = co[co["model"] == spec["model"]]
        z = np.load(spec["cell_features_npz"])
        names = [f for f in co["feature"] if f in z.files]
        mv = [f for f in co["feature"] if f in ("is_stay", "is_diag")]
        F = np.stack([z[f].ravel() for f in names], 1)
        beta = co.set_index("feature").loc[names + mv, "beta"].to_numpy()
        return ClogitLatticePolicy(F, beta, names, tuple(mv)), FixedMode()
    raise ValueError(f"unknown policy {name!r}")


def _policy_items(cfg):
    pols = cfg.get("policies") or DEFAULT_POLICIES[cfg.get("run_mode", "solve_and_rollout")]
    out = []
    for p in pols:
        if isinstance(p, dict):
            (n, s), = p.items()
            out.append((n, s))
        else:
            out.append((p, None))
    return out


def run(cfg, force=False):
    od = cfg["out_dir"]
    os.makedirs(od, exist_ok=True)
    mode = cfg.get("run_mode", "solve_and_rollout")
    sc = cfg.get("sim", {})
    H = max(sc.get("horizons", ev.DEFAULT_HORIZONS))
    lat, grid = make_lattice(cfg["lattice"])
    trn, te, held_out = split_tracks(cfg["tracks"])
    bc = cfg["bundle"]
    train_groups = {f"{cfg['tracks']['df_run_uid']}_{u}" for u in trn["uid"].unique()} if held_out else None
    b = load_swirl_bundle(bc["s1_npz"], bc.get("trans_prob_npz"), bc.get("states_glob"), bc.get("actions_glob"),
                          train_groups)
    if lat.state.max() >= b["S"]:
        raise ValueError(f"lattice has state {lat.state.max()} but the model has {b['S']} states (different mapper?)")
    seqs, steps = train_actions_and_steps(lat, trn, int(sc.get("max_cells", 4)))
    steps = _SharedSteps(steps) if sc.get("step_lengths", "empirical") == "empirical" else StepLengths()
    obs, meta = ev.observed_windows(lat, te, H, sc.get("stride"))
    if not len(obs):
        raise ValueError("no observed test windows on the lattice")
    starts = obs[:, 0]
    rows, pooled_all, per_all = [], [], {}
    for name, spec in _policy_items(cfg):
        pol, mm = build_policy(name, spec, lat, b, seqs)
        sp = os.path.join(od, f"sims_{name}.npz")
        if os.path.exists(sp) and not force:
            ro = Rollouts.load(sp)
        else:
            ro = simulate(lat, pol, starts, H, int(sc.get("n_reps", 50)), mm, step_lengths=steps,
                          seed=int(sc.get("seed", 0)))
            ro.save(sp)
        per, pooled = ev.evaluate(lat, ro, obs, meta, sc.get("horizons", ev.DEFAULT_HORIZONS), b["S"])
        per.to_csv(os.path.join(od, f"per_start_{name}.csv"), index=False)
        pooled.assign(policy=name).to_csv(os.path.join(od, f"pooled_{name}.csv"), index=False)
        per_all[name] = per
        pooled_all.append(pooled.assign(policy=name))
        bs = cfg.get("bootstrap", {})
        for m in ("endpoint_km", "energy_km", "cover90"):
            rows.append(ev.grouped_bootstrap(per.assign(**{m: per[m].astype(float)}), m, int(bs.get("n", 1000)),
                                             int(bs.get("seed", 0))).assign(policy=name))
        if mode == "scenario_compare":
            _scenarios(cfg, lat, grid, name, spec, b, seqs, starts, H, steps, ro, od, force)
    pd.concat(rows).to_csv(os.path.join(od, "summary.csv"), index=False)
    pd.concat(pooled_all).to_csv(os.path.join(od, "pooled_all.csv"), index=False)
    base = cfg.get("baseline", "persistence_rw")
    if base in per_all:
        diffs = [ev.paired_difference(per_all[n], per_all[base], m).assign(policy=n, metric=m)
                 for n in per_all if n != base for m in ("endpoint_km", "energy_km")]
        if diffs:
            pd.concat(diffs).to_csv(os.path.join(od, f"paired_vs_{base}.csv"), index=False)
    meta_out = dict(experiment=cfg.get("experiment", {}), run_mode=mode, config=cfg, bundle=b["meta"],
                    held_out=held_out, n_test_windows=int(len(obs)), n_train_animals=int(trn["uid"].nunique()),
                    n_test_animals=int(te["uid"].nunique()), lattice=dict(ny=lat.ny, nx=lat.nx, res_deg=lat.res,
                                                                          n_barrier=int(lat.barrier.sum())),
                    created=now_utc(), code_versions=code_versions())
    with open(os.path.join(od, "run_meta.json"), "w") as f:
        json.dump(meta_out, f, indent=1, default=str)
    return meta_out


def _scenarios(cfg, lat, grid, name, spec, b, seqs, starts, H, steps, base_ro, od, force):
    sc = cfg.get("sim", {})
    eff_p = os.path.join(od, "scenario_effects.csv")
    old = pd.read_csv(eff_p) if os.path.exists(eff_p) else pd.DataFrame()
    rows = []
    for s in cfg.get("scenarios", []):
        if len(old) and not force and ((old["scenario"] == s["name"]) & (old["policy"] == name)).any():
            continue
        lat2, kind, interp = apply_scenario(lat, s, grid)
        pol, mm = build_policy(name, spec, lat2, b, seqs)
        ok = ~lat2.barrier[starts]
        if not ok.all():
            print(f"WARNING: {int((~ok).sum())} starts fall inside the scenario barrier; they stay in place")
        ro = simulate(lat2, pol, starts, H, int(sc.get("n_reps", 50)), mm, step_lengths=steps,
                      seed=int(sc.get("seed", 0)))
        ro.save(os.path.join(od, f"sims_{name}__{s['name']}.npz"))
        for h in sc.get("horizons", ev.DEFAULT_HORIZONS):
            if h > H:
                continue
            o0 = np.bincount(base_ro.cells[:, 1:h + 1].ravel(), minlength=lat.n_cells)
            o1 = np.bincount(ro.cells[:, 1:h + 1].ravel(), minlength=lat.n_cells)
            S = b["S"]
            s0, s1 = lat.state[base_ro.cells[:, 1:h + 1].ravel()], lat2.state[ro.cells[:, 1:h + 1].ravel()]
            c0 = np.bincount(s0[(s0 >= 0) & (s0 < S)], minlength=S)
            c1 = np.bincount(s1[(s1 >= 0) & (s1 < S)], minlength=S)
            d0 = np.linalg.norm(lat.xy_km(base_ro.cells[:, h]) - lat.xy_km(base_ro.cells[:, 0]), axis=1)
            d1 = np.linalg.norm(lat2.xy_km(ro.cells[:, h]) - lat2.xy_km(ro.cells[:, 0]), axis=1)
            rows.append(dict(scenario=s["name"], kind=kind, interpretation=interp, policy=name, h=int(h),
                             occupancy_shift_js=ev.js_divergence(o0, o1), cluster_shift_js=ev.js_divergence(c0, c1),
                             mean_disp_km_base=float(d0.mean()), mean_disp_km_scenario=float(d1.mean()),
                             blocked_rate=float(ro.blocked[:, :h].mean())))
    if rows:
        pd.concat([old, pd.DataFrame(rows)]).to_csv(eff_p, index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        run(yaml.safe_load(f), force=a.force)


if __name__ == "__main__":
    main()
