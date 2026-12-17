"""
MoveBench as a secondary evaluation of the NatureNet movement models (Kay et al. 2026, data.csail.mit.edu/movebench).

The science models keep their own time step (wolves 2 h) and environment stack. MoveBench horizons are scored as
multi-step rollouts of those models (12 h = 6 steps, 1 d = 12, 7 d = 84 at 2 h; horizons that are not a whole number
of steps, e.g. 1 h, are skipped). Forecast ensembles are submitted to MoveBench's own scorer as ``discrete``
predictions (equal-weight samples), so energy score / accuracy / calibration are directly comparable with the
published MoveBench baselines (baseline_scores.csv of the release).

Stages::

    python -m naturenet.sim.movebench_eval protocol -y movebench_wolves.yaml   # overlap + MoveBench-safe training CSV
    python -m naturenet.sim.movebench_eval folds    -y movebench_wolves.yaml   # one held-out fold (after preprocessing)
    python -m naturenet.sim.movebench_eval score    -y movebench_wolves.yaml   # rollouts -> MoveBench scores + comparison

Protocol (no test information in training):
  * animals in MoveBench ``test_individual`` -> held-out fold 0 (never trained on); with ``exclude_packmates`` our
    extra animals of the same pack (group_id) that are not MoveBench animals go to fold 0 too;
  * MoveBench ``train`` animals: our fixes at or after their first ``test_temporal`` fix are dropped (and, with
    ``exclude_packmates``, those of their non-MoveBench packmates after the same cutoff);
  * our other animals (not in MoveBench) stay in training: reported as extra training data (``training`` column).
Animals are matched on ``individual-local-identifier`` = our ``uid`` and checked on fix times / positions.

Config::

    movebench: {data_root: /data/.../movebench, release: 1.0.0, study_id: hebblewhite_fb867768}
    tracks:
      movement_csv: /data/.../canada_wolves_movement_2h.csv        # ours (uid, timestamp, latitude, longitude, group_id)
      step_h: 2
      exclude_packmates: true
      out_csv: /data/.../canada_wolves_movement_2h_mb.csv            # protocol output (training input)
      df_run_uid: wolves_2h_mb
      actions_glob: /data/.../wolves_2h_mb/wolves_2h_mb_*_actions.pkl   # folds stage
      folds_dir: /data/.../folds/wolves_2h_mb                           # -> folds_2_seed0.json
    lattice: {...}            # as naturenet.sim.run_sim
    bundle: {s1_npz: ..., states_glob: ..., actions_glob: ...}   # missing s1_npz: SWIRL policies skipped (warning)
    policies: [persistence_rw, swirl_abstract, swirl_planned]
    timescales: [12h, 1d, 7d]
    splits: [test_temporal, test_individual]
    sim: {n_reps: 100, seed: 0, max_cells: 4, chunk: 400, jitter: true}
    protocol_dir: /data/.../movebench_eval/wolves_2h       # protocol.json, overlap.csv (default out_dir)
    out_dir: /data/.../movebench_eval/wolves_2h/k2

Outputs (out_dir; each skipped when present unless --force): protocol.json, overlap.csv,
scores/<policy>__<ts>__<split>.json + per_step csv, movebench_scores.csv, movebench_comparison.csv (ours + the
release's baselines, ranked per timescale / split), movebench_summary.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import yaml

from naturenet.telemetry.provenance import code_versions, now_utc

TS_HOURS = {"1h": 1, "12h": 12, "1d": 24, "7d": 168}
MB_ID = "individual-local-identifier"


# ------------------------------------------------------------------------------------------------ MoveBench files
def study_dir(mcfg):
    root = mcfg.get("data_root") or os.environ.get("MOVEBENCH_DATA_ROOT", "data")
    return os.path.join(root, "releases", str(mcfg.get("release", "1.0.0")), "studies", mcfg["study_id"])


def release_dir(mcfg):
    return os.path.dirname(os.path.dirname(study_dir(mcfg)))


def read_mb_trajectories(mcfg):
    p = os.path.join(study_dir(mcfg), "trajectories.csv")
    if not os.path.exists(p):
        print(f"WARNING: {p} missing (movebench download trajectories --studies {mcfg['study_id']}); skipping")
        return None
    t = pd.read_csv(p, parse_dates=["timestamp"])
    t[MB_ID] = t[MB_ID].astype(str).str.strip()
    t["set"] = t["set"].astype(str).str.replace("-", "_")          # trajectories: test-temporal / test-individual
    return t


def read_mb_steps(mcfg, ts, split):
    p = os.path.join(study_dir(mcfg), f"steps-{ts}.csv")
    if not os.path.exists(p):
        return None
    s = pd.read_csv(p, parse_dates=["timestamp", "timestamp_end"])
    s[MB_ID] = s[MB_ID].astype(str).str.strip()
    return s[s["set"] == split].reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ protocol
def overlap_table(mb, ours, tol_min=5.0, tol_m=100.0):
    """Per MoveBench animal: fixes per set, our uid, fraction of its fixes matched in our data (time + position)."""
    from movebench.geometry import geodesic_distance_m
    rows = []
    ours = ours.sort_values("timestamp")
    for ind, g in mb.groupby(MB_ID):
        o = ours[ours["uid"] == ind]
        r = dict(mb_individual=ind, n_mb=len(g), in_ours=bool(len(o)), our_uid=ind if len(o) else None,
                 group_id=(o["group_id"].iloc[0] if len(o) and "group_id" in o else None))
        for s, n in g["set"].value_counts().items():
            r[f"n_{s}"] = int(n)
        if len(o):
            m = pd.merge_asof(g.sort_values("timestamp")[["timestamp", "location-lat", "location-long"]],
                              o[["timestamp", "latitude", "longitude"]], on="timestamp", direction="nearest",
                              tolerance=pd.Timedelta(minutes=tol_min))
            ok = m["latitude"].notna()
            d = geodesic_distance_m(m.loc[ok, "location-lat"], m.loc[ok, "location-long"], m.loc[ok, "latitude"],
                                    m.loc[ok, "longitude"])
            r["frac_fixes_matched"] = float((d <= tol_m).sum() / len(g))
        else:
            r["frac_fixes_matched"] = 0.0
        tt = g.loc[g["set"] == "test_temporal", "timestamp"]
        r["test_temporal_start"] = tt.min() if len(tt) else pd.NaT
        r["role"] = ("test_individual" if (g["set"] == "test_individual").any() else "train_then_temporal_test")
        rows.append(r)
    return pd.DataFrame(rows)


def _pdir(cfg):
    """protocol.json / overlap.csv folder (shared by every K); defaults to out_dir."""
    return cfg.get("protocol_dir") or cfg["out_dir"]


def build_protocol(cfg, force=False):
    od, tc = _pdir(cfg), cfg["tracks"]
    pj = os.path.join(od, "protocol.json")
    if os.path.exists(pj) and os.path.exists(tc["out_csv"]) and not force:
        print(f"{pj} exists; skipping (use --force)")
        return json.load(open(pj))
    mb = read_mb_trajectories(cfg["movebench"])
    if mb is None:
        return None
    if not os.path.exists(tc["movement_csv"]):
        print(f"WARNING: {tc['movement_csv']} missing; skipping")
        return None
    ours = pd.read_csv(tc["movement_csv"], parse_dates=["timestamp"])
    ours["uid"] = ours["uid"].astype(str).str.strip()
    if "group_id" not in ours:
        ours["group_id"] = ours["uid"]
    ours["group_id"] = ours["group_id"].fillna(ours["uid"]).astype(str)
    ov = overlap_table(mb, ours)
    os.makedirs(od, exist_ok=True)
    ov.to_csv(os.path.join(od, "overlap.csv"), index=False)
    mb_ids = set(ov["mb_individual"])
    missing = sorted(ov.loc[~ov["in_ours"], "mb_individual"])
    if missing:
        print(f"WARNING: MoveBench animals not in {tc['movement_csv']}: {missing} (scored, never trained on)")
    test_ind = set(ov.loc[ov["role"] == "test_individual", "mb_individual"])
    pack = ours.groupby("uid")["group_id"].first().to_dict()
    excl = bool(tc.get("exclude_packmates", True))
    fold0 = set(u for u in test_ind if u in pack)
    if excl:
        packs = {pack[u] for u in fold0}
        fold0 |= {u for u, g in pack.items() if g in packs and u not in mb_ids}
    cut = {r.mb_individual: r.test_temporal_start for r in ov.itertuples()
           if r.role != "test_individual" and pd.notna(r.test_temporal_start)}
    if excl:                       # non-MoveBench packmates of temporal-test animals: same (earliest) cutoff
        by_pack = {}
        for u, t in cut.items():
            if u in pack:
                by_pack[pack[u]] = min(t, by_pack.get(pack[u], t))
        for u, g in pack.items():
            if u not in mb_ids and g in by_pack and u not in fold0:
                cut[u] = by_pack[g]
    drop = np.zeros(len(ours), bool)
    for u, t in cut.items():
        drop |= (ours["uid"] == u).to_numpy() & (ours["timestamp"] >= t).to_numpy()
    out = ours.loc[~drop]
    os.makedirs(os.path.dirname(tc["out_csv"]) or ".", exist_ok=True)
    out.to_csv(tc["out_csv"], index=False)
    prot = dict(study_id=cfg["movebench"]["study_id"], release=str(cfg["movebench"].get("release", "1.0.0")),
                movement_csv=tc["movement_csv"], out_csv=tc["out_csv"], exclude_packmates=excl,
                fold0_uids=sorted(fold0), test_individual_uids=sorted(test_ind),
                temporal_cutoffs={u: str(t) for u, t in sorted(cut.items())},
                n_rows_in=int(len(ours)), n_rows_dropped_temporal=int(drop.sum()), n_rows_out=int(len(out)),
                n_train_animals=int(out.loc[~out["uid"].isin(fold0), "uid"].nunique()),
                n_extra_train_animals=int(out.loc[~out["uid"].isin(fold0 | mb_ids), "uid"].nunique()),
                mb_not_in_ours=missing, created=now_utc(), code_versions=code_versions())
    with open(pj, "w") as f:
        json.dump(prot, f, indent=1, default=str)
    print(f"protocol: fold 0 = {prot['fold0_uids']}; {prot['n_rows_dropped_temporal']} fixes after temporal cutoffs "
          f"dropped; {prot['n_extra_train_animals']} non-MoveBench animals kept as extra training data")
    return prot


def build_folds(cfg, force=False):
    """folds_2_seed0.json = [fold 0 (MoveBench held-out animals), everyone else], over animals with actions files."""
    from naturenet.models.irl.swirl_data import group_from_filename
    tc = cfg["tracks"]
    pj = os.path.join(_pdir(cfg), "protocol.json")
    if not os.path.exists(pj):
        print(f"WARNING: {pj} missing (run the protocol stage); skipping")
        return None
    prot = json.load(open(pj))
    path = os.path.join(tc["folds_dir"], "folds_2_seed0.json")
    if os.path.exists(path) and not force:
        print(f"{path} exists; skipping")
        return json.load(open(path))
    groups = sorted({group_from_filename(p) for p in glob.glob(tc["actions_glob"])})
    if not groups:
        print(f"WARNING: no actions files match {tc['actions_glob']} (run movement preprocessing); skipping")
        return None
    pre = f"{tc['df_run_uid']}_"
    held = {pre + u for u in prot["fold0_uids"]}
    f0 = [g for g in groups if g in held]
    f1 = [g for g in groups if g not in held]
    lost = sorted(held - set(groups))
    if lost:
        print(f"WARNING: held-out animals without actions (too short after preprocessing?): {lost}")
    if not f0:
        print("WARNING: no held-out animal has actions; fold 0 would be empty, folds not written")
        return None
    os.makedirs(tc["folds_dir"], exist_ok=True)
    with open(path, "w") as f:
        json.dump([f0, f1], f, indent=1)
    print(f"{path}: fold 0 {len(f0)} animals, training {len(f1)}")
    return [f0, f1]


# ------------------------------------------------------------------------------------------------ scoring
def previous_actions(lat, steps, mb, step_h):
    """Lattice action of the fix before each step start (same animal, gap <= 1.5 steps); -1 when unknown."""
    from naturenet.environment.grid_utils import _ACTION_LUT
    t = mb.set_index("point_id")
    pid = steps["point_id_start"].to_numpy()
    prev = pid - 1
    ok = np.isin(prev, t.index.to_numpy())
    out = np.full(len(steps), -1, np.int64)
    if not ok.any():
        return out
    p = t.loc[prev[ok]]
    s = t.loc[pid[ok]]
    same = (p[MB_ID].to_numpy() == s[MB_ID].to_numpy()) & (
        (s["timestamp"].to_numpy() - p["timestamp"].to_numpy()) <= np.timedelta64(int(1.5 * step_h * 3600), "s"))
    c0 = lat.cell_of(p["location-lat"].to_numpy(), p["location-long"].to_numpy())
    c1 = lat.cell_of(s["location-lat"].to_numpy(), s["location-long"].to_numpy())
    good = same & (c0 >= 0) & (c1 >= 0)
    r0, k0 = np.divmod(c0, lat.nx)
    r1, k1 = np.divmod(c1, lat.nx)
    a = _ACTION_LUT[np.sign(r1 - r0) + 1, np.sign(k1 - k0) + 1]
    idx = np.flatnonzero(ok)
    out[idx[good]] = a[good]
    return out


def forecast_offsets(lat, policy, mode_model, steps_tab, start_lat, start_lon, prev_a, n_steps, sim, rng_seed=0):
    """(N, n_reps, 2) east/north metres of simulated endpoints from the true starts (MoveBench AEQD), n_fallback."""
    from movebench.geometry import local_xy_m_from_lonlat
    from .rollout import simulate
    n_reps, chunk = int(sim.get("n_reps", 100)), int(sim.get("chunk", 400))
    N = len(start_lat)
    out = np.zeros((N, n_reps, 2))
    cells = lat.cell_of(start_lat, start_lon)
    on = np.flatnonzero(cells >= 0)
    rng = np.random.default_rng(rng_seed)
    for i in range(0, len(on), chunk):
        j = on[i:i + chunk]
        ro = simulate(lat, policy, cells[j], n_steps, n_reps, mode_model, step_lengths=steps_tab,
                      prev_actions=prev_a[j], seed=rng_seed + i)
        end = ro.cells[:, -1].reshape(len(j), n_reps)
        la1, lo1 = lat.latlon(end)
        la0, lo0 = lat.latlon(np.repeat(cells[j], n_reps).reshape(len(j), n_reps))
        lat_e = start_lat[j, None] + (la1 - la0)
        lon_e = start_lon[j, None] + (lo1 - lo0)
        if sim.get("jitter", True):          # uniform within the lattice cell: no lattice point masses
            lat_e = lat_e + (rng.random(lat_e.shape) - 0.5) * lat.res
            lon_e = lon_e + (rng.random(lon_e.shape) - 0.5) * lat.res
        x, y = local_xy_m_from_lonlat(start_lon[j, None], start_lat[j, None], lon_e, lat_e)
        out[j, :, 0], out[j, :, 1] = x, y
    return out, int(N - len(on))          # off-lattice starts keep zeros = "stay" forecast (counted)


def _policies(cfg, lat, seqs, b):
    from .run_sim import _policy_items, build_policy
    out = []
    for name, spec in _policy_items(dict(policies=cfg.get("policies") or ["persistence_rw", "swirl_abstract",
                                                                            "swirl_planned"])):
        if name != "persistence_rw" and b is None:
            print(f"WARNING: no SWIRL bundle; policy {name} skipped")
            continue
        try:
            out.append((name,) + tuple(build_policy(name, spec, lat, b, seqs)))
        except Exception as ex:  # noqa: BLE001 - e.g. no abstract T
            print(f"WARNING: policy {name} skipped ({type(ex).__name__}: {ex})")
    return out


def score(cfg, force=False):
    import torch
    from movebench import Study
    from movebench.geometry import LOCAL_GEOMETRY
    from .bundle import load_swirl_bundle
    from .run_sim import _SharedSteps, make_lattice, split_tracks, train_actions_and_steps
    od = cfg["out_dir"]
    sd = os.path.join(od, "scores")
    os.makedirs(sd, exist_ok=True)
    mcfg, tc, sim = cfg["movebench"], cfg["tracks"], cfg.get("sim", {})
    mb = read_mb_trajectories(mcfg)
    if mb is None:
        return None
    if mcfg.get("data_root"):
        os.environ.setdefault("MOVEBENCH_DATA_ROOT", mcfg["data_root"])
    study = Study(mcfg["study_id"], release=str(mcfg.get("release", "1.0.0")))
    lat, _ = make_lattice(cfg["lattice"])
    folds_json = os.path.join(tc["folds_dir"], "folds_2_seed0.json") if tc.get("folds_dir") else None
    trn, _, held = split_tracks(dict(movement_csv=tc["out_csv"], folds_json=folds_json if folds_json and
                                     os.path.exists(folds_json) else None, fold=0, df_run_uid=tc["df_run_uid"]))
    if not held:
        print("WARNING: no MoveBench folds file: the persistence walk is trained on every animal of out_csv")
    seqs, steps_tab = train_actions_and_steps(lat, trn, int(sim.get("max_cells", 4)))
    steps_tab = _SharedSteps(steps_tab)
    bc = cfg.get("bundle") or {}
    b = None
    if bc.get("s1_npz") and os.path.exists(bc["s1_npz"]):
        groups = {f"{tc['df_run_uid']}_{u}" for u in trn["uid"].unique()}
        b = load_swirl_bundle(bc["s1_npz"], bc.get("trans_prob_npz"), bc.get("states_glob"), bc.get("actions_glob"),
                              groups)
        if lat.state.max() >= b["S"]:
            print(f"WARNING: lattice state {lat.state.max()} >= model states {b['S']}; SWIRL policies skipped")
            b = None
    elif bc.get("s1_npz"):
        print(f"WARNING: {bc['s1_npz']} missing (plan 08 swirl job); SWIRL policies skipped")
    step_h = float(tc.get("step_h", 2))
    mb_ids = set(mb[MB_ID])
    n_extra = int(trn.loc[~trn["uid"].isin(mb_ids), "uid"].nunique())
    training = f"movebench_train+{n_extra}_extra" if n_extra else "movebench_train"
    rows = []
    pols = _policies(cfg, lat, seqs, b)
    for ts in cfg.get("timescales", ["12h", "1d", "7d"]):
        n = TS_HOURS[ts] / step_h
        if abs(n - round(n)) > 1e-9 or n < 1:
            print(f"WARNING: {ts} is not a whole number of {step_h:g} h steps; skipped")
            continue
        n = int(round(n))
        for split in cfg.get("splits", ["test_temporal", "test_individual"]):
            st = read_mb_steps(mcfg, ts, split)
            if st is None or not len(st):
                print(f"WARNING: no {ts} {split} steps for {mcfg['study_id']}; skipped")
                continue
            pa = previous_actions(lat, st, mb, step_h)
            jp = os.path.join(sd, f"check_nomove__{ts}__{split}.json")
            if cfg.get("check_nomove", True) and (force or not os.path.exists(jp)):
                # scoring-path check: our "stay" forecast must reproduce the release's baseline_nomove score
                z = dict(prediction_kind="discrete", geometry=LOCAL_GEOMETRY,
                         point_id_start=torch.as_tensor(st["point_id_start"].to_numpy()),
                         coords_m=torch.zeros((len(st), 1, 2), dtype=torch.float64),
                         probs=torch.ones((len(st), 1), dtype=torch.float64))
                _, met = study.evaluate(z, timescale=ts, split=split)
                with open(jp, "w") as f:
                    json.dump(dict(timescale=ts, split_key=split, energy_score=met.get("energy_score")), f)
            for name, pol, mm in pols:
                tag = f"{name}__{ts}__{split}"
                jp = os.path.join(sd, tag + ".json")
                if os.path.exists(jp) and not force:
                    rows.append(json.load(open(jp)))
                    continue
                off, n_fb = forecast_offsets(lat, pol, mm, steps_tab, st["start_lat"].to_numpy(float),
                                             st["start_lon"].to_numpy(float), pa, n,
                                             sim, int(sim.get("seed", 0)))
                P = off.shape[1]
                pred = dict(prediction_kind="discrete", geometry=LOCAL_GEOMETRY,
                            point_id_start=torch.as_tensor(st["point_id_start"].to_numpy()),
                            coords_m=torch.as_tensor(off), probs=torch.full((len(st), P), 1.0 / P, dtype=torch.float64))
                per, met = study.evaluate(pred, timescale=ts, split=split)
                pd.DataFrame(per).to_csv(os.path.join(sd, tag + "_per_step.csv"), index=False)
                r = dict(study_id=mcfg["study_id"], timescale=ts, split_key=split, method=f"naturenet_{name}",
                         n_model_steps=n, step_h=step_h, n_fallback_off_lattice=n_fb, n_reps=P,
                         training=training, **{
                             k: met.get(k) for k in ("energy_score", "accuracy", "calibration", "n_steps_scored",
                                                     "n_steps_excluded_out_of_support", "n_steps_total")})
                with open(jp, "w") as f:
                    json.dump(r, f, indent=1, default=float)
                rows.append(r)
                print(f"{tag}: energy {r['energy_score']:.1f} m ({r['n_steps_scored']} steps, {n_fb} off-lattice)")
    if not rows:
        print("WARNING: nothing scored")
        return None
    ours = pd.DataFrame(rows)
    ours.to_csv(os.path.join(od, "movebench_scores.csv"), index=False)
    comp = compare(ours, mcfg)
    comp.to_csv(os.path.join(od, "movebench_comparison.csv"), index=False)
    summ = dict(study_id=mcfg["study_id"], created=now_utc(), code_versions=code_versions(),
                protocol=json.load(open(os.path.join(_pdir(cfg), "protocol.json"))) if os.path.exists(
                    os.path.join(_pdir(cfg), "protocol.json")) else None,
                lattice=dict(res_deg=lat.res, ny=lat.ny, nx=lat.nx), bundle=(b or {}).get("meta"),
                best=_best(comp), nomove_check=_nomove_check(sd, comp))
    with open(os.path.join(od, "movebench_summary.json"), "w") as f:
        json.dump(summ, f, indent=1, default=str)
    return comp


def compare(ours, mcfg):
    """Our rows + the release's baselines (same study / timescale / split); rank by energy score (1 = best)."""
    p = os.path.join(release_dir(mcfg), "baseline_scores.csv")
    keep = ["study_id", "timescale", "split_key", "method", "covariate_set", "energy_score", "accuracy",
            "calibration", "n_steps_scored"]
    o = ours.assign(source="naturenet", covariate_set="naturenet_env")
    frames = [o]
    if os.path.exists(p):
        bl = pd.read_csv(p)
        bl = bl[bl["study_id"] == mcfg["study_id"]]
        bl = bl.drop_duplicates(["run_key", "split_key"]) if "run_key" in bl else bl.drop_duplicates()
        have = set(zip(ours["timescale"], ours["split_key"]))
        bl = bl[[(t, s) in have for t, s in zip(bl["timescale"], bl["split_key"])]]
        frames.append(bl[[c for c in keep if c in bl.columns]].assign(source="movebench"))
    else:
        print(f"WARNING: {p} missing; comparison has our rows only")
    c = pd.concat(frames, ignore_index=True, sort=False)
    c["rank"] = c.groupby(["timescale", "split_key"])["energy_score"].rank(method="min")
    return c.sort_values(["timescale", "split_key", "energy_score"]).reset_index(drop=True)


def _nomove_check(sd, comp):
    out = {}
    for p in sorted(glob.glob(os.path.join(sd, "check_nomove__*.json"))):
        r = json.load(open(p))
        bl = comp[(comp["source"] == "movebench") & (comp["method"] == "baseline_nomove") &
                  (comp["timescale"] == r["timescale"]) & (comp["split_key"] == r["split_key"])]
        ref = float(bl["energy_score"].iloc[0]) if len(bl) else None
        ok = None if ref is None or r["energy_score"] is None else bool(abs(r["energy_score"] - ref) <= 1e-3 * ref)
        if ok is False:
            print(f"WARNING: no-move check {r['timescale']} {r['split_key']}: ours {r['energy_score']:.2f} vs "
                  f"release {ref:.2f} (scoring path mismatch)")
        out[f"{r['timescale']}__{r['split_key']}"] = dict(ours=r["energy_score"], release=ref, match=ok)
    return out


def _best(comp):
    out = {}
    for (ts, sp), g in comp.groupby(["timescale", "split_key"]):
        ours = g[g["source"] == "naturenet"]
        mb = g[g["source"] == "movebench"]
        if not len(ours):
            continue
        bo = ours.loc[ours["energy_score"].idxmin()]
        r = dict(best_naturenet=bo["method"], energy=float(bo["energy_score"]), rank=int(bo["rank"]), n_methods=len(g))
        if len(mb):
            bm = mb.loc[mb["energy_score"].idxmin()]
            r.update(best_movebench=f"{bm['method']}[{bm.get('covariate_set')}]", movebench_energy=float(
                bm["energy_score"]), gap_m=float(bo["energy_score"] - bm["energy_score"]))
            rw = mb[mb["method"] == "baseline_randomwalk"]
            if len(rw):
                r["vs_movebench_randomwalk_m"] = float(bo["energy_score"] - rw["energy_score"].min())
        out[f"{ts}__{sp}"] = r
    return out


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("stage", choices=["protocol", "folds", "score"])
    ap.add_argument("-y", "--config", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    fn = dict(protocol=build_protocol, folds=build_folds, score=score)[a.stage]
    fn(cfg, a.force)


if __name__ == "__main__":
    main()
