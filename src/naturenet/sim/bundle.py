"""
SWIRL model bundle for simulation.

    b = load_swirl_bundle(s1_npz, trans_prob_npz=None, states_glob=None, actions_glob=None, train_groups=None)

``s1_npz`` is the S-1 final file ``<out_dir>/<run_uid>_<K>_<seed>_naturenet_iter2_S1_temp_2_KF_<k>.npz`` (keys
new_logpi0 (K), new_log_Ps (K, K), new_Rs (W1, b1, W2, b2), new_reward (K, 1, S), temps). The abstract transition
T is either the pooled ``<df_run_uid>_trans_prob_abstract_env.npz`` (``trans_prob_npz``; includes test animals,
so flagged) or rebuilt from the train animals' ``*_states_abstract_env.pkl`` / ``*_actions.pkl`` exactly as
swirl_data.trans_prob_from_segments (no test leakage). ``save_bundle`` writes one npz + a JSON sidecar.
"""
from __future__ import annotations

import glob
import json
import os
import pickle

import numpy as np

from naturenet.telemetry.provenance import code_versions, file_record, now_utc


def s1_name(out_dir, run_uid, K, seed, fold=None):
    tag = "" if fold is None else f"_KF_{int(fold)}"
    return os.path.join(out_dir, f"{run_uid}_{int(K)}_{int(seed)}_naturenet_iter2_S1_temp_2{tag}.npz")


def _as_rs(rs):
    return tuple(np.asarray(r, dtype=np.float64) for r in rs)


def _load_pickle_list(path):
    with open(path, "rb") as f:
        try:
            return pickle.load(f)
        except Exception:  # noqa: BLE001
            return list(np.load(path, allow_pickle=True))


def train_trans_prob(states_glob, actions_glob, n_states, train_groups=None, fill_unobserved="self_loop"):
    from naturenet.environment.grid_utils import N_ACTIONS, accumulate_counts, base_uid, counts_to_trans_prob
    s_sfx, a_sfx = "_states_abstract_env.pkl", "_actions.pkl"
    states = {os.path.basename(p)[:-len(s_sfx)]: p for p in glob.glob(states_glob)}
    actions = {os.path.basename(p)[:-len(a_sfx)]: p for p in glob.glob(actions_glob)}
    keep = None if train_groups is None else set(map(str, train_groups))
    counts, sa = {}, {}
    n_used = 0
    for key in sorted(set(states) & set(actions)):
        if keep is not None and base_uid(key) not in keep:
            continue
        S, A = _load_pickle_list(states[key]), _load_pickle_list(actions[key])
        for s, a in zip(S, A):
            s, a = np.asarray(s), np.asarray(a)
            if len(s) == len(a) + 1 and len(a):
                counts, sa = accumulate_counts(s, a, counts=counts, sa_counts=sa)
        n_used += 1
    if not n_used:
        raise FileNotFoundError(f"no matching states/actions for {states_glob} / {actions_glob}")
    return counts_to_trans_prob(counts, sa, n_states, N_ACTIONS, fill_unobserved=fill_unobserved,
                                fill_states=range(n_states)), n_used


def load_swirl_bundle(s1_npz, trans_prob_npz=None, states_glob=None, actions_glob=None, train_groups=None):
    z = np.load(s1_npz, allow_pickle=True)
    reward = np.asarray(z["new_reward"], np.float64)
    K, S = reward.shape[0], reward.shape[-1]
    temps = np.asarray(z["temps"], np.float64) if "temps" in z else np.ones(K)
    b = dict(logpi0=np.asarray(z["new_logpi0"], np.float64), log_Ps=np.asarray(z["new_log_Ps"], np.float64),
             Rs=_as_rs(z["new_Rs"]), reward=reward, temps=temps, K=K, S=S)
    meta = dict(s1=file_record(s1_npz), created=now_utc(), code_versions=code_versions())
    if states_glob and actions_glob:
        T, n = train_trans_prob(states_glob, actions_glob, S, train_groups)
        meta.update(trans_prob="train_segments", n_train_animals=n, test_leakage=False)
    elif trans_prob_npz:
        import sparse
        T = sparse.load_npz(trans_prob_npz)
        meta.update(trans_prob=file_record(trans_prob_npz), test_leakage=True)
        print("WARNING: pooled abstract T includes test animals; pass states/actions globs + train groups to avoid it")
    else:
        T = None
        meta.update(trans_prob=None)
    b["T"] = T
    b["meta"] = meta
    return b


def save_bundle(path, b):
    T = b.get("T")
    Td = None if T is None else (T.todense() if hasattr(T, "todense") else np.asarray(T))
    W1, b1, W2, b2 = b["Rs"]
    np.savez(path, logpi0=b["logpi0"], log_Ps=b["log_Ps"], W1=W1, b1=b1, W2=W2, b2=b2, reward=b["reward"],
             temps=b["temps"], **({} if Td is None else dict(T=Td)))
    with open(os.path.splitext(path)[0] + ".json", "w") as f:
        json.dump(dict(b.get("meta", {}), K=int(b["K"]), S=int(b["S"])), f, indent=1, default=str)
    return path


def load_bundle(path):
    z = np.load(path)
    b = dict(logpi0=z["logpi0"], log_Ps=z["log_Ps"], Rs=(z["W1"], z["b1"], z["W2"], z["b2"]), reward=z["reward"],
             temps=z["temps"], T=z["T"] if "T" in z else None)
    b["K"], b["S"] = b["reward"].shape[0], b["reward"].shape[-1]
    mp = os.path.splitext(path)[0] + ".json"
    b["meta"] = json.load(open(mp)) if os.path.exists(mp) else {}
    return b
