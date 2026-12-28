"""
Known-answer tests for the number of modes and for one reward against a reward per mode (plan 16), on simulated animals.

    python -m naturenet.models.irl.mode_count_known -y naturenet-terrestrial-studies/config/swirl/mode_count_known.yaml --case three
    python -m naturenet.models.irl.mode_count_known -y ... --gate        # reads all cases; exit status 1 when one failed

============== ===========================================================================================================
``one_reward`` two modes that move differently and want the same habitat. Two modes must be chosen; a reward per mode must
               not pass against the shared one, and the shared reward must be recovered.
``two``        two modes that want opposite habitat. Two modes must be chosen; a reward per mode must pass.
``three``      three modes with different rewards and movement. Three must be chosen, not four, and found at the right steps.
============== ===========================================================================================================

In ``one_reward`` the modes differ in movement only, and strongly (rates apart by exp(4)). With exp(2.4) the number of modes and
the reward were still right, but only 70 % of single steps were put in the right mode (64 % by always naming the common one).

Uses the simulator of ``map_swirl_known`` and the settings (``grow``, iterations) of the real fits.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import yaml

from naturenet.models.irl import map_swirl as ms
from naturenet.models.irl import map_swirl_known as mk
from naturenet.models.ssf.run_choice_benchmark import grouped_bootstrap_gain

CASES = {"one_reward": ("one_reward", 2), "two": ("modes", 2), "three": ("three", 3)}
DEFAULT = dict(mk.DEFAULT, n_animals=16, n_starts=3, max_iter_more=400)


def run_case(case, cfg, out_dir=None):
    o = {**DEFAULT, **(cfg or {})}
    world, true_k = CASES[case]
    tr, lay, rewards, modes, grid, _ = mk.simulate(world, o, np.random.default_rng(int(o["seed"]) + 20 + list(CASES).index(case)))
    ch = mk.choices(tr, lay, grid, o)
    k = ch.first.groupby("uid").cumcount().to_numpy() + 1                 # the choice sets skip each track's first step
    z = modes.set_index(["uid", "k"])["mode"].loc[list(zip(ch.uid, k))].to_numpy()
    own = dict(move=["ring"], reward=["env"])
    c = dict(groups=dict(env=["hill", "forest"]), switching=[], models=dict(own=own, shared=dict(own, share_reward="own")),
             **{a: o[a] for a in ("n_folds", "seed", "l2_grid", "n_starts", "max_iter", "max_iter_more")})
    folds, rows, held = ms.folds_of(ch, c), [], {}
    first = None
    for f, test in enumerate(folds):
        one = prev = ms.fit_fold(ch, own, c, test, 1)
        fits = {"own_k1": one}
        for K in range(2, true_k + 2):
            prev = fits[f"own_k{K}"] = ms.fit_fold(ch, own, c, test, K, one, prev if K > 2 else None)
        if true_k == 2:
            fits["shared_k2"] = ms.fit_fold(ch, c["models"]["shared"], c, test, 2, one)
        first = first or fits
        for m, r in fits.items():
            rows.append(pd.DataFrame(dict(stratum_id=ch.sid, group=ch.uid, model=m, logp=r["logp_total"]))[test])
            held.setdefault(m, np.zeros((ch.n, r["modes"].shape[1])))[test] = r["modes"][test]
    sc = pd.concat(rows, ignore_index=True)
    gain = lambda a, b: grouped_bootstrap_gain(sc, a, b, 1000, 0)
    ok = lambda g: g["ci95"][0] > 0 and g["gain"] >= ms.MIN_GAIN
    s = dict(case=case, true_k=true_k, n_steps=ch.n, n_animals=int(o["n_animals"]))
    s["choice_of_k"] = ms.choose_k(lambda a, b: gain(f"own_k{a}", f"own_k{b}"), list(range(1, true_k + 2)))
    s["modes_right"] = ms.same_mode(held[f"own_k{true_k}"].argmax(1), z, max(true_k, 3))
    s["largest_mode_share"] = float(np.bincount(z).max() / len(z))
    checks = dict(right_number_chosen=s["choice_of_k"]["chosen_k"] == true_k, modes_found=s["modes_right"] > s["largest_mode_share"] + 0.1)
    name = "shared_k2" if case == "one_reward" else f"own_k{true_k}"
    rm = mk.reward_map(ch, None, c, first[name], lay, true_k)
    r = np.array([[mk.corr(a, b) for b in rewards] for a in rm])
    from scipy.optimize import linear_sum_assignment
    s["reward_correlation"] = [float(x) for x in r[linear_sum_assignment(-r)]]
    checks["rewards_recovered"] = min(s["reward_correlation"]) > 0.9
    if true_k == 2:
        s["own_reward_per_mode"] = gain("own_k2", "shared_k2")
        want = case == "two"
        checks["own_rewards_kept" if want else "own_rewards_not_kept"] = ok(s["own_reward_per_mode"]) == want
    s["checks"] = {a: bool(b) for a, b in checks.items()}
    s["passed"] = all(s["checks"].values())
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        p = os.path.join(out_dir, f"{case}.json")
        with open(p + ".tmp", "w") as f:
            json.dump(s, f, indent=1, default=float)
        os.replace(p + ".tmp", p)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-y", "--yaml", required=True)
    ap.add_argument("--case", choices=list(CASES))
    ap.add_argument("--gate", action="store_true")
    a = ap.parse_args(argv)
    with open(a.yaml) as f:
        cfg = yaml.safe_load(f)
    od = cfg.pop("out_dir")
    if a.case:
        print(json.dumps(run_case(a.case, cfg, od), indent=1, default=float))
    if a.gate:
        bad, res = [], {}
        for c in CASES:
            p = os.path.join(od, f"{c}.json")
            res[c] = json.load(open(p)) if os.path.exists(p) else dict(passed=False, checks={"finished": False})
            bad += [f"{c}: {k}" for k, v in res[c]["checks"].items() if not v]
        with open(os.path.join(od, "mode_count_known_summary.json"), "w") as f:
            json.dump(dict(all_passed=not bad, failed=bad, cases=res), f, indent=1)
        if bad:
            raise SystemExit("known-answer tests failed: " + "; ".join(bad))
        with open(os.path.join(od, "PASSED"), "w") as f:
            f.write("all known-answer tests passed\n")
        print("all known-answer tests passed")


if __name__ == "__main__":
    main()
