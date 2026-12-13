"""
Forward projection with learned movement rewards (proof of concept).

    lattice    planning grid (coarsened env grid), 9-action neighbour table, barriers, cell -> abstract state
    bundle     SWIRL S-1 parameters (pi0, mode transitions, rewards, temps) + abstract T, with provenance
    solver     soft value iteration matching naturenet.models.irl (gamma 0.95, temperature, 100 iterations)
    modes      reward-mode (intention) transitions: log_Ps[z] + MLP(onehot(state)), as SWIRL comp_log_transP
    policies   persistence random walk, frozen abstract-state policy, planned lattice policy, clogit lattice policy
    rollout    ensembles of trajectories with mode switching and empirical per-mode step lengths
    scenarios  barrier (dynamics only), relabel (conditional sensitivity), alt_scenes (representation consistent)
    evaluate   horizon metrics: endpoint error, energy score, coverage, displacement KS, occupancy divergences,
               boundary / trapping rates, grouped bootstrap
    synthetic  known-reward landscape + NatureNet-format files + oracle bundle for end-to-end tests
    run_sim    CLI (replay_policy | solve_and_rollout | scenario_compare), resumable, run_meta.json provenance

Kept inside NatureNet (not a separate repo) because it reuses NatureNet's action codes, state files and SWIRL
semantics directly; it imports nothing from SIT-FUSE and can be extracted later if a second consumer appears.
"""
