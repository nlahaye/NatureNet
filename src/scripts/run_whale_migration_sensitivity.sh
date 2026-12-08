#!/usr/bin/env bash
# Whale reward analysis without migration (Nov-Dec and south-of-32 N fixes removed).
# Runs naturenet/config/v2/sensitivity/whales_no_migration_plan.yaml with the SIT-FUSE local launcher.
# Completed jobs are skipped (launcher markers / creates); failed jobs rerun with RERUN_FAILED=1.
#
#   bash scripts/run_whale_migration_sensitivity.sh            # Arm A + Arm B refits + comparisons (no CV)
#   STAGE=A bash scripts/run_whale_migration_sensitivity.sh    # Arm A only (CPU, filtered steps, same rewards)
#   STAGE=B bash scripts/run_whale_migration_sensitivity.sh    # Arm B only (mask, refit on GPU, projections, habitat)
#   STAGE=cv bash scripts/run_whale_migration_sensitivity.sh   # optional K = 5 CV on the masked data (HIQL + SWIRL, LL table)
#   STAGE=compare bash scripts/run_whale_migration_sensitivity.sh  # comparisons + null AMI only
#   STAGE=status bash scripts/run_whale_migration_sensitivity.sh
#   DRY_RUN=1 ... prints the jobs without running them
set -euo pipefail

# ------------------------------------------------------------------ settings (all set here)
NN_SRC=/home/nlahaye/NatureNet/src
PY=/home/nlahaye/SIT_FUSE/.pixi/envs/default/bin/python
PLAN=naturenet/config/v2/sensitivity/whales_no_migration_plan.yaml
FILTERS=naturenet/config/v2/sensitivity/whales_no_migration_filters.yaml
R=/data/nlahaye/NatureNet/Blue_Whale_v2
NM=${R}/sensitivity/no_migration
STATE_DIR=/data/nlahaye/NatureNet/launcher/whale_no_migration
GPUS=8
CPUS=48
STAGE=${STAGE:-all}            # all | A | B | cv | compare | status
DRY_RUN=${DRY_RUN:-0}
RERUN_FAILED=${RERUN_FAILED:-0}
export JAX_COMPILATION_CACHE_DIR=/data/nlahaye/NatureNet/jax_cache

cd "${NN_SRC}"
mkdir -p "${NM}/configs" "${STATE_DIR}"

# ------------------------------------------------------------------ input checks (warn and continue)
warn() { echo "WARNING: $*" >&2; }
for f in "${PLAN}" "${FILTERS}" \
         naturenet/config/v2/swirl/whales_hiql_final_kin_k5.yaml \
         naturenet/config/v2/swirl/whales_swirl_s2_final_kin_k5.yaml \
         naturenet/config/v2/swirl/whales_reward_env_projection_hiql.yaml \
         naturenet/config/v2/swirl/whales_reward_env_projection_s2_kin.yaml \
         naturenet/config/v2/drivers/whales_habitat_tests.yaml \
         naturenet/config/v2/drivers/whales_habitat_rule_features.yaml; do
  [ -e "$f" ] || warn "missing $f (jobs that use it will fail; others continue)"
done
grep -q "__run_sync_v2_configs__" naturenet/config/v2/swirl/whales_hiql_final_kin_k5.yaml 2>/dev/null \
  && warn "whale v2 configs not synced; run naturenet.environment.sync_v2_configs first"
for d in "${R}/final/hiql_kin/reward_env_projection" "${R}/final/swirl_kin/reward_env_projection_s2" \
         "${R}/final/hiql_kin/plots/series_hiavi_s1" "${R}/final/swirl_kin/plots/series_linear_s2"; do
  [ -d "$d" ] || warn "missing reference output $d (comparisons against it will fail)"
done
[ -e "${R}/folds/folds_5_seed0.json" ] || warn "missing ${R}/folds/folds_5_seed0.json (CV would build new folds)"

# ------------------------------------------------------------------ job selection
A_JOBS="cfg_proj proj_filtered cfg_hab hab_filtered cmp_filtered"
B_JOBS="mask cfg_refit refit plot_refit cfg_refit_proj proj_refit cfg_hab_refit hab_refit cmp_refit cmp_refit_vs_filtered ami_null"
CV_JOBS="mask cfg_cv cv_hiql cv_swirl_arhmm cv_swirl cv_ll"
CMP_JOBS="cmp_filtered cmp_refit cmp_refit_vs_filtered ami_null"
case "${STAGE}" in
  all)     ONLY="${A_JOBS} ${B_JOBS}" ;;
  A)       ONLY="${A_JOBS}" ;;
  B)       ONLY="${B_JOBS}" ;;
  cv)      ONLY="${CV_JOBS}" ;;
  compare) ONLY="${CMP_JOBS}" ;;
  status)  exec "${PY}" -m sit_fuse.local_launcher status "${PLAN}" ;;
  *) echo "unknown STAGE=${STAGE}"; exit 1 ;;
esac

ARGS=(run "${PLAN}" --gpus "${GPUS}" --cpus "${CPUS}" --only ${ONLY})
[ "${DRY_RUN}" = 1 ] && ARGS+=(--dry-run)
[ "${RERUN_FAILED}" = 1 ] && ARGS+=(--rerun-failed)
echo "launcher: STAGE=${STAGE} state=${STATE_DIR} outputs=${NM}"
"${PY}" -m sit_fuse.local_launcher "${ARGS[@]}" || warn "launcher exited with failures; see ${STATE_DIR}/logs"

# ------------------------------------------------------------------ summary of the verdicts written so far
if [ "${DRY_RUN}" != 1 ] && ls "${NM}"/compare/sensitivity_summary_*.csv >/dev/null 2>&1; then
  echo; echo "verdicts (${NM}/compare):"
  for f in "${NM}"/compare/sensitivity_summary_*.csv; do
    "${PY}" - "$f" <<'EOF'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1]); r = d[d["ref_mode"].astype(str) == "ALL"].iloc[0]
print(f"  {sys.argv[1].split('sensitivity_summary_')[1][:-4]:38s} {r['verdict']:11s} {r['notes']}")
EOF
  done
fi
