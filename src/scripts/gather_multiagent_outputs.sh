#!/usr/bin/env bash
# Gather every multi-agent output that exists so far (finished or still running) for both species, without touching
# the running launcher: a progress snapshot (job status, elapsed time, ETA, log tails, interim per-held-out-animal CV
# rows parsed from the logs of running obs jobs) plus zips of the finished results, CV parts, final fits, level and
# downstream outputs, and the launcher plans / logs / markers.
#
#   bash scripts/gather_multiagent_outputs.sh            # both species
#   DRY=1 bash scripts/gather_multiagent_outputs.sh      # progress snapshot + gather counts / sizes, no zips
#
# Output per species: /data/nlahaye/NatureNet/gathered/<sp>_multiagent_<stamp>/
#   progress/PROGRESS.md, progress/jobs.csv, progress/parsed/ma_cv_rows*.csv, progress/tails/...
#   <group>.zip (ma_results ma_parts ma_final_npz ma_levels ma_downstream progress launcher), MANIFEST.csv, SUMMARY.md
set -euo pipefail

# ----------------------------------------------------------------------------- settings
NN_SRC=/home/nlahaye/NatureNet/src
PY=/home/nlahaye/SIT_FUSE/.pixi/envs/default/bin/python
S=/data/nlahaye/NatureNet/launcher                     # launcher root (plans + state dirs)
STATE="$S/ma_kin_tools"                                # shared multi-agent state dir (v2 plan and older scripts)
OUT_ROOT=/data/nlahaye/NatureNet/gathered
STAMP=$(date +%Y%m%d_%H%M)
SPECIES="sharks whales"
R_sharks=/data/nlahaye/NatureNet/Hammerhead_Out_v2
R_whales=/data/nlahaye/NatureNet/Blue_Whale_v2
MATCH_sharks=shark                                     # regex on job id / command / plan path
MATCH_whales=whale
# plans to report (globs; missing ones are skipped). Jobs of older plans on the same state dir that are not in these
# plans are still listed from $STATE (markers / claims / logs), without dependency information.
PLANS=("$S/ma_v2_screen*.yaml" "$S/ma_v2_full*.yaml" "$S/ma_v2_levels_*.yaml" "$S/ma_v2_downstream_*.yaml"
       "$S/shark_swirl_kin_ma_screen.yaml" "$S/shark_swirl_kin_ma_full.yaml")
EXTRA_STATE_DIRS=("$STATE")
PARSE_SPEC=naturenet/config/v2/gather/multiagent_progress.yaml
GATHER_SPEC=naturenet/config/v2/gather/multiagent_outputs.yaml
TAIL_LINES=60                                          # log lines kept per started job
ALL_ATTEMPTS=0                                         # 1 = also parse rows of earlier, interrupted attempts
SKIP_GROUPS=""                                         # e.g. ma_final_npz (comma-separated)
ENABLE_GROUPS=""                                       # ma_independent_fits = cached per-animal fits (large .pkl)
SPLIT_MB=1900
MAX_FILE_MB=200
DRY="${DRY:-0}"
# ----------------------------------------------------------------------------- end settings

cd "$NN_SRC"
for sp in $SPECIES; do
  R_var="R_$sp"; R="${!R_var}"; M_var="MATCH_$sp"; M="${!M_var}"
  OUT="$OUT_ROOT/${sp}_multiagent_${STAMP}"
  P="$OUT/progress"
  echo "== $sp -> $OUT"
  pargs=(--plans "${PLANS[@]}" --state_dirs "${EXTRA_STATE_DIRS[@]}" --parse "$PARSE_SPEC" --match "$M"
         --out "$P" --tail "$TAIL_LINES")
  [ "$ALL_ATTEMPTS" = "1" ] && pargs+=(--all_attempts)
  "$PY" -m naturenet.misc.launcher_progress "${pargs[@]}" || echo "WARNING: $sp progress snapshot failed"

  gargs=(-y "$GATHER_SPEC" --vars "SP=$sp" "R=$R" "S=$S" "STATE=$STATE" "P=$P" --out "$OUT_ROOT" --stamp "$STAMP"
         --split_mb "$SPLIT_MB" --max_file_mb "$MAX_FILE_MB")
  [ -n "$SKIP_GROUPS" ] && gargs+=(--skip "$SKIP_GROUPS")
  [ -n "$ENABLE_GROUPS" ] && gargs+=(--enable "$ENABLE_GROUPS")
  [ "$DRY" = "1" ] && gargs+=(--dry_run)
  "$PY" -m naturenet.misc.gather_outputs "${gargs[@]}" || echo "WARNING: $sp gather failed"
  [ -f "$P/PROGRESS.md" ] && sed -n '1,40p' "$P/PROGRESS.md"
done
echo "done ($OUT_ROOT/*_multiagent_${STAMP})"
