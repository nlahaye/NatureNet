#!/usr/bin/env bash
# Restart the whale multi-agent decision-scales history variants (S1_N2_hist, S1_N3_hist, S2_N2_R2; screen, K=5,
# observed CV only) in their own launcher, next to the running SWIRL-scales resume and null launchers.
#   SWIRL-scales history variants -> GPUs $GPUS (GPU_SHARE each)
#   HIQL-scales  history variants -> CPU only (plan_jobs runs hiql_scales with JAX_PLATFORMS=cpu); INCLUDE_HIQL_HIST=0 skips
# Job ids match the screen plans (same configs, options and state dir), so markers, claims and cached independent fits
# are shared: nothing finished is redone and a job claimed by another live launcher is not started twice.
# Interrupted / stopped jobs restart from the beginning of their CV pass (only cached independent fits are reused).
#
#   bash scripts/run_ma_hist_v2.sh check     # GPU / CPU preflight + which hist jobs are pending, failed, done
#   bash scripts/run_ma_hist_v2.sh dry       # plan + launcher dry run (what would start, where)
#   bash scripts/run_ma_hist_v2.sh           # plan + preflight + start detached (log: $LOG)
#   bash scripts/run_ma_hist_v2.sh status    # launcher status of the hist jobs
#   bash scripts/run_ma_hist_v2.sh stop      # stop this launcher (jobs are marked failed; rerun with this script)
set -euo pipefail

# ----------------------------------------------------------------------------- settings
NN_SRC=/home/nlahaye/NatureNet/src
PY=/home/nlahaye/SIT_FUSE/.pixi/envs/default/bin/python
S=/data/nlahaye/NatureNet/launcher
STATE="$S/ma_kin_tools"                                 # same state dir as the screen (shared markers / claims)
PLAN="$S/ma_v2_hist_whales.yaml"
LOG="$S/ma_v2_hist_whales.out"
PIDFILE="$S/ma_v2_hist_whales.pid"
CFG_SWIRL=naturenet/config/v2/swirl/whales_scales_multiagent_swirl_kin.yaml
CFG_HIQL=naturenet/config/v2/swirl/whales_scales_multiagent_kin.yaml
OPTS="@K=5@skip_null"                                   # = the screen entries (job names / ids depend on these)
HIST_VARIANTS="S1_N2_hist S1_N3_hist S2_N2_R2"
INCLUDE_HIQL_HIST=1                                     # 1 = also restart the three stopped HIQL hist jobs (CPU)
GPUS="2,3,5,6"
GPU_SHARE=0.5                                           # XLA preallocates 0.95 * share of a GPU per job
MA_CPUS=4                                               # CPUs per job
CPUS=24                                                 # this launcher's CPU budget (3 SWIRL + 3 HIQL jobs x 4)
MIN_FREE_FRAC=0.50                                      # a target GPU needs >= this fraction of its memory free
GPU_POLICY=free_only                                    # free_only = use only target GPUs that pass | abort | ignore
HOST_CPUS=48
OTHER_LAUNCHER_CPUS=40                                  # resume (16) + nulls (24) budgets, for the CPU warning
# ----------------------------------------------------------------------------- end settings

ACTION="${1:-run}"
cd "$NN_SRC"
ONLY=()
for v in $HIST_VARIANTS; do
  ONLY+=("msc_obs.*swirl-scales.K5.screen.variant${v}_K5_partobs" "msc_merge.*swirl-scales.K5.screen.variant${v}")
  [ "$INCLUDE_HIQL_HIST" = "1" ] && ONLY+=("msc_obs.*hiql-scales.K5.screen.variant${v}_K5_partobs" \
                                           "msc_merge.*hiql-scales.K5.screen.variant${v}")
done

make_plan() {
  local args=(--out "$PLAN" --state_dir "$STATE" --gpus "$GPUS" --cpus "$CPUS" --gpu_share "$GPU_SHARE"
              --ma_cpus "$MA_CPUS" --scales_multiagent "$CFG_SWIRL@backends=swirl_scales$OPTS")
  [ "$INCLUDE_HIQL_HIST" = "1" ] && args+=(--scales_multiagent "$CFG_HIQL@backends=hiql_scales$OPTS")
  "$PY" -m naturenet.models.irl.plan_jobs "${args[@]}"
}

gpu_check() {   # prints the usable target GPUs (comma list) on stdout, notes on stderr
  local need_frac="$MIN_FREE_FRAC" ok=() bad=()
  if ! command -v nvidia-smi >/dev/null; then echo "WARNING: nvidia-smi not found; GPU check skipped" >&2; echo "$GPUS"; return; fi
  IFS=, read -ra want <<< "$GPUS"
  while IFS=, read -r idx used total; do
    idx=${idx// /}; used=${used// /}; total=${total// /}
    for g in "${want[@]}"; do
      [ "$g" = "$idx" ] || continue
      free=$((total - used))
      if awk -v f="$free" -v t="$total" -v n="$need_frac" 'BEGIN{exit !(f >= n * t)}'; then ok+=("$g")
      else bad+=("$g"); fi
      echo "  GPU $idx: ${used}/${total} MiB used, ${free} MiB free" >&2
    done
  done < <(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits)
  if [ ${#bad[@]} -gt 0 ]; then
    echo "WARNING: GPU(s) ${bad[*]} have < ${MIN_FREE_FRAC} of memory free (another launcher's jobs; separate launchers" \
         "do not share GPU budgets)" >&2
    case "$GPU_POLICY" in
      abort) echo "aborting (GPU_POLICY=abort)" >&2; return 1 ;;
      ignore) echo "$GPUS"; return ;;
    esac
  fi
  [ ${#ok[@]} -eq 0 ] && { echo "no usable target GPU" >&2; return 1; }
  if [ ${#ok[@]} -eq 1 ]; then echo "${ok[0]},"; else (IFS=,; echo "${ok[*]}"); fi   # "3," = id 3 (not 3 GPUs)
}

cpu_check() {
  local tot=$((OTHER_LAUNCHER_CPUS + CPUS))
  echo "  CPU budgets: other launchers ${OTHER_LAUNCHER_CPUS} + this ${CPUS} = ${tot} of ${HOST_CPUS};" \
       "load average $(cut -d' ' -f1-3 /proc/loadavg)"
  [ "$tot" -gt "$HOST_CPUS" ] && echo "WARNING: CPU oversubscribed; all fits slow down. Lower CPUS (12 = SWIRL hist" \
       "only, HIQL hist queue) or set INCLUDE_HIQL_HIST=0" || true
}

case "$ACTION" in
  check)
    make_plan >/dev/null
    echo "GPU preflight (targets $GPUS):"; G=$(gpu_check) && echo "  usable: $G" || true
    cpu_check
    "$PY" -m sit_fuse.local_launcher status "$PLAN" --only "${ONLY[@]}" ;;
  dry)
    make_plan
    G=$(gpu_check); cpu_check
    "$PY" -m sit_fuse.local_launcher run "$PLAN" --dry-run --gpus "$G" --cpus "$CPUS" --rerun-failed --only "${ONLY[@]}" ;;
  run)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "hist launcher already running (pid $(cat "$PIDFILE"))"; exit 0; fi
    make_plan
    G=$(gpu_check); cpu_check
    echo "starting hist launcher on GPUs $G, $CPUS CPUs -> $LOG"
    # --rerun-failed: the stopped HIQL hist jobs carry failed markers (one retry per invocation)
    setsid nohup "$PY" -m sit_fuse.local_launcher run "$PLAN" --gpus "$G" --cpus "$CPUS" --rerun-failed \
      --only "${ONLY[@]}" >> "$LOG" 2>&1 < /dev/null &
    echo $! > "$PIDFILE"; echo "pid $(cat "$PIDFILE")" ;;
  status)
    "$PY" -m sit_fuse.local_launcher status "$PLAN" --only "${ONLY[@]}"
    [ -f "$LOG" ] && tail -n 20 "$LOG" || true ;;
  stop)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      kill -TERM -- "-$(cat "$PIDFILE")" 2>/dev/null || kill -TERM "$(cat "$PIDFILE")"; echo "stopped"; else echo "not running"; fi ;;
  *) echo "usage: $0 [check|dry|run|status|stop]"; exit 2 ;;
esac
