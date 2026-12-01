#!/usr/bin/env bash
# Stop selected multi-agent screen jobs, then run the time-shift null pass on the screen configs that finished.
# Generic: the species block, the stop patterns and the NULL_ENTRIES table are the only species-specific parts.
# Defaults: blue whales (v2), stop the three HIQL switching-history scales jobs (S1_N2_hist, S1_N3_hist, S2_N2_R2).
#
#   bash scripts/run_ma_nulls_v2.sh <stage>
#     stop     kill the STOP_PATTERNS jobs (whole process group; the screen launcher is never touched). The running
#              screen launcher marks them failed and starts its queued jobs (SWIRL scales) in the freed CPUs.
#     status   launcher_progress snapshot of the screen and null plans
#     configs  derived null-pass configs (n_null, null_test_variants); refuses any config whose observed parts
#              would not be reused (fingerprint check)
#     nulls    plan + second launcher (own state dir, CPU / GPU budget) for the null replicates and the merges
#     plots    STAGE=ma run_available_outputs (plots + summaries of whatever finished)
#     all      stop -> configs -> nulls -> plots
#   DRY=1 bash scripts/run_ma_nulls_v2.sh <stage>     prints / dry-runs only
#
# Test: merged ma_summary.json (per variant p_gain, n_null; per K "selection" = p_gain_max over the null-tested
# kernels, i.e. the kernel choice is part of the null) and ma_scales_summary.csv (p_gain per scale variant).
set -euo pipefail

# ----------------------------------------------------------------------------- settings
NN_SRC=/home/nlahaye/NatureNet/src
PY=/home/nlahaye/SIT_FUSE/.pixi/envs/default/bin/python
S=/data/nlahaye/NatureNet/launcher
SPECIES=whales                                     # run_available_outputs_<species>.sh for the plots stage
C=naturenet/config/v2/swirl                        # source configs (relative to NN_SRC)

# screen launcher (left running)
SCREEN_PLAN="$S/ma_v2_screen.yaml"
SCREEN_STATE="$S/ma_kin_tools"

# jobs to stop: one extended regex per job, matched against the full command line (pgrep -f)
STOP_PATTERNS=(
  "run_scales_multiagent .*whales_scales_multiagent_kin\.yaml --backend hiql_scales --variant S1_N2_hist --K 5 --part obs"
  "run_scales_multiagent .*whales_scales_multiagent_kin\.yaml --backend hiql_scales --variant S1_N3_hist --K 5 --part obs"
  "run_scales_multiagent .*whales_scales_multiagent_kin\.yaml --backend hiql_scales --variant S2_N2_R2 --K 5 --part obs"
)
# the screen-plan job ids of the patterns above (checked for markers/<id>.failed after the kill)
STOP_IDS=(
  "msc_obs.swirl-whales-scales-multiagent-kin.hiql-scales.K5.screen.variantS1_N2_hist_K5_partobs"
  "msc_obs.swirl-whales-scales-multiagent-kin.hiql-scales.K5.screen.variantS1_N3_hist_K5_partobs"
  "msc_obs.swirl-whales-scales-multiagent-kin.hiql-scales.K5.screen.variantS2_N2_R2_K5_partobs"
)
# 1 = also stop the SWIRL-scales switching-history screen jobs (interim gains -1.7/step). Only running jobs can be
# stopped: rerun "stop" after S1_N3_hist / S2_N2_R2 start to stop those too.
STOP_SWIRL_HIST=0
SWIRL_HIST_PATTERNS=(
  "run_scales_multiagent .*whales_scales_multiagent_swirl_kin\.yaml --backend swirl_scales --variant S1_N2_hist --K 5 --part obs"
  "run_scales_multiagent .*whales_scales_multiagent_swirl_kin\.yaml --backend swirl_scales --variant S1_N3_hist --K 5 --part obs"
  "run_scales_multiagent .*whales_scales_multiagent_swirl_kin\.yaml --backend swirl_scales --variant S2_N2_R2 --K 5 --part obs"
)
KILL_GRACE_SEC=60                                  # TERM, then KILL after this many seconds

# null launcher (second launcher, own state dir; budgets add to the screen launcher's 20 CPUs / GPUs 0-3)
NULL_PLAN="$S/ma_v2_nulls_${SPECIES}.yaml"
NULL_STATE="$S/ma_v2_nulls_${SPECIES}"
NULL_CFG="$S/ma_v2_nulls_${SPECIES}_cfg"           # derived configs
GPUS="4,5"                                         # SWIRL null jobs (0.25 GPU share each); HIQL nulls are CPU-only
CPUS=24                                            # 48 total - 20 (screen launcher) - 4 spare
MA_CPUS=4                                          # CPUs per multi-agent job (= HIQL restarts in parallel)
NULL_CHUNK=1                                       # null replicates per job (1: finest priority / resume grain)

# finished screen configs that get the null pass:
#   flag | config (in $C) | backend | K | n_null | null_test_variants (comma; empty = config null_variants)
#        | scales variant (scales_multiagent only) | priority (higher starts first)
# n_null 20 (min p = 1/21 = 0.048). Raising n_null later (e.g. 50, min p 0.02) reuses the first 20 replicates: the
# shifts are drawn in order from the config seed. Kernels: all three screened kernels, so the selection test
# (best kernel vs the null max over the same kernels) covers picking proximity_wide after the screen.
K3="temporal,proximity,proximity_wide"
NULL_ENTRIES=(
  "multiagent|whales_multiagent_swirl_kin|swirl|5|20|$K3||100"                        # SWIRL +0.0099/step (8/10)
  "scales_multiagent|whales_scales_multiagent_kin|hiql_scales|5|20|$K3|S2_N1_R2|90"   # +0.0037 (28/42)
  "scales_multiagent|whales_scales_multiagent_kin|hiql_scales|5|20|$K3|S1_N2|80"      # +0.0018 (25/42)
  "scales_multiagent|whales_scales_multiagent_kin|hiql_scales|5|20|$K3|S3_N2_dur_R2|70"
  "multiagent|whales_multiagent_kin|hiavi|5|20|$K3||60"                               # HIQL primary (negative)
  "scales_multiagent|whales_scales_multiagent_kin|hiql_scales|5|20|$K3|S1_N1|50"
  "scales_multiagent|whales_scales_multiagent_kin|hiql_scales|5|20|$K3|S3_N1_dur|40"
  "multiagent|whales_multiagent_swirl_kin_coupling|swirl|5|20|temporal__coupling-align,proximity__coupling-align||30"
  "multiagent|whales_multiagent_kin_coupling|hiavi|5|20|temporal__coupling-align,temporal__coupling-matrix,proximity__coupling-align,proximity__coupling-matrix||20"
)
STAGE="${1:-status}"
DRY="${DRY:-0}"
# ----------------------------------------------------------------------------- end settings

cd "$NN_SRC"
export PYTHONPATH="$NN_SRC${PYTHONPATH:+:$PYTHONPATH}"

stop_jobs() {
  local pats=("${STOP_PATTERNS[@]}") pat pid pgid lpg n=0
  [ "$STOP_SWIRL_HIST" = "1" ] && pats+=("${SWIRL_HIST_PATTERNS[@]}")
  # process groups of running launchers (never signalled)
  lpg=" $(pgrep -f 'sit_fuse\.local_launcher run' | xargs -r -n1 ps -o pgid= -p | tr -d ' ' | sort -u | tr '\n' ' ') "
  declare -A groups=()
  for pat in "${pats[@]}"; do
    local found=0
    for pid in $(pgrep -f -- "$pat" || true); do
      [ "$pid" = "$$" ] && continue
      pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ') || continue
      [ -n "$pgid" ] || continue
      case "$lpg" in *" $pgid "*) echo "SKIP pid $pid: in a launcher's process group"; continue ;; esac
      groups[$pgid]="$pat"; found=1
    done
    [ "$found" = 1 ] || echo "not running: $pat"
  done
  for pgid in "${!groups[@]}"; do
    echo "process group $pgid  <- ${groups[$pgid]}"
    ps -e -o pgid=,pid=,etime=,args= | awk -v g="$pgid" '$1 == g {$1 = ""; print "   " $0}' | cut -c1-200
    n=$((n + 1))
  done
  [ "$n" -gt 0 ] || { echo "nothing to stop"; return 0; }
  [ "$DRY" = "1" ] && { echo "DRY: would send TERM to $n process group(s)"; return 0; }
  for pgid in "${!groups[@]}"; do kill -TERM -- "-$pgid" 2>/dev/null || true; done
  local t=0
  while [ "$t" -lt "$KILL_GRACE_SEC" ]; do
    local alive=0
    for pgid in "${!groups[@]}"; do pgrep -g "$pgid" > /dev/null && alive=1; done
    [ "$alive" = 0 ] && break
    sleep 5; t=$((t + 5))
  done
  for pgid in "${!groups[@]}"; do pgrep -g "$pgid" > /dev/null && { echo "KILL $pgid"; kill -KILL -- "-$pgid" || true; }; done
  sleep 10                                          # screen launcher polls every 5 s
  for id in "${STOP_IDS[@]}"; do
    if [ -f "$SCREEN_STATE/markers/$id.failed" ]; then echo "marked failed: $id"
    else echo "WARNING: no failed marker yet for $id (screen launcher not running? check status)"; fi
  done
  echo "the screen launcher keeps running and starts its queued jobs; do not rerun it with --rerun-failed"
}

status() {
  local plans=("$SCREEN_PLAN") out="$S/progress_ma_nulls_${SPECIES}"
  [ -f "$NULL_PLAN" ] && plans+=("$NULL_PLAN")
  if "$PY" -m naturenet.misc.launcher_progress --plans "${plans[@]}" --match "$SPECIES" --out "$out" --tail 0; then
    sed -n '1,/^## Interim/p' "$out/PROGRESS.md" | head -40
  else
    for p in "${plans[@]}"; do "$PY" -m sit_fuse.local_launcher status "$p"; done
  fi
}

make_configs() {   # $NULL_CFG/<config>.yaml per config + plan_jobs entries in $NULL_CFG/args (flag|spec|priority)
  mkdir -p "$NULL_CFG"
  : > "$NULL_CFG/args"
  local e flag cfg be ks nn ntv var pri
  declare -A ok=()
  for e in "${NULL_ENTRIES[@]}"; do
    IFS='|' read -r flag cfg be ks nn ntv var pri <<< "$e"
    if [ -z "${ok[$cfg]:-}" ]; then          # first entry of this config: derive + check every pair it feeds
      local sv=() vs="" e2 f2 c2 b2 k2 n2 t2 v2 p2
      if [ "$flag" = "scales_multiagent" ]; then
        for e2 in "${NULL_ENTRIES[@]}"; do
          IFS='|' read -r f2 c2 b2 k2 n2 t2 v2 p2 <<< "$e2"; [ "$c2" = "$cfg" ] && vs+="${vs:+,}$v2"
        done
        sv=(--scales_variants "$vs" --scales_backend "$be")
      fi
      echo "== $cfg"
      if "$PY" -m naturenet.misc.ma_null_configs --src "$C/$cfg.yaml" --out_dir "$NULL_CFG" --n_null "$nn" \
           --null_test_variants "$ntv" --K "$ks" "${sv[@]}"; then ok[$cfg]=1
      else ok[$cfg]=0; echo "SKIP $cfg (its observed parts would not be reused; see above)"; fi
    fi
    [ "${ok[$cfg]}" = 1 ] || continue
    if [ "$flag" = "scales_multiagent" ]; then
      echo "--scales_multiagent|$NULL_CFG/$cfg.yaml@backends=$be@K=$ks@variants=$var|$pri" >> "$NULL_CFG/args"
    else
      echo "--multiagent|$NULL_CFG/$cfg.yaml@backend=$be@K=$ks|$pri" >> "$NULL_CFG/args"
    fi
  done
  echo "wrote $(wc -l < "$NULL_CFG/args") plan entries -> $NULL_CFG/args"
}

nulls() {
  [ -s "$NULL_CFG/args" ] || make_configs
  [ -s "$NULL_CFG/args" ] || { echo "no null entries (every config failed the parts check)"; return 1; }
  local args=() flag spec pri
  while IFS='|' read -r flag spec pri; do args+=("$flag" "$spec"); done < "$NULL_CFG/args"
  "$PY" -m naturenet.models.irl.plan_jobs --out "$NULL_PLAN" --state_dir "$NULL_STATE" "${args[@]}" \
    --gpus "$GPUS" --cpus "$CPUS" --ma_cpus "$MA_CPUS" --null_chunk "$NULL_CHUNK"
  # priorities: every job group of an entry gets the entry's priority (obs reuse, nulls, merge)
  "$PY" - "$NULL_PLAN" "$NULL_CFG/args" <<'EOF'
import os, sys, yaml
plan_path, args_path = sys.argv[1:3]
plan = yaml.safe_load(open(plan_path))
ents = []
for line in open(args_path):
    flag, spec, pri = line.rstrip("\n").split("|")
    stem = os.path.splitext(os.path.basename(spec.split("@")[0]))[0].replace("_", "-")
    var = [o.split("=", 1)[1] for o in spec.split("@")[1:] if o.startswith("variants=")]
    ents.append((stem, var[0].replace("_", "-") if var else None, flag, float(pri)))
for j in plan["jobs"]:
    n = j["name"]
    for stem, var, flag, pri in ents:
        is_sc = n.startswith("msc_")
        if (flag == "--scales_multiagent") != is_sc or f"-{stem}." not in n:
            continue
        if var and not n.endswith("." + var):
            continue
        j["priority"] = pri
    if "priority" not in j:
        sys.exit(f"no priority matched job group {n}")
yaml.safe_dump(plan, open(plan_path, "w"), sort_keys=False, width=140)
for j in plan["jobs"]:
    print(f"  {j['priority']:5.0f}  {j['name']}  ({max(1, len(j.get('cases', [])))} jobs)")
EOF
  "$PY" -m sit_fuse.local_launcher run "$NULL_PLAN" --dry-run --gpus "$GPUS" --cpus "$CPUS" \
    | awk '/WARNING/ && w++ < 5; /^\[/ {n++} END {print n " jobs in the launcher dry run"}'
  [ "$DRY" = "1" ] && return 0
  "$PY" -m sit_fuse.local_launcher run "$NULL_PLAN" --gpus "$GPUS" --cpus "$CPUS" \
    || echo "WARNING: some null jobs failed ($PY -m sit_fuse.local_launcher status $NULL_PLAN)"
}

plots() { DRY="$DRY" STAGE=ma bash "scripts/run_available_outputs_${SPECIES}.sh" || echo "WARNING: plots incomplete"; }

case "$STAGE" in
  stop)    stop_jobs ;;
  status)  status ;;
  configs) make_configs ;;
  nulls)   nulls; [ "$DRY" = "1" ] || plots ;;
  plots)   plots ;;
  all)     stop_jobs; make_configs; nulls; [ "$DRY" = "1" ] || plots ;;
  *) echo "unknown stage $STAGE (stop | status | configs | nulls | plots | all)" >&2; exit 1 ;;
esac
echo "done (STAGE=$STAGE)"
