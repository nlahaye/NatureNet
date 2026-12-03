#!/usr/bin/env bash
# Multi-agent figures from whatever multi-agent output exists now (CPU only; safe to rerun at any time).
#   1  null summary   plot_ma_null_summary   -> <R>/multiagent/ma_null_summary.png / .csv (one figure per species)
#   2  per-run plots  plot_hiavi_multiagent  -> <R>/multiagent/<run>/plots (CV, sync, exploit, table) per MA run
#   3  scales plots   plot_scales_multiagent -> <R>/multiagent_scales_kin/ma_scales_plots: one gain / coupling figure
#                     with a column per backend (HIQL scales + SWIRL scales), every kernel as a row
#   4  animations     animate_tracks --only <ma jobs>  (whales only; sharks have 2 concurrent animals)
# Missing inputs are reported and skipped; a failed step warns and the script continues.
#
#   bash scripts/run_ma_figures_v2.sh                 # all steps, both species
#   STEPS="summary scales" SPECIES=whales bash scripts/run_ma_figures_v2.sh
#   DRY=1 bash scripts/run_ma_figures_v2.sh           # print the commands only
set -uo pipefail

# ------------------------------------------------------------------------------------------------ settings
NN_SRC=/home/nlahaye/NatureNet/src
PY=/home/nlahaye/SIT_FUSE/.pixi/envs/default/bin/python
BASE=/data/nlahaye/NatureNet
C=naturenet/config/v2/swirl                     # multi-agent configs (relative to NN_SRC)
P=naturenet/config/v2/plots                     # animation configs
K=5
SPECIES="${SPECIES:-whales sharks}"
STEPS="${STEPS:-summary runs scales anim}"
DRY="${DRY:-0}"
THREADS=4                                       # BLAS threads per plotting process
ANIM_PAR=6                                      # animation jobs rendered in parallel (CPU processes)
STILLS_ONLY="${STILLS_ONLY:-0}"                 # 1 = stills only, no gif / mp4 (quick check)
NULL_EXCLUDE=("*_hist")                         # stopped history variants: not in the summary figure
WHALE_ANIM_JOBS=(ma_swirl_kin_2015 ma_swirl_kin_2017 ma_scales_hiql_2015 ma_scales_hiql_2017 ma_scales_swirl)

# ------------------------------------------------------------------------------------------------ helpers
cd "$NN_SRC" || { echo "ERROR: no $NN_SRC"; exit 1; }
[ -x "$PY" ] || { echo "ERROR: no python at $PY (rebuild the pixi env)"; exit 1; }
export PYTHONPATH="$NN_SRC${PYTHONPATH:+:$PYTHONPATH}"
N="naturenet.models.irl"
cpu() {
  if [ "$DRY" = "1" ]; then echo "would run: $*"; return 0; fi
  env JAX_PLATFORMS=cpu NATURENET_JAX_PLATFORM=cpu CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$THREADS \
      MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MPLBACKEND=Agg "$PY" -m "$@"
}
want() { [[ " $STEPS " == *" $1 "* ]]; }
FAILED=()

for SP in $SPECIES; do
  case $SP in
    whales)
      R=$BASE/Blue_Whale_v2
      MA=("multiagent_kin:whales_multiagent_kin:-"
          "multiagent_swirl_kin:whales_multiagent_swirl_kin:multiagent_swirl_kin"
          "multiagent_kin_coupling:whales_multiagent_kin_coupling:multiagent_kin_coupling"
          "multiagent_swirl_kin_coupling:whales_multiagent_swirl_kin_coupling:multiagent_swirl_kin_coupling")
      MAS=(whales_scales_multiagent_kin whales_scales_multiagent_swirl_kin)
      ANIM=("${WHALE_ANIM_JOBS[@]}"); NULL_ARGS=() ;;
    sharks)
      R=$BASE/Hammerhead_Out_v2
      MA=("multiagent_kin:sharks_multiagent_kin:-"
          "multiagent_swirl_kin:sharks_multiagent_swirl_kin:multiagent_swirl_kin")
      MAS=(sharks_scales_multiagent_kin sharks_scales_multiagent_swirl_kin)
      ANIM=(); NULL_ARGS=(--include_untested) ;;   # no shark null pass: show observed gains only
    *) echo "WARNING: unknown species $SP; skipped"; continue ;;
  esac
  echo "=== $SP ($R)"

  # ---------------------------------------------------------------------------------------------- 1 null summary
  if want summary; then
    roots=(); for d in "$R/multiagent" "$R/multiagent_scales_kin"; do [ -d "$d" ] && roots+=("$d"); done
    if [ ${#roots[@]} -eq 0 ]; then echo "SKIP null summary (no multi-agent dirs under $R)"
    else
      cpu $N.plot_ma_null_summary --roots "${roots[@]}" --K $K --exclude "${NULL_EXCLUDE[@]}" "${NULL_ARGS[@]}" \
          --title "${SP^}: multi-agent coupling, held-out gain vs time-shift null (K=$K)" \
          --out "$R/multiagent/ma_null_summary" || { echo "WARNING: $SP null summary failed"; FAILED+=("$SP:summary"); }
    fi
  fi

  # ---------------------------------------------------------------------------------------------- 2 per-run plots
  if want runs; then
    for e in "${MA[@]}"; do
      IFS=: read -r name cfg sub <<< "$e"
      [ -f "$R/multiagent/$name/ma_summary.json" ] || { echo "SKIP $name plots (no ma_summary.json)"; continue; }
      [ -f "$C/$cfg.yaml" ] || { echo "SKIP $name plots (no $C/$cfg.yaml)"; continue; }
      sargs=(); [ "$sub" != "-" ] && sargs=(--subdir "$sub")
      cpu $N.plot_hiavi_multiagent -y "$C/$cfg.yaml" --K $K "${sargs[@]}" \
        || { echo "WARNING: $name plots failed"; FAILED+=("$SP:$name"); }
    done
  fi

  # ---------------------------------------------------------------------------------------------- 3 scales plots
  if want scales; then
    ys=(); for cfg in "${MAS[@]}"; do [ -f "$C/$cfg.yaml" ] && ys+=("$C/$cfg.yaml") || echo "SKIP $cfg (no config)"; done
    if [ ! -d "$R/multiagent_scales_kin" ] || [ ${#ys[@]} -eq 0 ]; then echo "SKIP scales plots (no runs or configs)"
    else
      # combined figure (one column per backend), then one per backend (_<backend> file names)
      cpu $N.plot_scales_multiagent -y "${ys[@]}" --K $K --coupling all \
        || { echo "WARNING: $SP combined scales plots failed"; FAILED+=("$SP:scales"); }
      for y in "${ys[@]}"; do
        cpu $N.plot_scales_multiagent -y "$y" --K $K --coupling all --regimes all \
          || echo "WARNING: $(basename "$y" .yaml) scales plots failed (no rows yet?)"
      done
    fi
  fi

  # ---------------------------------------------------------------------------------------------- 4 animations
  if want anim && [ ${#ANIM[@]} -gt 0 ]; then
    AY=$P/${SP}_animations.yaml
    if [ ! -f "$AY" ]; then echo "SKIP animations (no $AY)"
    else
      extra=(); [ "$STILLS_ONLY" = "1" ] && extra=(--stills-only)
      if [ "$DRY" = "1" ]; then
        for j in "${ANIM[@]}"; do echo "would run: $N.animate_tracks -y $AY --only $j ${extra[*]}"; done
      else
        export -f cpu; export DRY THREADS PY N AY
        printf '%s\n' "${ANIM[@]}" | xargs -P "$ANIM_PAR" -I{} bash -c \
          'cpu $N.animate_tracks -y "$AY" --only "$1" '"${extra[*]}"' || echo "WARNING: animation $1 failed"' _ {}
      fi
    fi
  fi
done

if [ ${#FAILED[@]} -gt 0 ]; then echo "done with warnings: ${FAILED[*]}"; else echo "done ($SPECIES: $STEPS)"; fi
