#!/usr/bin/env bash
# Restart the SIT-FUSE cluster-stability test (seed variants) for sharks and whales with sit_fuse.local_launcher.
# Resumable: re-running this script skips finished stages.
#
# run_seed_variants.sh (written by seed_variants make) has no skip logic; it retrains every seed from scratch.
# This script decides per seed which stages are already complete and only queues the rest:
#   - generate_output is complete when every holdout scene has a parent label raster
#     (<out>/<scene>.no_heir.clust.data_*clusters.no_geo.tif), the same test the stability step uses.
#   - finetune_dc_mlp_head is complete when generate_output has written at least one raster
#     (the stages ran in order, so a raster proves the head finished).
#   - pretrain_encoder is complete when the finetune stage has started (<out>/full_model/ exists and is non-empty).
# dbn.ckpt and deep_cluster.ckpt alone are not used as proof, because both are written during training
# (dbn.ckpt after every layer). Set TRUST_DBN_CKPT / TRUST_DC_CKPT=1 if you know those stages finished.
set -euo pipefail

# ---------------- settings ----------------
SF_ROOT=/home/nlahaye/SIT_FUSE
SF_DIR=${SF_ROOT}/src/sit_fuse                      # configs are relative to this directory
PY=${SF_ROOT}/.pixi/envs/default/bin/python
SPECIES="shark whale"
SEEDS="1 2 3 4"
STATE_DIR=/data/nlahaye/output/Learnergy/launcher_cluster_stability_v2
PLAN=${STATE_DIR}/plan_cluster_stability_v2.yaml
GPUS=8                                              # 8 x A100
CPUS=48
JOB_CPUS=6                                          # 8 GPU jobs x 6 cores = 48 (num_loader_workers is 10 in the configs)
TRUST_DBN_CKPT=0                                    # 1: an existing encoder/dbn.ckpt means pretraining finished
TRUST_DC_CKPT=0                                     # 1: an existing full_model/deep_cluster.ckpt means fine-tuning finished
DRY_RUN=0                                           # 1: only print the plan and what would run
# ------------------------------------------

cd "${SF_DIR}"
mkdir -p "${STATE_DIR}/precheck"

for sg in ${SPECIES}; do
  # (Re)write the seed-variant configs and cache links; safe to repeat.
  "${PY}" -m sit_fuse.train.seed_variants make -y config/seeds/${sg}_seed_variants_v2.yaml
done

# Mark stages that are already complete (marker files are used as the launcher's `creates`).
for sg in ${SPECIES}; do
  for s in ${SEEDS}; do
    cfg=config/model/seeds_${sg}/copernicus_${sg}_v2_split_seed${s}.yaml
    mk=${STATE_DIR}/precheck/${sg}_seed${s}
    [[ -f "${cfg}" ]] || { echo "missing ${cfg}"; exit 1; }
    read -r n_test n_done out < <("${PY}" - "${cfg}" <<'EOF'
import sys, os, glob, yaml
c = yaml.safe_load(open(sys.argv[1]))
out = c["output"]["out_dir"].rstrip("/")
def name(f):
    while isinstance(f, (list, tuple)) and f:
        f = f[0]
    return os.path.basename(str(f).rstrip("/"))
sc = [name(f) for f in c["data"]["files_test"]]
done = sum(bool(glob.glob(os.path.join(glob.escape(out), glob.escape(s + ".no_heir.clust.data") + "_*clusters.no_geo.tif"))) for s in sc)
print(len(sc), done, out)
EOF
)
    pre=0; ft=0; gen=0
    if [[ "${n_done}" -eq "${n_test}" && "${n_test}" -gt 0 ]]; then gen=1; ft=1; pre=1
    elif [[ "${n_done}" -gt 0 ]]; then ft=1; pre=1
    fi
    if [[ -d "${out}/full_model" && -n "$(ls -A "${out}/full_model" 2>/dev/null)" ]]; then pre=1; fi
    [[ "${TRUST_DBN_CKPT}" -eq 1 && -f "${out}/encoder/dbn.ckpt" ]] && pre=1
    [[ "${TRUST_DC_CKPT}" -eq 1 && -f "${out}/full_model/deep_cluster.ckpt" ]] && { pre=1; ft=1; }
    [[ ${pre} -eq 1 ]] && touch "$${STATE_DIR}/precheck/{sg}_seed{seed}.pretrain.ok"
    [[ ${ft}  -eq 1 ]] && touch "$${STATE_DIR}/precheck/{sg}_seed{seed}.finetune.ok"
    [[ ${gen} -eq 1 ]] && touch "$${STATE_DIR}/precheck/{sg}_seed{seed}.generate.ok"
    echo "${sg} seed${s}: holdout rasters ${n_done}/${n_test}; complete: pretrain=${pre} finetune=${ft} generate_output=${gen}"
  done
done

seed_list=$(echo ${SEEDS} | tr ' ' ',')
sp_list=$(echo ${SPECIES} | tr ' ' ',')
cat > "${PLAN}" <<EOF
launcher:
  state_dir: ${STATE_DIR}
  gpus: ${GPUS}
  cpus: ${CPUS}
  retries: 0
vars:
  py: ${PY}
jobs:
  - name: pretrain
    cmd: "cd ${SF_DIR} && {py} -m sit_fuse.train.pretrain_encoder -y config/model/seeds_{sg}/copernicus_{sg}_v2_split_seed{seed}.yaml && touch ${STATE_DIR}/precheck/{sg}_seed{seed}.pretrain.ok"
    grid: {sg: [${sp_list}], seed: [${seed_list}]}
    id_keys: [sg, seed]
    cpus: ${JOB_CPUS}
    gpu: 1
    creates: ["${STATE_DIR}/precheck/{sg}_seed{seed}.pretrain.ok"]
  - name: finetune
    cmd: "cd ${SF_DIR} && {py} -m sit_fuse.train.finetune_dc_mlp_head -y config/model/seeds_{sg}/copernicus_{sg}_v2_split_seed{seed}.yaml && touch ${STATE_DIR}/precheck/{sg}_seed{seed}.finetune.ok"
    grid: {sg: [${sp_list}], seed: [${seed_list}]}
    id_keys: [sg, seed]
    after: [pretrain]
    cpus: ${JOB_CPUS}
    gpu: 1
    creates: ["${STATE_DIR}/precheck/{sg}_seed{seed}.finetune.ok"]
  - name: generate
    cmd: "cd ${SF_DIR} && {py} -m sit_fuse.inference.generate_output -y config/model/seeds_{sg}/copernicus_{sg}_v2_split_seed{seed}.yaml && touch ${STATE_DIR}/precheck/{sg}_seed{seed}.generate.ok"
    grid: {sg: [${sp_list}], seed: [${seed_list}]}
    id_keys: [sg, seed]
    after: [finetune]
    cpus: ${JOB_CPUS}
    gpu: 1
    creates: ["${STATE_DIR}/precheck/{sg}_seed{seed}.generate.ok"]
  - name: stability
    cmd: "cd ${SF_DIR} && {py} -m sit_fuse.train.seed_variants stability -y config/seeds/{sg}_seed_variants_v2.yaml && {py} -m sit_fuse.xai.cluster_stability -y config/xai/{sg}_cluster_stability_v2_seeds.yaml"
    grid: {sg: [${sp_list}]}
    after: [{name: generate, on: [sg]}]
    cpus: ${JOB_CPUS}
    gpu: 0
EOF
echo "WROTE ${PLAN}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  "${PY}" -m sit_fuse.local_launcher run "${PLAN}" --dry-run
else
  "${PY}" -m sit_fuse.local_launcher run "${PLAN}" --rerun-failed
  "${PY}" -m sit_fuse.local_launcher status "${PLAN}"
fi
# Results: /data/nlahaye/output/Learnergy/COP_{SHARK,WHALE}_V2_STABILITY/
