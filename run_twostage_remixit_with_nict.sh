#!/bin/bash/env bash

set -e
set -u
set -o pipefail

DO_TRAIN=1
DO_AVG=1
DO_INFER=1
DO_TWO_STAGE=0
EXP_DIR=""

EXTRA_ARGS=()
  
while [[ $# -gt 0 ]]; do
    case $1 in
        --no-train)
            DO_TRAIN=0
            shift
            ;;
        --no-avg)
            DO_AVG=0
            shift
            ;;
        --no-infer)
            DO_INFER=0
            shift
            ;;
        --two_stage)
            DO_TWO_STAGE=1
            shift
            ;;
        --exp_dir)
            EXP_DIR=$2
            shift 2
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done


# ================= EXP INIT =================
if [ -n "${EXP_DIR}" ]; then
    SAVE_DIR=${EXP_DIR}
    EXP_NAME=$(basename "${SAVE_DIR}")
else
    DATE=$(date +%Y%m%d_%H%M%S)
    EXP_NAME="Metis_stage1_dev_${DATE}"
    SAVE_DIR="exp/${EXP_NAME}"

    mkdir -p "${SAVE_DIR}"
    mkdir -p "${SAVE_DIR}/code_backup"
    mkdir -p "${SAVE_DIR}/git"

    echo "==== RUN INFO ====" > "${SAVE_DIR}/run_info.txt"
    date >> "${SAVE_DIR}/run_info.txt"
    echo "CMD: $0 $@" >> "${SAVE_DIR}/run_info.txt"

    if command -v git &> /dev/null && git rev-parse HEAD > /dev/null 2>&1; then
        git rev-parse HEAD > "${SAVE_DIR}/git/commit.txt"
        git branch --show-current > "${SAVE_DIR}/git/branch.txt"
        git status > "${SAVE_DIR}/git/status.txt"
        git diff > "${SAVE_DIR}/git/diff.patch"
    fi

    rsync -av --exclude 'exp' ./ "${SAVE_DIR}/code_backup/"

    echo "==== ENV ====" >> "${SAVE_DIR}/run_info.txt"
    python -V >> "${SAVE_DIR}/run_info.txt"
    pip list >> "${SAVE_DIR}/run_info.txt"
fi

echo "SAVE_DIR: ${SAVE_DIR}"


# ================= STAGE 1 TRAIN =================
if [ ${DO_TRAIN} -eq 1 ]; then
    echo "===== STAGE1 TRAIN START ====="

    CUDA_VISIBLE_DEVICES=0 python remixit.py \
        --checkpoint_storage_path "${SAVE_DIR}" \
        --cuda_available_devices 0 \
        --n_epochs 100 \
        "${EXTRA_ARGS[@]}" | tee "${SAVE_DIR}/train.log"

    echo "===== STAGE1 TRAIN DONE ====="
fi


# ================= STAGE1 AVG =================
AVG_CKPT="${SAVE_DIR}/avg_top3.pt"

if [ ${DO_AVG} -eq 1 ]; then
    echo "===== STAGE1 AVERAGE ====="

    LOG_FILE="${SAVE_DIR}/train.log"

    LINE=$(grep -n "Top-K models:" "${LOG_FILE}" | tail -n 1 | cut -d: -f1)

    if [ -z "${LINE}" ]; then
        echo "ERROR: Cannot find 'Top-K models:' in ${LOG_FILE}"
        exit 1
    fi

    TOP3=$(sed -n "$((LINE+1)),$((LINE+10))p" "${LOG_FILE}" | \
        head -n 3 | \
        awk -F'|' '{print $4}' | \
        xargs)

    if [ -z "${TOP3}" ]; then
        echo "ERROR: Cannot parse top3 checkpoints from ${LOG_FILE}"
        exit 1
    fi

    echo "Top3 checkpoints:"
    echo "${TOP3}"

    python average_checkpoints.py \
        --checkpoints ${TOP3} \
        --output "${AVG_CKPT}"

    echo "Stage1 avg saved: ${AVG_CKPT}"
else
    if [ ! -f "${AVG_CKPT}" ]; then
        echo "ERROR: ${AVG_CKPT} not found. Please run stage1 avg first or remove --no-avg."
        exit 1
    fi
fi


# ================= STAGE 2 =================
if [ ${DO_TWO_STAGE} -eq 1 ]; then
    echo "===== STAGE2 START ====="

    STAGE2_DATE=$(date +%Y%m%d_%H%M%S)
    STAGE2_DIR="${SAVE_DIR}/stage2_with_nict_${STAGE2_DATE}"
    mkdir -p "${STAGE2_DIR}"
    mkdir -p "${STAGE2_DIR}/code_backup"
    cp enh_tworemix.py "${STAGE2_DIR}/code_backup/"
    
    CUDA_VISIBLE_DEVICES=0 python remixit_with_nict.py \
        --checkpoint_storage_path "${STAGE2_DIR}" \
        --cuda_available_devices 0 \
	--train "xxx" \
        --warmup_checkpoint "${AVG_CKPT}" \
        -lr 5e-4 \
        --n_epochs 80 \
        "${EXTRA_ARGS[@]}" | tee "${STAGE2_DIR}/train.log"

    echo "===== STAGE2 TRAIN DONE ====="

    echo "===== STAGE2 AVERAGE ====="

    LOG_FILE="${STAGE2_DIR}/train.log"

    LINE=$(grep -n "Top-K models:" "${LOG_FILE}" | tail -n 1 | cut -d: -f1)

    if [ -z "${LINE}" ]; then
        echo "ERROR: Cannot find 'Top-K models:' in ${LOG_FILE}"
        exit 1
    fi

    TOP3=$(sed -n "$((LINE+1)),$((LINE+10))p" "${LOG_FILE}" | \
        head -n 3 | \
        awk -F'|' '{print $4}' | \
        xargs)

    if [ -z "${TOP3}" ]; then
        echo "ERROR: Cannot parse top3 checkpoints from ${LOG_FILE}"
        exit 1
    fi

    STAGE2_AVG="${STAGE2_DIR}/avg_top3.pt"

    python average_checkpoints.py \
        --checkpoints ${TOP3} \
        --output "${STAGE2_AVG}"

    echo "Stage2 avg saved: ${STAGE2_AVG}"

    FINAL_CKPT="${STAGE2_AVG}"
    RESULT_TAG=$(basename "${STAGE2_DIR}")
else
    FINAL_CKPT="${AVG_CKPT}"
    RESULT_TAG="stage1_avg"
fi


# ================= INFERENCE =================
if [ ${DO_INFER} -eq 1 ]; then
    echo "===== INFERENCE START ====="

    RESULT_ROOT="../result"
    RESULT_DIR="${RESULT_ROOT}/${EXP_NAME}/${RESULT_TAG}"

    mkdir -p "${RESULT_DIR}"

    CUDA_VISIBLE_DEVICES=0 python inference.py \
        --scp xxx \
        --checkpoint "${FINAL_CKPT}" \
        --output_dir "${RESULT_DIR}/chime" \
        --compute_output

    CUDA_VISIBLE_DEVICES=0 python inference.py \
        --scp xxx \
        --checkpoint "${FINAL_CKPT}" \
        --output_dir "${RESULT_DIR}/reverb" \
        --compute_output

    echo "Results saved to: ${RESULT_DIR}"
fi

echo "===== ALL DONE ====="
