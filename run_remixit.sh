#!/bin/bash/env bash

set -e
set -u
set -o pipefail

DO_TRAIN=1
DO_AVG=1
DO_INFER=1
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


if [ -n "${EXP_DIR}" ]; then
    SAVE_DIR=${EXP_DIR}
    EXP_NAME=$(basename ${SAVE_DIR})
else
    DATE=$(date +%Y%m%d_%H%M%S)
    EXP_NAME="Metis_enhanced_data_with_remixit_${DATE}"
    SAVE_DIR="exp/${EXP_NAME}"

    mkdir -p ${SAVE_DIR}
    mkdir -p ${SAVE_DIR}/code_backup
    mkdir -p ${SAVE_DIR}/git

    # ===== run info =====
    echo "==== RUN INFO ====" > ${SAVE_DIR}/run_info.txt
    date >> ${SAVE_DIR}/run_info.txt
    echo "CMD: $0 $@" >> ${SAVE_DIR}/run_info.txt

    # ===== Git 记录 =====
    if command -v git &> /dev/null && git rev-parse HEAD > /dev/null 2>&1; then
        git rev-parse HEAD > ${SAVE_DIR}/git/commit.txt
        git branch --show-current > ${SAVE_DIR}/git/branch.txt
        git status > ${SAVE_DIR}/git/status.txt
        git diff > ${SAVE_DIR}/git/diff.patch

        TAG_NAME="exp_${DATE}"
        git tag -a ${TAG_NAME} -m "Experiment ${EXP_NAME}" || true
        echo ${TAG_NAME} > ${SAVE_DIR}/git/tag.txt
    fi

    rsync -av --exclude 'exp' ./ ${SAVE_DIR}/code_backup/

    echo "==== ENV ====" >> ${SAVE_DIR}/run_info.txt
    python -V >> ${SAVE_DIR}/run_info.txt
    pip list >> ${SAVE_DIR}/run_info.txt
fi

echo "SAVE_DIR: ${SAVE_DIR}"


if [ ${DO_TRAIN} -eq 1 ]; then
    echo "TRAIN START"

    CUDA_VISIBLE_DEVICES=1 python remixit.py \
        --checkpoint_storage_path ${SAVE_DIR} \
        --cuda_available_devices 1 \
	--train xxx.scp \
        "${EXTRA_ARGS[@]}" | tee ${SAVE_DIR}/train.log

    echo "TRAIN DONE "
else
    echo "SKIP TRAIN "
fi


if [ ${DO_AVG} -eq 1 ]; then
    echo "AVERAGE START "

    LOG_FILE=${SAVE_DIR}/train.log

    if [ ! -f "${LOG_FILE}" ]; then
        echo "❌ train.log not found!"
        exit 1
    fi
    
    LINE=$(grep -n "Top-K models:" "${LOG_FILE}" | tail -n 1 | cut -d: -f1)

    TOP3=$(sed -n "$((LINE+1)),$((LINE+10))p" "${LOG_FILE}" | \
        head -n 3 | \
        awk -F'|' '{print $4}' | \
        xargs)

    echo "Top3 checkpoints:"
    echo ${TOP3}

    AVG_CKPT=${SAVE_DIR}/avg_top3.pt

    python average_checkpoints.py \
        --checkpoints ${TOP3} \
        --output ${AVG_CKPT}

    echo "Averaged model saved to: ${AVG_CKPT}"
else
    echo "SKIP AVERAGE"
fi


if [ ${DO_INFER} -eq 1 ]; then
    echo "INFERENCE START "

    AVG_CKPT=${SAVE_DIR}/avg_top3.pt

    if [ ! -f "${AVG_CKPT}" ]; then
        echo "❌ avg checkpoint not found!"
        exit 1
    fi

    RESULT_ROOT="../result"
    RESULT_DIR=${RESULT_ROOT}/${EXP_NAME}

    mkdir -p ${RESULT_DIR}
    CUDA_VISIBLE_DEVICES=1 python inference.py \
        --scp xxx \
        --checkpoint ${AVG_CKPT} \
        --output_dir ${RESULT_DIR}/chime \
        --compute_output

    CUDA_VISIBLE_DEVICES=1 python inference.py \
        --scp xxx \
        --checkpoint ${AVG_CKPT} \
        --output_dir ${RESULT_DIR}/reverb \
        --compute_output

    echo "Results saved to: ${RESULT_DIR}"
    echo "INFERENCE DONE"
else
    echo "SKIP INFERENCE"
fi

echo "ALL DONE "
