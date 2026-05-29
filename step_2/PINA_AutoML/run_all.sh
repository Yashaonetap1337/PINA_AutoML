#!/usr/bin/env bash
# Воркер: запускает задачи пачками по N_GPUS параллельно, одна задача на одну карту.
set -euo pipefail

N_TRIALS="${N_TRIALS:-30}"
MODE="${MODE:-extended}"
DEV="${DEV:-0}"
N_GPUS="${N_GPUS:-6}"

DEFAULT_PROBLEMS="poisson laplace helmholtz burgers heat allen_cahn fisher_kpp wave advection klein_gordon"
read -r -a PROBLEMS <<< "${PROBLEMS:-$DEFAULT_PROBLEMS}"

DEV_FLAG=""
if [ "${DEV}" = "1" ]; then
    DEV_FLAG="--dev"
fi

TOTAL=${#PROBLEMS[@]}
echo "Running ${TOTAL} problems in batches of ${N_GPUS} | mode=${MODE} | dev=${DEV} | trials=${N_TRIALS}"

FAILED=0

for ((start=0; start<TOTAL; start+=N_GPUS)); do
    BATCH_PIDS=()
    BATCH_NAMES=()

    echo ""
    echo "=== Batch starting at problem index ${start} ==="
    for ((j=0; j<N_GPUS && start+j<TOTAL; j++)); do
        idx=$((start + j))
        problem="${PROBLEMS[$idx]}"
        gpu_id=$j
        log_dir="logs/${problem}"
        mkdir -p "${log_dir}"

        echo "  [GPU ${gpu_id}] ${problem} (mode=${MODE}${DEV_FLAG:+, dev}) -> ${log_dir}/train.log"

        CUDA_VISIBLE_DEVICES="${gpu_id}" python3 automl_pinn.py \
            --problem "${problem}" \
            --mode "${MODE}" \
            ${DEV_FLAG} \
            --n_trials "${N_TRIALS}" \
            > "${log_dir}/train.log" 2>&1 &

        BATCH_PIDS+=($!)
        BATCH_NAMES+=("${problem}")
    done

    echo "  Batch launched (${#BATCH_PIDS[@]} jobs). Waiting for this batch to finish..."
    for k in "${!BATCH_PIDS[@]}"; do
        if wait "${BATCH_PIDS[$k]}"; then
            echo "  ${BATCH_NAMES[$k]} (PID ${BATCH_PIDS[$k]}) finished OK"
        else
            echo "  ${BATCH_NAMES[$k]} (PID ${BATCH_PIDS[$k]}) FAILED — see logs/${BATCH_NAMES[$k]}/train.log"
            FAILED=$((FAILED + 1))
        fi
    done
done

echo ""
if [ "${FAILED}" -eq 0 ]; then
    echo "All problems completed successfully."
else
    echo "${FAILED} problem(s) failed. Check logs for details."
    exit 1
fi