#!/usr/bin/env bash
# ============================================================================
# Run all PDE problems in BATCHES, one GPU per problem.
#
# Problems are processed in batches of N_GPUS: launch one problem per GPU,
# wait for the whole batch to finish, then launch the next batch. This
# guarantees at most ONE problem per GPU at any time (no card sharing).
#
# Example: 10 problems, N_GPUS=6
#   Batch 1 (GPUs 0-5): poisson laplace helmholtz burgers heat allen_cahn
#   Batch 2 (GPUs 0-3): fisher_kpp wave advection klein_gordon
#
# Usage:
#   chmod +x run_all.sh
#   N_GPUS=6 ./run_all.sh                      # extended (production), 30 trials
#   N_GPUS=6 MODE=extended DEV=1 ./run_all.sh  # fast dev sweep
#   N_GPUS=6 MODE=baseline ./run_all.sh        # vanilla-AutoML baseline
#   N_TRIALS=100 N_GPUS=6 ./run_all.sh         # more trials
#   PROBLEMS="helmholtz allen_cahn" N_GPUS=2 ./run_all.sh   # subset
#
# Env vars:
#   N_TRIALS  (default 30)
#   MODE      (default extended; one of baseline|extended|pde_aware)
#   DEV       (default 0; set to 1 for fast dev epochs)
#   N_GPUS    (default 6 — set to the number of REAL GPUs available!)
#
# Logs go to logs/<problem>/train.log
# ============================================================================

set -euo pipefail

N_TRIALS="${N_TRIALS:-30}"
MODE="${MODE:-extended}"
DEV="${DEV:-0}"
N_GPUS="${N_GPUS:-6}"

# All 10 problems (M1+M2). Override with PROBLEMS="a b c" ./run_all.sh
# All 10 base problems (M1+M2). Override with PROBLEMS="a b c" ./run_all.sh
# Hardened variants available: helmholtz_hard burgers_hard allen_cahn_hard
#   fisher_kpp_hard advection_hard  (run e.g. PROBLEMS="advection_hard allen_cahn_hard" ...)
DEFAULT_PROBLEMS="poisson laplace helmholtz burgers heat allen_cahn fisher_kpp wave advection klein_gordon"
read -r -a PROBLEMS <<< "${PROBLEMS:-$DEFAULT_PROBLEMS}"

# Build optional --dev flag.
DEV_FLAG=""
if [ "${DEV}" = "1" ]; then
    DEV_FLAG="--dev"
fi

TOTAL=${#PROBLEMS[@]}
echo "Running ${TOTAL} problems in batches of ${N_GPUS} | mode=${MODE} | dev=${DEV} | trials=${N_TRIALS}"

FAILED=0

# Process problems in batches of N_GPUS: one problem per GPU per batch.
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
    echo "Analyse with:"
    echo "  python analyze_studies.py --mode ${MODE}${DEV_FLAG:+ --dev}"
else
    echo "${FAILED} problem(s) failed. Check logs for details."
    exit 1
fi
