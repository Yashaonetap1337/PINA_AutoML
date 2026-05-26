#!/usr/bin/env bash
# ============================================================================
# Run all PDE problems in parallel, one GPU per problem.
#
# With 7 problems and 10 GPUs, each problem gets its own GPU (0-6).
# Adjust GPU assignment or N_TRIALS as needed.
#
# Usage:
#   chmod +x run_all.sh
#   ./run_all.sh
#
# Logs go to logs/<problem>/train.log
# ============================================================================

set -euo pipefail

N_TRIALS="${N_TRIALS:-50}"

PROBLEMS=(poisson laplace helmholtz burgers heat allen_cahn fisher_kpp wave advection klein_gordon)

echo "Starting ${#PROBLEMS[@]} problems with ${N_TRIALS} trials each..."

PIDS=()
for i in "${!PROBLEMS[@]}"; do
    problem="${PROBLEMS[$i]}"
    gpu_id=$((i % 6))
    log_dir="logs/${problem}"
    mkdir -p "${log_dir}"

    echo "  [GPU ${gpu_id}] ${problem} -> ${log_dir}/train.log"

    CUDA_VISIBLE_DEVICES="${gpu_id}" python3 automl_pinn.py \
        --problem "${problem}" \
        --n_trials "${N_TRIALS}" \
        > "${log_dir}/train.log" 2>&1 &

    PIDS+=($!)
done

echo ""
echo "All ${#PROBLEMS[@]} jobs launched. PIDs: ${PIDS[*]}"
echo "Waiting for all to finish..."

FAILED=0
for i in "${!PIDS[@]}"; do
    if wait "${PIDS[$i]}"; then
        echo "  ${PROBLEMS[$i]} (PID ${PIDS[$i]}) finished OK"
    else
        echo "  ${PROBLEMS[$i]} (PID ${PIDS[$i]}) FAILED"
        FAILED=$((FAILED + 1))
    fi
done

if [ "${FAILED}" -eq 0 ]; then
    echo ""
    echo "All problems completed successfully."
else
    echo ""
    echo "${FAILED} problem(s) failed. Check logs for details."
    exit 1
fi
