#!/usr/bin/env bash
# Обёртка: чистит CRLF + старые .db, запускает все 20 задач через run_all.sh.
set -uo pipefail

cd /home/user/project/PINA_AutoML/step_2/PINA_AutoML

bash fix_line_endings.sh
echo "Cleaning old optuna databases..."
rm -f logs/*/optuna_extended.db 2>/dev/null || true

PROBLEMS="poisson laplace helmholtz burgers heat allen_cahn fisher_kpp wave advection klein_gordon helmholtz_hard burgers_hard allen_cahn_hard fisher_kpp_hard advection_hard wave_hard convection_diffusion convection_diffusion_hard burgers_exact burgers_exact_hard"

echo "=== Full extended run: 20 problems x 70 trials, 10 GPU parallel ==="
echo "Start: $(date)"

PROBLEMS="$PROBLEMS" N_GPUS=10 N_TRIALS=70 MODE=extended ./run_all.sh 2>&1 | tee logs/full_run_$(date +%Y%m%d_%H%M).log

echo "End: $(date)"
echo "Analyse: python3 analyze_studies.py --mode extended"