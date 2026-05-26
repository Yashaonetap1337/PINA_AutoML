PROBLEMS=(poisson laplace helmholtz burgers heat allen_cahn fisher_kpp wave advection klein_gordon)
for i in "${!PROBLEMS[@]}"; do
    problem="${PROBLEMS[$i]}"
    gpu_id=$((i % 6))
    echo "[GPU $gpu_id] $problem"
    CUDA_VISIBLE_DEVICES=$gpu_id python3 plot_best.py --problem $problem \
        > logs/$problem/plot.log 2>&1 &
done
wait
echo "All done. Figures in figures/"