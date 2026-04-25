Было добавлено множество изменений

objective.py
Метрика: mean(out²) → rel-L2 vs exact solution. Убраны loss_weights (нет в API PINN).
Trainer: enable_checkpointing=False, logger=False. Добавлены colloc_mode, AdamW.


problems.py
Добавлены exact_solution() для 5 задач с замкнутым решением (Poisson, Laplace, Heat, Wave, Advection).

model.py
Новый класс FourierFeedForward (sin/cos embedding). SearchSpace расширен: collocation_modes,
search_fourier, search_causal. use_fourier как строка "yes"/"no" (бул. значения — баг Optuna)

automl_pinn.py
Очистка distributed env vars (WORLD_SIZE, SLURM_* и др.) до импорта Lightning — иначе
параллельные процессы пытаются объединиться в DDP-группу. Problem-specific search spaces

study.py
_create_study(): при несовместимой DB (новые параметры vs старые триалы) — удалить и пересоздать.

reference_solutions.py (новый)
Численные эталоны для Burgers (Коул-Хопф + квадратура) и Allen-Cahn (МПС + Radau). Функция интерполяции.

smoke_test.py (новый)
2 триала × 50 эпох, принудительно CPU, очистка distributed vars. Режимы: --fast, --problems.


analysis.py (новый)
Агрегация результатов всех study по типу уравнения. Графики: best values, box plots,
активации по типу PDE, FANOVA importance. Экспорт CSV.


run_all.sh (GPU mapping)
gpu_id=$(( (i % 6) + 4 )) → gpu_id=$((i % 6)) (доступны GPU 0–5, было 4–9)