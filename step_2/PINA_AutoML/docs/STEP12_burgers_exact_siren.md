# Шаг 12 — Burgers exact, SIREN-init, понижение жёсткости

Три правки перед ночным прогоном.

## 1. BurgersExactProblem — точное аналитическое решение (Wood 2006)

Новый класс `BurgersExactProblem` с проверенным exact-решением:
- Domain: x ∈ [0, 1], t ∈ [0, 1] (homogeneous Dirichlet BC)
- IC: u(x,0) = 2νπ·sin(πx) / (2 + cos(πx))
- Exact: u(t,x) = 2νπ·exp(-νπ²t)·sin(πx) / (2 + exp(-νπ²t)·cos(πx))

Проверено численно: PDE residual ~1e-11 (машинная точность).
Это **заменяет** residual-метрику на правильную rel-L2 для Burgers-семейства.

Зарегистрировано как:
- `burgers_exact`      (ν = 0.01/π) — mild reference
- `burgers_exact_hard` (ν = 0.003/π) — sharp gradient

Старая `burgers` / `burgers_hard` оставлены для обратной совместимости.

## 2. SIREN-инициализация (Sitzmann 2020, NeurIPS)

Новая ось `use_siren ∈ {False, True}` + `siren_omega0` ∈ [5, 60].
Применяется ТОЛЬКО когда activation='sin' (для других — no-op).

Функция `apply_siren_init(model, omega_0)` в model.py:
- первый слой: W ~ U(-1/n_in, +1/n_in)
- остальные:  W ~ U(-√(6/n_in)/ω₀, +√(6/n_in)/ω₀)

Стандартная инициализация PyTorch не работает с sin-активациями (взрыв/
исчезновение градиента). SIREN-схема сохраняет норму градиентов и позволяет
сети представлять высокочастотные функции — ровно то, что нужно для:
- advection_hard (решение sin(π(x-15t)) — высокая частота во времени)
- wave_hard (sin(πx)cos(10πt) — высокая частота во времени)
- helmholtz_hard (высокая частота в пространстве)

Это **дополнение** к Fourier features, не замена: можно использовать вместе.

## 3. Понижение жёсткости задач — для достижимости failure mode

| Задача | Было | Стало | Причина |
|---|---|---|---|
| advection_hard | c=30 | **c=15** | c=30 не лечится ни одной техникой; c=15 всё ещё failure mode (Krishnapriyan: β>10 → ~100% ошибки), но техники могут вытянуть |
| convection_diffusion_hard | c=20 | **c=10** | Pe=20000 был экстремальный; Pe=10000 (c=10, nu=1e-3) даёт failure mode с шансом на rescue |

## Curriculum: ВЫКЛЮЧЕН по умолчанию

`curriculum_options = [False]` — TPE больше не сэмплирует curriculum-trials,
которые валились с tensor-labels багом. Curriculum-код оставлен, включается
через CLI `--use_curriculum` для целевых экспериментов.

## Команда для ночного прогона

КРИТИЧЕСКИ ВАЖНО: используй **новую базу** через `--storage` или **удали старые .db**,
иначе Optuna выдаст CategoricalDistribution error (новая ось use_siren).

```bash
bash fix_line_endings.sh
# чистим старые базы для жёстких задач (или удаляем целиком logs/)
rm logs/*/optuna_extended.db 2>/dev/null

# ночной прогон: 10 задач на 10 карт
PROBLEMS="helmholtz_hard allen_cahn_hard burgers_hard fisher_kpp_hard advection_hard \
          wave_hard burgers_exact burgers_exact_hard convection_diffusion convection_diffusion_hard" \
  N_GPUS=10 N_TRIALS=70 MODE=extended ./run_all.sh
```

## Что проверить ДО ночи (5 мин)

```bash
# 1. Verify новые задачи и новый class работают
python3 verify_problems.py --problem burgers_exact
python3 verify_problems.py --problem burgers_exact_hard

# 2. Быстрый тест SIREN на advection_hard (один из самых жёстких)
CUDA_VISIBLE_DEVICES=0 python3 automl_pinn.py --problem advection_hard --mode extended --n_trials 3 \
  --storage sqlite:///logs/advection_hard/step12_test.db
# В логе должны появиться trials с use_siren=True (TPE может вытянуть на 1-2 из 3)

# 3. Sanity на burgers_exact (должен быстро сходиться, есть аналитика)
CUDA_VISIBLE_DEVICES=1 python3 automl_pinn.py --problem burgers_exact --mode extended --n_trials 3 \
  --storage sqlite:///logs/burgers_exact/step12_test.db
# В логе rel-L2 = ... (а не residual-phys =) — подтверждает, что используется exact metric
```
