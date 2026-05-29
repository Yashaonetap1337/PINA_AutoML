# Шаг 11 — убран Causal окончательно, добавлены β-curriculum и 3 новые задачи

## CausalPINN убран ОКОНЧАТЕЛЬНО

Причина: на advection_hard всё равно NaN/застревание даже с зажатым lr и
малым eps, плюс его профильная задача (Allen-Cahn) у нас уже решена лучше
через Fourier+L-BFGS (7.5e-7 против литературных 6e-5).

Удалено из: ALL_SOLVERS, compatible_solvers, build_solver, model.py
(solver_types, causal_eps), objective.py (clamp lr, n_time_layers param),
discretise_for_solver. Осталось 4 солвера: pinn, rba, self_adaptive, gradient.

## β-curriculum (Krishnapriyan 2021) — техника-спасатель для конвекции

Новая ось `use_curriculum ∈ {False, True}` + `curriculum_stages` (2–4).
При включении: вместо одного длинного Adam-прогона с целевым коэффициентом,
обучение разбивается на K стадий, в каждой коэффициент растёт по геометрической
прогрессии от target/8 до target. Веса модели persist между стадиями (тот же
torch.nn.Module), problem пересоздаётся с новым коэффициентом, solver
пересобирается. Каждой стадии достаётся adam_epochs / K эпох.

Поддерживаемые задачи (через _CURRICULUM_KWARG в objective.py):
- advection / advection_hard → ramp 'c'
- fisher_kpp / fisher_kpp_hard → ramp 'r'
- convection_diffusion / convection_diffusion_hard → ramp 'c'

Для других задач use_curriculum=True — no-op (no-error, просто прямое обучение).
Это позволяет TPE сэмплировать эту ось универсально.

Пример schedule для advection_hard (target c=30, 4 stages):
  3.75 → 7.5 → 15 → 30. Krishnapriyan показывает на 1-2 порядка лучше
обычного PINN именно через такую ramp.

## Новые задачи (3, реестр теперь 18 задач)

### wave_hard
WaveProblem(c=10) — гиперболическая высокочастотная (10× частоты в t против
обычной wave). Особенность: high-frequency hyperbolic. Дополняет helmholtz_hard
(elliptic high-freq) — сравнение Fourier на elliptic vs hyperbolic.

### convection_diffusion + convection_diffusion_hard (новый класс)
ConvectionDiffusionProblem: `u_t + c*u_x = nu*u_xx`
Exact: `u(x,t) = exp(-nu*k^2*t) * sin(k*(x - c*t))`
- mild: c=1, nu=0.1 — Pe=20 (умеренная)
- hard: c=20, nu=1e-3 — Pe=40000 (canonical PINN failure mode)

Проверено численно: PDE-residual exact-решения ~1e-8 (mild) и ~4e-6 (hard).

Особенности: convection-dominated WITH diffusion (отличается от чистого
advection: есть pde_loss_diffusion-член). По Krishnapriyan/Wang — нужен
curriculum или особое взвешивание.

## Что проверить на живом PINA перед прогоном

```bash
bash fix_line_endings.sh

# 1. Новые задачи verify (что классы корректно собираются)
python3 verify_problems.py --problem convection_diffusion --n 200
python3 verify_problems.py --problem convection_diffusion_hard --n 200
python3 verify_problems.py --problem wave_hard --n 200

# 2. Curriculum short test: 3 trials, advection_hard
CUDA_VISIBLE_DEVICES=0 python3 automl_pinn.py --problem advection_hard --mode extended --n_trials 3 \
  --storage sqlite:///logs/advection_hard/curriculum_test.db

# В логе должна появиться строка типа:
# "Trial XXX | curriculum on advection_hard: c = ['3.75','7.50','15.00','30.00'], 175 epochs/stage"
# (если выпал use_curriculum=True)
```

## Матрица гипотезы после step 11

| особенность | задача | ожидаемая техника |
|---|---|---|
| high frequency elliptic | helmholtz_hard | Fourier |
| high frequency hyperbolic | **wave_hard (NEW)** | Fourier / sin |
| sharp front | allen_cahn_hard, burgers_hard | RBA / RAR |
| convection (pure transport) | advection_hard | **curriculum (NEW)** |
| convection-diffusion (Pe большое) | **convection_diffusion_hard (NEW)** | **curriculum + chebyshev** |
| reaction-dominated | fisher_kpp_hard | **curriculum (NEW)** |
| smooth elliptic | poisson, laplace | plain + L-BFGS |
