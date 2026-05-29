# Шаг 9 — убран CausalPINN, добавлены RAR (R3) и chebyshev

## Убран CausalPINN
Слишком медленный (Python-цикл по временным слоям) и численно нестабильный
(exp-взвешивание → NaN на жёстких задачах вроде advection c=30). Удалён из
ALL_SOLVERS, compatible_solvers, build_solver, model.py (solver_types,
causal_eps), discretise_for_solver. Осталось 4 солвера: pinn, rba,
self_adaptive, gradient.

## Добавлен chebyshev (статическое сэмплирование)
collocation_modes = [random, lh, chebyshev]. Chebyshev гуще у границ — под
задачи с пограничными слоями. ВАЖНО: chebyshev/grid в PINA дают n**d точек,
поэтому в discretise_for_solver для этих режимов n берётся как корень степени d
от n_colloc (2000 в 2D → ~45 на ось → ~1936 точек), иначе была бы память 4M.

## Добавлен RAR / R3Refinement (адаптивное сэмплирование, Daw 2023)
Новая ось `use_rar` ∈ {False, True} + `rar_every` (100-500 эпох). R3
(Retain-Resample-Release): периодически оставляет точки с невязкой выше
средней и пересэмплирует остальные → концентрирует точки в зонах резких
фронтов. Под allen_cahn / burgers; для гладких задач бесполезен (нужный
контраст для гипотезы).

Реализация: R3Refinement — это Lightning callback (как наш pruning callback),
цепляется к Adam-фазе через callbacks=[pruning_cb, r3_cb]. К L-BFGS-фазе НЕ
цепляется (там рефайнмент не нужен). Defensive: если R3 недоступен/падает —
обучение идёт без него (params["rar_used"]=False, warning).

## Матрица гипотезы теперь
| особенность | задача | техника-спасатель |
|---|---|---|
| высокая частота | helmholtz_hard | Fourier / sin |
| резкий фронт | allen_cahn_hard, burgers_hard | RAR + rba |
| дисбаланс loss | мультимасштаб | self_adaptive / ntk |
| гладкость | poisson, laplace | plain + L-BFGS |

## Проверить на живом PINA
- что R3Refinement сочетается с pruning callback (оба в callbacks=[]);
- что use_rar=True реально рефайнит (в логе R3 что-то печатает?) и ускоряет/
  улучшает allen_cahn_hard, burgers_hard;
- chebyshev не падает (n^d guard работает).
