# Шаг 8 — +SelfAdaptivePINN, +GradientPINN, обострённые задачи

## Новые солверы (теперь 5)

`ALL_SOLVERS = [pinn, causal, rba, self_adaptive, gradient]`

- **GradientPINN** — gradient-enhanced (Yu 2022). Конструктор как у PINN.
  Требует SpatialProblem (все наши задачи такие). Под гладкие эллиптические.
- **SelfAdaptivePINN** — обучаемые веса точек (McClenny-Braga-Neto 2023).
  ВАЖНО: другой конструктор — `optimizer_model=` вместо `optimizer=`, без
  scheduler в обычной форме. Построен отдельной веткой в build_solver.

Совместимость:
- elliptic (poisson): pinn, rba, self_adaptive, gradient (НЕ causal)
- time-dep (advection): все 5

## Обострённые задачи (5 новых записей в реестре, 15 всего)

Гипотеза «особенность → техника» видна только у границы провала. Добавлены
жёсткие версии (мягкие сохранены для контраста):

| ключ | параметр | особенность | ожидаемая техника | ссылка |
|---|---|---|---|---|
| helmholtz_hard | a1=4, a2=8 | высокая частота | Fourier/sin | Wang-Perdikaris |
| burgers_hard | nu=0.003/pi | резкий градиент | rba / L-BFGS | Raissi 2019 |
| allen_cahn_hard | eps=0.005 | жёсткий фронт | rba / self_adaptive | PirateNets |
| fisher_kpp_hard | r=20 | реакция-доминир. | causal | Krishnapriyan 2021 |
| advection_hard | c=30 | конвекция-доминир. | causal | Krishnapriyan 2021 |

Проверено: advection_hard (c=30) exact-решение удовлетворяет PDE (резидуал 2e-7).

## Запуск

```bash
# обострённые задачи (включи Fourier в model.py для helmholtz_hard!):
PROBLEMS="advection_hard allen_cahn_hard fisher_kpp_hard helmholtz_hard burgers_hard" \
  N_GPUS=5 MODE=extended ./run_all.sh
```

## Проверить на живом PINA

- verify_problems.py на обострённых (особенно helmholtz_hard, advection_hard);
- что self_adaptive / gradient не падают (иначе defensive-откат на pinn + warning);
- ВАЖНО: для helmholtz_hard нужен Fourier — убедись, что в model.py
  architectures = ["plain","fourier"], иначе высокочастотная задача обречена.

## Дальше: роутер
После прогона — анализ, какие солверы выбирают обострённые задачи, и переход
к полноценному PDE-aware роутеру (М3).
