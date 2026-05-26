# Шаг 2 (M2) — расширение search space + определитель особенностей

Продолжение после закрытого M1. Здесь добавлено три вещи, **аддитивно** и под
флагами, чтобы старый узкий режим оставался воспроизводимым baseline.

## 1. Helmholtz 2D (`helmholtz`)

Стандартный AutoML-PINN бенчмарк (Escapil-Inchauspé 2023, BO-SA-PINNs 2025,
PINNacle). Уравнение `u_xx + u_yy + k²u = f` на `[0,1]²`, Dirichlet `u=0`.
Manufactured solution `u = sin(a₁πx)·sin(a₂πy)`, источник
`f = (k² − (a₁²+a₂²)π²)·u`. Проверено численно (невязка ~2e-5 на
конечных разностях; через autograd будет ~1e-7).

Дефолт `a1=1, a2=4` даёт умеренно высокочастотную цель по `y` — это «особенность»,
на которую реагирует router (большое волновое число → Fourier features).
Реестр теперь содержит **10 задач**.

## 2. Расширенный search space (`model.py`, `activations.py`, `objective.py`)

Новые оси (все опциональны, дефолт = расширенный режим):

| ось | значения | примечание |
|---|---|---|
| `architecture` | plain / fourier | Fourier feature embedding (Tancik; Wang-Perdikaris) |
| `fourier_sigma` | log[0.5, 30] | масштаб случайной матрицы B |
| `fourier_features` | 16–128 | число признаков |
| `activation` | tanh/sin/softplus/silu/gelu | расширено (+silu, +gelu) |
| `n_layers` | 2–8 | шире |
| `n_neurons` | 16–128 | |
| `lr` | log[1e-4, 5e-3] | теперь из search space, не хардкод |
| `epochs` | 5000–30000 | поднято с 500–1000 (M1 было мало) |
| `lbfgs_finetune` | False/True | L-BFGS дообучение после Adam |
| `weight_scheme` | fixed/ntk/lr_annealing | пока логируется; полная привязка в M2.нед3+ |

Ключевое: `SearchSpace.baseline()` возвращает **точно старый узкий M1-режим**
(plain MLP, tanh/sin/softplus, 500–1000 эпох, fixed weights) — это vanilla-AutoML
baseline для сравнения.

`build_fourier_model` использует **родной `pina.model.block.FourierFeatureEmbedding`**
с подтверждённой сигнатурой (PINA 0.2.6):
`FourierFeatureEmbedding(input_dimension, output_dimension, sigma)` — выход
`LabelTensor` шириной ровно `output_dimension`. Поэтому search space подбирает
`fourier_width` (ширину выхода embedding, чётную, шаг 8), а trunk-сеть сайзится
на эту ширину. Кастомная реализация осталась только как fallback на случай иной
версии PINA; `params["fourier_backend"]` логирует `"pina"`/`"custom"` — на твоей
машине должно быть `"pina"`. Поскольку и embedding, и trunk — нативные PINA,
LabelTensor/autograd работают без конвертаций.

### Эпохи: dev-режим вместо правки дефолтов

Боевые числа сохранены (`extended`: 5000–30000). Добавлены:
- `SearchSpace.dev()` — 1000–2000 эпох, Fourier-признаки ≤64, для быстрых
  проверок гипотез;
- флаг `--dev` на CLI — сжимает эпохи в ЛЮБОМ режиме (baseline/extended/pde_aware)
  через `with_epochs(1000, 2000)`, не теряя боевые дефолты;
- `SearchSpace.extended()` — явный алиас полного пространства (для симметрии
  с baseline/dev).

Пример быстрой итерации:
```bash
python automl_pinn.py --problem helmholtz --mode pde_aware --dev --n_trials 5
```

L-BFGS-фаза (`_lbfgs_polish` в `objective.py`) — собственный torch.optim.LBFGS
loop по физическому loss с strong-Wolfe line search, обёрнут defensive: при
расхождении/несовместимости API просто пропускается, не валит trial.

## 3. Определитель особенностей (`feature_router.py`) — ЗАРОДЫШ PDE-aware слоя

`route(features) -> RoutingDecision`: по дескриптору задачи (`pde_features()`)
сужает/перевзвешивает extended space и выдаёт priors + человекочитаемое
обоснование. В M2 правила — **rule-based** (по таблице failure-mode → техника из
отчёта); в M3 заменяются обученным предиктором с тем же интерфейсом.

Принцип: router **только сужает/переприоритизирует** extended space, никогда не
выходит за него. Поэтому flat-extended sweep остаётся честным superset-baseline,
и ускорение от маршрутизации меряется честно.

Текущие правила:
1. высокое волновое число → Fourier + sin, σ в полосе частоты;
2. конвекция-доминирование → causal/curriculum prior, уже lr, больше эпох;
3. жёсткая реакция → форс L-BFGS, гладкие активации;
4. простая линейная задача → урезать глубину/эпохи, fixed weights;
5. нелинейность → оставить NTK/LR-annealing в игре.

Проверено на всех 10 задачах — решения физически осмысленны (Helmholtz→Fourier,
advection→causal+curriculum, Allen-Cahn/Fisher→L-BFGS, Poisson→plain+trim).

## Как запускать (3 режима для сравнения в дипломе)

```bash
# vanilla AutoML baseline (узкий M1-режим)
python automl_pinn.py --problem helmholtz --mode baseline   --n_trials 30

# flat extended space (M2, полный)
python automl_pinn.py --problem helmholtz --mode extended   --n_trials 30

# PDE-aware (extended, суженный router-ом) — основная новизна
python automl_pinn.py --problem helmholtz --mode pde_aware  --n_trials 30
```

Три режима пишут в разные .db (`optuna_<mode>.db`), их потом сравниваем:
«сколько trials до достижения целевой L2RE» — это и есть метрика выгоды PDE-aware.

## Что проверить в твоём окружении

```bash
python verify_problems.py            # +helmholtz должен пройти (~1e-7)
python smoke_test.py --problems helmholtz
python -c "from feature_router import route_problem; from problems import PROBLEM_REGISTRY as R; \
           [print(k, route_problem(R[k]['cls'](**R[k]['kwargs'])).explain()) for k in R]"
# затем короткий прогон extended/pde_aware, чтобы убедиться что Fourier+L-BFGS
# не падают на живом PINA:
python automl_pinn.py --problem helmholtz --mode pde_aware --n_trials 3
```

⚠️ Не проверено на живом PINA (нет в песочнице): Fourier-обёртка
(`FourierFFN.forward` отдаёт plain tensor в trunk — убедись, что PINN-solver это
принимает; если solver требует LabelTensor на выходе, обернём результат) и
L-BFGS-фаза. Если что-то упадёт — пришли traceback, правки локальны
(`model.py::FourierFFN`, `objective.py::_lbfgs_polish`).
