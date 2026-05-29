# Шаг 7 — ось «тип солвера» (PINN / CausalPINN / RBAPINN)

Превращает **тип солвера** в ось поиска — это техника-спасатель под особенность
задачи, ядро гипотезы «особенность → техника».

## Что добавлено

`solvers.py`:
- `ALL_SOLVERS = ["pinn", "causal", "rba"]`;
- `compatible_solvers(features)` — фильтр совместимости: `causal` только для
  time-dependent задач (CausalPINN требует TimeDependentProblem, иначе
  ValueError); `pinn`/`rba` — для любых;
- `build_solver(...)` — строит нужный солвер из PINA, с defensive-откатом на
  PINN при несовместимости/ошибке.

Солверы (подтверждённые сигнатуры PINA 0.2.x):
- `PINN` — базовый (контроль);
- `CausalPINN(eps=100)` — causal-взвешивание по времени (Wang 2024); под
  конвекцию/реакцию (advection, fisher_kpp);
- `RBAPINN(eta=1e-3, gamma=0.999)` — residual-based attention (Anagnostopoulos
  2024); под резкие фронты (allen_cahn, burgers).

`model.py` — `SearchSpace.solver_types` + под-параметры (`causal_eps`,
`rba_eta`, `rba_gamma`), сэмплируются только когда выбран соответствующий
солвер (нет дублирования параметров Optuna).

`objective.py` — перед build_model фильтрует `solver_types` по совместимости
задачи (минимальная роль роутера), строит солвер через `build_solver`. Фаза
L-BFGS остаётся на обычном PINN (техника уже применена в Adam-фазе).

`feature_router.py` — Rule 6: в режиме pde_aware тоже отсекает несовместимые
солверы (не навязывает выбор, только убирает невалидные).

## Минимальная роль роутера (как просили)

Роутер/фильтр НЕ навязывает технику — он только **убирает несовместимые**.
Для poisson (не time-dependent) `causal` выпадает автоматически; перебираются
только `pinn` и `rba`. Для advection доступны все три. Это и есть «PDE-aware,
но мягко»: задача определяет допустимое множество техник, TPE выбирает внутри.

## Проверено (мок-тест)

- фильтр: elliptic → [pinn, rba], time-dep → [pinn, causal, rba] ✓
- build_solver диспетчеризует pinn/causal/rba корректно ✓
- build_model сэмплирует solver_type + под-параметры без дублей ✓

## Что проверить на живом PINA (НЕ проверялось в песочнице)

```bash
# причинный солвер на time-dependent — не падает?
python3 automl_pinn.py --problem advection --mode extended --dev --n_trials 3
# RBA на резкой задаче
python3 automl_pinn.py --problem allen_cahn --mode extended --dev --n_trials 3
# проверить, что causal НЕ предлагается для poisson (в логе solver_type ∈ {pinn,rba})
python3 automl_pinn.py --problem poisson --mode extended --dev --n_trials 3
```
В логах смотри `solver_type=` и `solver_used=`. Если causal/rba падают на твоей
версии PINA — defensive-откат на PINN сработает (увидишь warning), пришли его.

## Дальше (не сделано)

- обострение задач (Helmholtz k большое, Advection β большое, Allen-Cahn ε малое)
  — чтобы контраст «техника-спасатель» стал ярким;
- включить Fourier (сейчас архитектура только plain);
- R3Refinement (адаптивные точки) и SelfAdaptivePINN/GradientPINN — вторая волна.

---

## Шаг 7b — causal time-grid discretisation (исправление скорости)

ПРОБЛЕМА: CausalPINN на живом PINA шёл ~6 эпох за 10 минут. Причина — в самом
CausalPINN: он сортирует точки по времени, бьёт на чанки по УНИКАЛЬНОМУ t и
гоняет Python-цикл по чанкам (отдельный расчёт невязки на каждый уникальный t).
При random-сэмплинге почти все t уникальны → ~2000 чанков по 1 точке. Сам код
PINA это комментирует: "this is very bad for GPU".

РЕШЕНИЕ (вариант А, по литературе Wang 2024): causal предполагает СЕТКУ ПО
ВРЕМЕНИ — немного упорядоченных временных слоёв (16-100), на каждом много
пространственных точек. `solvers.discretise_for_solver` для causal-солвера
применяет к PDE-домену `sample_rules={"t": grid(32 слоя), "x": random}`, а к
прочим доменам (IC с фиксированным t, BC) — обычный сэмплинг. Число чанков
падает с ~2000 до 32 → большое ускорение И структура, которую метод ожидает.

Проверено мок-тестом: causal → grid-по-t на pde, uniform на ic/bc; остальные
солверы → один обычный вызов (без изменений).

ПРОВЕРИТЬ на живом PINA: что advection с solver_type=causal теперь идёт быстро
(не 6 эпох за 10 мин). Если BC-условие с интервальным t всё ещё плодит чанки —
сообщи, распространим сетку по времени и на него.
