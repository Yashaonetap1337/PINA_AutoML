# Шаг 1 (M1) — фундамент: окружение, корректная метрика, 9 задач, воспроизводимость

Этот документ описывает первый шаг разработки по плану из исследовательского
отчёта. Цель шага — **починить фундамент**, на котором будут стоять все
дальнейшие эксперименты, до того как тратить GPU-часы кластера. Без этого
шага все sweeps оптимизировали бы неверную цель.

---

## TL;DR что сделано

1. **Исправлена критическая ошибка в метрике валидации** (главное).
2. **Зафиксировано окружение** (`requirements.txt`, `pina-mathlab==0.2.6.post2603`).
3. **Добавлены 2 недостающие задачи** → теперь все 9 уравнений из отчёта.
4. **Добавлена воспроизводимость** (seed на каждый trial).
5. **Добавлен слой метаданных задачи** (`condition_specs`, `pde_features`) —
   задел под PDE-aware meta-AutoML (M3).
6. **Добавлен M1-гейт** `verify_problems.py` — проверка, что аналитические
   решения реально удовлетворяют своим уравнениям.

---

## 1. Главное: ошибка в метрике (почему это критично)

В исходном `objective.py` для задач **без** аналитического решения (Burgers,
Allen–Cahn) использовался fallback:

```python
def compute_residual_mse(model, problem, ...):
    out = model(inp)
    mse = torch.mean(out ** 2)   # <-- это среднее КВАДРАТА ВЫХОДА, а не невязка PDE
    return mse
```

`mean(u**2)` — это просто средний квадрат выхода сети. Сеть, выдающая
**тождественный ноль `u ≡ 0`**, получает идеальную оценку `0.0`. То есть
AutoML вознаграждал вырожденное нулевое решение — ровно тот failure mode
(trivial-solution collapse), который описан у Krishnapriyan et al. (2021).

Численное доказательство (`mean(u**2)`, «меньше = лучше»):

| Сеть | Старая метрика | Должно быть |
|---|---|---|
| тривиальная `u≡0` | **0.0000** (старая метрика считает ЛУЧШЕЙ) | плохо |
| приличная `u≈IC` | 0.4048 (старая метрика считает ХУЖЕ) | хорошо |

Ранжирование **инвертировано**. Любые выводы из таких sweeps были бы
недействительны.

### Как исправлено

Новый модуль `metrics.py` с двумя корректными целями:

- `relative_l2_error(...)` — когда есть аналитика: правильная относительная
  L2-ошибка `||u_pred − u_exact|| / ||u_exact||`.
- `pde_residual_objective(...)` — когда аналитики нет: **настоящая физическая
  невязка** (PDE + IC + BC), вычисленная через собственные уравнения задачи на
  отложенных точках. Для `u≡0` штрафуется ненулевым IC-членом (например, для
  Burgers IC `u(x,0) = −sin(πx)` даёт член `mean(sin²(πx)) = 0.5`).

Это согласуется с находкой Auto-PINN (Wang et al., 2022): физический
training-loss коррелирует с тестовой ошибкой и годится как proxy. Ключевое —
это **полный физический loss**, а не магнитуда выхода.

---

## 2. Новые / изменённые файлы

| Файл | Статус | Назначение |
|---|---|---|
| `requirements.txt` | новый | фикс версий (PINA, torch, optuna, …) |
| `reproducibility.py` | новый | `seed_everything()` — Python/NumPy/torch/Lightning |
| `metrics.py` | новый | корректные метрики (ядро шага) |
| `problem_mixin.py` | новый | `MetadataMixin`: `condition_specs()`, `pde_features()`, `FEATURE_SCHEMA` |
| `verify_problems.py` | новый | M1-гейт: аналитика удовлетворяет PDE + проверка метаданных |
| `problems.py` | изменён | +Klein–Gordon, +Fisher–KPP; ко всем задачам добавлены `CONDITION_SPECS` и `PDE_FEATURES` |
| `objective.py` | изменён | использует `metrics.py`; seed на trial; удалён сломанный `compute_residual_mse` |
| `smoke_test.py` | изменён | `--fast` теперь включает burgers (проверка residual-цели) |

Не тронуты пока: `model.py`, `study.py`, `automl_pinn.py`, `run_all.sh`,
`analysis*` — их очередь в M1.нед4 / M2 (Hyperband, RDB-backend, расширенный
search space). См. отчёт, разделы «Технические рекомендации» и «План M2».

---

## 3. Девять уравнений (соответствие отчёту)

| ключ | класс | exact? | цель валидации | заметка |
|---|---|---|---|---|
| `poisson` | elliptic | да | rel-L2 | `sin(πx)sin(πy)` |
| `laplace` | elliptic | да | rel-L2 | `sin(πx)sinh(πy)/sinh(π)` |
| `heat` | parabolic | да | rel-L2 | `sin(πx)e^{−απ²t}` |
| `burgers` | parabolic | нет | **residual** | ν=0.01/π |
| `allen_cahn` | parabolic | нет | **residual** | ε=0.01 (жёсткая) |
| `fisher_kpp` | parabolic | нет | **residual** | **новая**; реакция r=5 (failure mode) |
| `wave` | hyperbolic | да | rel-L2 | `sin(πx)cos(cπt)` |
| `advection` | hyperbolic | да | rel-L2 | `sin(π(x−ct))` |
| `klein_gordon` | hyperbolic | да | rel-L2 | **новая**; manufactured solution |

Klein–Gordon использует *manufactured solution* `u = x·cos(t) + x·t` с
источником `f = x·t` (проверено: невязка ~6e-8). Это даёт гиперболическую
задачу с источником И аналитикой — удобно для контроля rel-L2.

---

## 4. Как запустить (в твоём окружении с PINA)

```bash
# 1. окружение
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# torch под CUDA кластера ставить отдельно (см. комментарий в requirements.txt)

# 2. M1-ГЕЙТ: аналитика удовлетворяет уравнениям? (нужно torch + PINA)
python verify_problems.py            # ждём ALL CHECKS PASSED
python verify_problems.py --tol 1e-3 # если автоград шумит — чуть мягче допуск

# 3. smoke-test: ничего не падает на всех 9 задачах
python smoke_test.py --fast          # быстрая проверка (poisson/heat/burgers/wave)
python smoke_test.py                 # все 9

# 4. одиночный прогон (как раньше)
python automl_pinn.py --problem burgers --n_trials 5
python automl_pinn.py --problem allen_cahn --n_trials 5
```

---

## 5. Критерий приёмки M1 (acceptance gate)

Шаг считается выполненным, когда **одновременно**:

- [ ] `verify_problems.py` → `ALL CHECKS PASSED` (все аналитики удовлетворяют PDE
      с допуском ≤1e-3; метаданные согласованы);
- [ ] `smoke_test.py` (все 9) → `All 9 problems passed`;
- [ ] на `burgers` и `allen_cahn` метрика называется `residual-phys` и
      **строго положительна** (если ~0 — значит сеть ушла в `u≡0`, но теперь это
      штрафуется, а не вознаграждается);
- [ ] числа rel-L2 на задачах с аналитикой (heat, wave, poisson) при разумном
      бюджете (≥5k эпох) попадают хотя бы в порядок-два от литературных
      (см. таблицу L2 в отчёте, §6).

> ⚠️ Версии PINA. Я не смог поставить `pina-mathlab` в своей песочнице, поэтому
> код метрик и задач сверен с документацией PINA v0.2.6, но **не прогонялся
> на живом PINA**. Первое, что нужно сделать — запустить пункты 2–3 выше.
> Если что-то в API разойдётся (например, способ вызова `Equation.residual`
> или доступ к `LabelTensor`-меткам), пришли traceback — это правки на минуты,
> точки стыковки локализованы в `metrics.py` (функции `*_objective`,
> `model_output_labels`) и в `verify_problems.py` (класс `ExactModel`).

---

## 6. Что дальше (preview M1.нед4 → M2)

- `study.py`: `MedianPruner` → `HyperbandPruner`; `storage` → RDB-backend
  (`sqlite:///…` или PostgreSQL) для параллельного запуска на кластере.
- `model.py`: `epochs` 500–1000 → log[5 000, 50 000]; добавить Fourier features,
  Modified-MLP / PirateNet, расширенные активации.
- multi-objective study (rel-L2, время, число параметров).
- начать собирать meta-training set (пары PDE-features → best config) для M3.

Полный план — в исследовательском отчёте (артефакт «PDE-aware meta-AutoML…»).
