# Шаг 3 (M2.5) — рабочее взвешивание loss + экспериментальный конвейер

Закрывает «мёртвую ось» weight_scheme и даёт инструменты для эксперимента
«особенность задачи → нужные гиперпараметры».

## 1. weight_scheme теперь РЕАЛЬНО применяется

Раньше `weight_scheme` сэмплировался и логировался, но не влиял на обучение.
Теперь через `weighting.py::build_weighting` он передаётся в
`PINN(..., weighting=...)` (подтверждённый API PINA 0.2.6).

Схемы (имена приведены к тому, что реально есть в `pina.loss`):
- `fixed` → `weighting=None` (равные веса) — baseline;
- `ntk` → `NeuralTangentKernelWeighting(update_every_n_epochs=10, alpha=0.5)`
  (Wang-NTK 2022) — перебалансировка PDE vs BC/IC по следу NTK; помогает
  multi-scale и gradient-pathology;
- `self_adaptive` → `SelfAdaptiveWeighting()` (McClenny-Braga-Neto 2023) —
  обучаемые веса; помогает жёстким задачам.

Было `lr_annealing` (такого класса в PINA нет) → заменено на `self_adaptive`.
Defensive: если класс недоступен/сигнатура иная — откат на `fixed`, в лог
пишется `weight_scheme` (фактически использованная) и
`weight_scheme_requested` (что просили). Проверено: фабрика возвращает верные
объекты и корректно откатывается.

## 2. Конвейер экспериментов (2 новых файла)

### `run_experiments.py` — пакетный запуск
Прогоняет Optuna-study на каждую задачу, каждая в свою SQLite-БД.

```bash
# быстрый dev-прогон по ВСЕМ 10 задачам (1000-2000 эпох), 30 trials:
python run_experiments.py --mode extended --dev --n_trials 30

# боевой прогон на кластере, 100 trials:
python run_experiments.py --mode extended --n_trials 100

# подмножество:
python run_experiments.py --problems helmholtz allen_cahn poisson --dev
```
Сохраняет в `logs/<problem>/study_<mode>[_dev].db`. Поддерживает
`--n_jobs` (параллель trials), `--sampler`, `--pruner` (median/hyperband/none).

### `analyze_studies.py` — извлечение доказательства гипотезы
Читает study и строит кросс-задачную таблицу предпочтений топ-trial'ов.

```bash
python analyze_studies.py --mode extended --dev --top_frac 0.2 --csv results.csv
```
Выдаёт по каждой задаче: лучшую метрику + конфиг, importance (fANOVA),
предпочтения топ-20% trials по осям (architecture/activation/weight/lbfgs),
медианы числовых осей. И финальную **кросс-задачную таблицу** — это и есть
визуальное доказательство «особенность → гиперпараметр».

## 3. Рекомендованный порядок действий

1. **Сначала dev-прогон всех 10 задач** — убедиться, что сигнал
   «особенность→гиперпараметр» проявляется и пайплайн стабилен:
   ```bash
   python run_experiments.py --mode extended --dev --n_trials 30
   python analyze_studies.py --mode extended --dev
   ```
   Ожидаемая картина (если гипотеза верна): Helmholtz → arch=fourier;
   Allen-Cahn/Fisher-KPP → lbfgs=True + гладкие активации (tanh/softplus/silu);
   Advection/Wave → возможно sin + ntk/self_adaptive; Poisson/Laplace/Heat →
   plain MLP + fixed.

2. **Потом боевой прогон на кластере** (5000-30000 эпох, 100 trials, 3 seed)
   для финальных чисел в диплом.

3. **Фаза B (обобщающая способность)** — отдельным шагом: брать оптимальный
   конфиг одной задачи и проверять на другой того же/другого класса.

## Что проверить в твоём окружении

```bash
# взвешивание не падает на живом PINA:
python automl_pinn.py --problem allen_cahn --mode extended --dev --n_trials 3
# в логе: weight_scheme=ntk/self_adaptive/fixed без warning'ов об откате

# полный быстрый прогон + анализ:
python run_experiments.py --problems poisson helmholtz allen_cahn --dev --n_trials 10
python analyze_studies.py --problems poisson helmholtz allen_cahn --dev
```

⚠️ Не проверено на живом PINA: применяется ли `NeuralTangentKernelWeighting`
и `SelfAdaptiveWeighting` без ошибок именно в связке с твоими problem'ами
(некоторые weighting-схемы могут требовать определённой структуры conditions).
Если увидишь в логе массовые `... unavailable; using fixed` — пришли warning,
посмотрим, что схеме не хватает.
