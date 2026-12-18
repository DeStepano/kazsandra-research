# KazSAnDRA: реестр результатов

Последнее обновление: 2026-12-19.

Этот файл — единая публичная точка входа во все эксперименты. Здесь только
агрегированные метрики, решения и ссылки на артефакты; сырые отзывы, веса и
Kaggle-токены не хранятся.

## 1. Постановка и статус

- Задача: five-class score classification KazSAnDRA, рейтинги 1–5.
- Официальные splits: train 140 126 / valid 17 516 / test 17 516.
- Primary metric: macro-F1 на официальном test.
- Published reference: **0.39** (Yeshpanov & Varol, LREC-COLING 2024, округлено).
- **SotA статистически не подтверждён.** Численно мы выше 0.39, но исходных
  per-example предсказаний авторов нет; формулировка — **potential new SotA**,
  not confirmed.
- Зафиксированный ансамбль **all6 = 0.41630** служит для сравнения.
- Консервативный primary Phase 1: **best-by-valid = 0.41250**.
- Exploratory Phase 2: **weighted = 0.42043**.
- Phase 4 nested selection принят на validation; frozen final test даёт
  exploratory raw **0.42336** / calibrated **0.41770**. Raw — максимальная
  точечная оценка проекта, но test исторически переиспользован, поэтому это не
  подтверждённый SotA.

## 2. Иерархия результатов

| Роль | Модель | Test raw | Test tuned |
|---|---|---:|---:|
| Primary conservative (Phase 1) | best-by-valid | 0.39668 | **0.41250** |
| Frozen Phase 1 | all6 | 0.40347 | **0.41630** |
| Best exploratory Phase 2 | all6 + sqrt + MLM + local XLM-R reproduction | 0.41274 | **0.42177** |
| Weighted Phase 2 | weighted all6 + XLM-R + KazBERT | 0.40361 | **0.42043** |
| Phase 4 final (exploratory test) | nested-selected five-model subset | **0.42336** | 0.41770 |
| Reproduction | local official-recipe XLM-R | 0.39461 | 0.40861 |
| Published | Yeshpanov & Varol 2024 | — | 0.39 |

Phase 4 raw test — максимальная точечная оценка, но подобранная на validation калибровка ухудшила
результат на test; кроме того, test уже использовался в предыдущих фазах. Nested-CV
оценивает **процедуру выбора**, а не несмещённую оценку одного фиксированного
подмножества.

## 3. Phase 1 individual models

Все tuned-значения основных таблиц пересчитаны исправленным последовательным
`tune_bias` (bias подбирается только на validation).

| Model | Test raw | Test tuned |
|---|---:|---:|
| XLM-R-base | 0.39075 | 0.40348 |
| XLM-R seed_123 | 0.38833 | 0.39932 |
| XLM-R seed_2024 | 0.38176 | 0.40098 |
| mBERT | 0.38331 | 0.38771 |
| XLM-R no_weights | 0.35414 | 0.40999 |
| mDeBERTa-v3-base CE | 0.39922 | 0.40418 |

## 4. Ансамбли и статистика

Разница между основным ансамблем и XLM-R без весов классов до калибровки
составила +0.04255 (95% ДИ [0.03252, 0.05281]), после одинаковой настройки
на validation она сократилась до +0.00251 (95% ДИ [-0.00606, 0.01115]).
Оба интервала получены парным бутстрэпом по группам нормализованных текстов.
По матрице RemBERT из таблицы 13 исходной статьи восстановлен macro-F1
0.39021. Разница с основным ансамблем после калибровки составляет +0.02229,
до калибровки — +0.00647. Для проверки неизвестной зависимости предсказаний
выполнена class-conditional multinomial симуляция при фиксированных support
(100 000 повторов, seed 42 для primary, 43 для RemBERT, 44 для raw primary): marginal SD 0.00508 у primary и 0.00553 у RemBERT;
при независимости отзывов внутри классов и нормальной аппроксимации разности получен приближённый 95% интервал с верхней границей стандартного отклонения по Коши–Шварцу
**[+0.00149, +0.04310]**, нулевая ковариация даёт [+0.00757, +0.03702].
Для сырой разности +0.00647 интервал [−0.01412, +0.02706] включает ноль. Это sensitivity
analysis, а не парный тест; исходная матрица не содержит идентификаторов строк,
а test переиспользован. Расчёт: `scripts/compare_published_rembert.py`,
артефакт: `results/metrics/published_rembert.json`.


| Ensemble | Valid tuned | Test raw | Test tuned | 95% CI |
|---|---:|---:|---:|---|
| all6 | 0.42316 | 0.40347 | 0.41630 | [0.40608, 0.42649] |
| best-by-valid | 0.42481 | 0.39668 | 0.41250 | [0.40239, 0.42271] |
| all6 + local XLM-R reproduction | 0.42718 | 0.40907 | 0.41773 | — |
| all6 + KazBERT | 0.42651 | 0.40307 | 0.41903 | [0.40861, 0.42924] |
| all6 + XLM-R + KazBERT | 0.42883 | 0.40542 | 0.41893 | — |
| all6 + sqrt + MLM + XLM-R repro | 0.42796 | 0.41274 | **0.42177** | [0.41129, 0.43231] |
| weighted Phase 2 | 0.42830 | 0.40361 | 0.42043 | [0.40971, 0.43105] |

- Paired all6 − base: **+0.01282**, CI [0.00477, 0.02093].
- Weighted − all6: **+0.00413**, CI [-0.00334, 0.01183] — **не значим**.
- all6 + KazBERT − all6: **+0.00273**, CI [-0.00241, 0.00802] — **не значим**.
- all6 + sqrt + MLM + XLM-R repro − all6: **+0.00547**, CI [-0.00124, 0.01242] — **не значим**, exploratory point estimate.
- Дополнительный grid search весов (группы sqrt/MLM/repro) не побил 0.42177:
  лучший valid 0.42988 дал test 0.41624; equal-weight new ensemble оставлен.
- Primary vs local official-recipe XLM-R reproduction: **+0.00390**, CI [-0.00642, 0.01439] — **не значим**.
- Primary vs Phase 1 XLM-R: **+0.00903**, CI [0.00106, 0.01703].
- Primary vs XLM-R without class weights: **+0.00251**, CI [-0.00606, 0.01115] — **не значим**.
- **Raw Phase 4 vs raw all6**: **+0.01989**, group-bootstrap CI **[0.01068, 0.02945]**.
- **Raw Phase 2 vs raw all6**: **+0.00927**, CI **[0.00184, 0.01694]**.
- **Raw Phase 4 vs raw local XLM-R reproduction**: **+0.02876**, CI **[0.01817, 0.03954]**.
- **Calibrated Phase 2 (0.42177) vs calibrated primary (retrospective)**: **+0.00926**, group-bootstrap CI **[0.00210, 0.01650]**.
- **Calibrated Phase 2 vs calibrated all6**: **+0.00547**, paired row-bootstrap CI **[-0.00124, 0.01242]** — **не значим**; это ограничение сравнения с all6, а не с primary.
- **Calibrated Phase 4 vs calibrated all6**: **+0.00140**, CI [-0.00721, 0.01014] — **не значим**.
- Source: `results/metrics/test_mode_comparisons.json`; test comparisons are exploratory because the test was inspected earlier.

### 4.1 Отозванный вспомогательный эксперимент (9 декабря)

`scripts/optimize_ensemble.py` раньше подбирал bias на test после выбора весов
на validation. Его tuned-оценки и интервалы отозваны. После исправления
(валидационный bias фиксируется до test) корректные значения:
uniform probability **0.41630**, uniform logit **0.41859**, optimized
probability **0.41362**, optimized logit **0.41186**; 95% bootstrap CI для
optimized probability **[0.40352, 0.42396]**, для logit **[0.40171, 0.42225]**.
Они не входят в основные таблицы. Primary, all6, Phase 2 и Phase 4 считаются отдельными путями;
повторный подбор их bias на validation воспроизвёл сохранённые test-предсказания
на всех 17 516 строках. Официальный test уже использовался в разработке, поэтому
все test-сравнения exploratory. Источник: `results/metrics/ensemble_optimization.json`.

## 5. Phase 2 и последующие модели

Все значения ниже используют исправленный `tune_bias`; native threshold decode
для threshold-BCE не калибруется.

| Experiment | Valid tuned | Test raw | Test tuned | Итог |
|---|---:|---:|---:|---|
| Official XLM-R reproduction | 0.41357 | 0.39461 | 0.40861 | воспроизведение, не улучшение |
| Kaz-RoBERTa conversational | 0.41190 | 0.37944 | 0.39782 | отрицательно |
| KazBERT | 0.40152 | 0.37081 | 0.37933 | отрицательно |
| CORN / threshold-BCE (native decode) | 0.39255 | 0.39195 | — | отрицательно |
| MLM 1 epoch + XLM-R | 0.42067 | 0.40089 | 0.40376 | all6+MLM 0.41602 — отрицательно |
| MLM 3 epochs + XLM-R | 0.41704 | 0.39307 | 0.41071 | alone — отрицательно |
| sqrt class weights, XLM-R | 0.41421 | 0.40704 | 0.40975 | alone — отрицательно |
| RemBERT (best epoch 3, 6 epochs before 12h timeout) | 0.41760 | 0.39474 | 0.41018 | all6+RemBERT 0.41307 — отрицательно |
| XLM-R-large (1 epoch) | — | 0.16784 | 0.16784 | majority-collapse; закрыт |
| XLM-R-large tiny-overfit (250 balanced, 500 steps) | — | — | — | all class 0, loss ≈ln5; архитектура закрыта |
| Short-review specialist (≤5 words) | 0.16784 | 0.16784 | 0.16784 | majority-collapse; закрыт |
| Qwen3.5-4B Kazakh smoke (2k/120 steps) | — | 0.17452 | — | majority-collapse; full не запускался |
| Character TF-IDF + LogReg | — | 0.35517 | — | ensemble 0.41242 — отрицательно |

- MLM 3 epochs + XLM-R: best epoch 4; valid tuned 0.41704, test raw 0.39307,
  tuned 0.41071; checkpoint-per-epoch сохранён.
- sqrt class weights: best epoch 4; valid tuned 0.41421, test raw 0.40704,
  tuned 0.40975.
- HPLT `HPLT/hplt_bert_base_kk`: **pilot 4,096 train / 1,024 valid, 2 epochs** —
  valid macro-F1 **0.28546**, test **0.28678**; prediction counts
  `[1848, 1867, 123, 5270, 8408]`, не majority-collapse. Починен
  `MaskedSoftmax.backward` (стандартная формула softmax-градиента вместо
  несовместимого `softmax_backward_data`).
  **Full 140k, 5 epochs:** best epoch 2, best valid **0.39327**, test
  **0.38927** — ниже all6 0.41630 и local official-recipe XLM-R 0.40861; HPLT закрыт как
  отрицательный результат.
  Метрики pilot: `results/metrics/hplt_pilot_metrics.json`.
- Translation view `kaz_Cyrl → rus_Cyrl`, NLLB-200, 2k train / 1k valid:
  original→original **0.17195**, original→translated **0.17195**,
  translated→translated **0.25514**, translated→original **0.22605**.
  Модели схлопнулись в 5★ (original view) или 1★/5★ (translated view);
  классы 2–4 не предсказываются. Pilot отрицательный; Tilmash недоступен
  без HF-доступа. Метрики: `results/metrics/translation_pilot_metrics.json`.

## 6. Phase 4: nested ensemble selection

Phase 4 не обучает новые энкодеры. Пул — 16 уже обученных моделей
(`configs/phase4_models.yaml`); `all6` включён как фиксированный reference, а
`best-by-valid` исключён, потому что его состав выбирался на полном validation.
Поиск использует только validation logits; test paths вынесены в отдельный
`configs/phase4_test.yaml`.

- Nested selection: mean macro-F1 **0.42701** против all6 **0.41893**;
  repeated paired group-bootstrap delta **+0.00808**, 95% CI
  **[0.00125, 0.01493]**; repeat deltas +0.01131 и +0.00485; 8/10 outer folds
  positive.
- Guards: class-2 F1 +0.00676 (support 1,438), class-3 F1 +0.01257
  (support 2,280); train-nonoverlap delta **+0.00837** на 16 938 строках.
  Acceptance — `true`.
- Frozen full-validation subset: `xlmr_repro, kazbert, hierarchical,
  mdeberta_raw_domain, xlmr_sqrt`; bias `[-0.4, 0.0, 0.1, -0.1, 0.0]`;
  equal probability averaging.
- Final exploratory test: raw macro-F1 **0.42336** (accuracy 0.74589),
  calibrated **0.41770** (accuracy 0.74087). Калибровка на test ухудшила
  результат; raw — максимальная точечная оценка, но test переиспользован.
  Это **не** подтверждённый SotA.
- Артефакты: `results/metrics/phase4_nested_cv.json`,
  `results/metrics/phase4_shortlists.json`,
  `results/selection/phase4_frozen_selection.json`,
  `results/metrics/phase4_final_test_exploratory.json`,
  `results/metrics/phase4_train_overlap_sensitivity.json`; протокол —
  `docs/PHASE4_PROTOCOL.md`.

## 7. Диагностика ошибок и данных

- all6: 4 588 / 17 516 ошибок; error rate **26.19%**; accuracy 73.81%.
- primary best-by-valid: 4 517 ошибок; error rate **25.79%**.
- Domains all6: Appstore 0.41418 (13 257), Market 0.45148 (2 910),
  Mapping 0.41869 (849), Bookstore 0.30188 (500).
- Длины (all6): 0–5 слов **0.3779** (8 225 объектов), 11–20 — 0.4596,
  21–50 — 0.5061.
- Primary per-class F1: 1★ 0.5805, 2★ 0.1635, 3★ 0.1878, 4★ 0.2520,
  5★ 0.8786.
- 662 test-строки с cross-split дублями: error **67.07%** против 24.59% на
  остальных; всего 2 833 неуникальные группы, и все 2 833 конфликтуют по
  метке. Только внутри test — 68 повторяющихся групп, все 68 конфликтуют,
  это 139 строк. Ещё 1 112 групп пересекают split, 662 test-строки имеют
  совпадение с train/valid, 711 test-строк в конфликтующих группах.
- 157 явных rating hints: error 10.19% против 25.93%.
- Top confusions primary: 1→5 (650), 5→4 (596), 4→5 (587), 1→2 (372),
  5→1 (360).

## 8. Ablation, OOF и retrieval

- Leave-one-out: ни одну из шести моделей нельзя убрать без падения.
  Δ test при удалении: base −0.00450, seed_123 −0.00294, seed_2024 −0.00382,
  mBERT −0.00379, no_weights −0.00198, mDeBERTa −0.00984.
- OOF/DE-оптимизация весов (после исправления bias на validation):
  probability **0.41362**, logit **0.41186** — ниже all6 0.41630; старые
   0.41569/0.41202 отозваны. Group-CV также не подтверждает выигрыш.
- Exact-text retrieval: **0.40776** — хуже all6.
- Domain-prefix, domain offsets, raw/clean text, duplicate-soft labels,
  hierarchical ordinal, validation stacking — все отрицательные.
- Phase 4 nested selection — единственная validation-процедура, прошедшая
  предзаявленные acceptance criteria против all6; её test-оценка остаётся
  exploratory.

## 9. Артефакты

- `results/metrics/final_phase1.json` — официальный test, dedup, domain,
  bootstrap.
- `results/metrics/primary_candidate.json` — primary 0.41250 и CI.
- `results/metrics/phase2_ensemble.json` — Phase 2, weighted, bootstrap.
- `results/metrics/new_models_ensemble.json` — MLM/sqrt + all6 ensembles,
  CIs and paired bootstrap.
- `results/metrics/error_analysis_primary.json` и
  `results/metrics/error_analysis.json` — ошибки primary/all6.
- `results/metrics/ensemble_ablation.json` — leave-one-out, rescue/harm,
  короткие отзывы.
- `results/metrics/ensemble_optimization.json` — OOF/DE-оптимизация.
- `results/metrics/exact_retrieval.json` — retrieval.
- `results/metrics/char_ensemble.json` — character-level.
- `results/metrics/phase4_nested_cv.json`,
  `results/metrics/phase4_shortlists.json`,
  `results/selection/phase4_frozen_selection.json`,
  `results/metrics/phase4_final_test_exploratory.json` — Phase 4.
- `results/metrics/test_mode_comparisons.json` — raw/calibrated pair comparisons.
- `results/logits/` — сохранённые logits/labels всех моделей.
- `docs/DATASET_CARD.md`, `docs/MODEL_CARD.md`, `docs/RESEARCH_SUMMARY.md`,
  `docs/PHASE3_PROTOCOL.md`, `docs/PHASE4_PROTOCOL.md`.

## 10. Что осталось

1. **HPLT BERT:** full 140k проверен — 0.38927 test, ниже all6; закрыт как
   отрицательный результат.
2. **Translation view Kaz → Rus/Eng:** пилот NLLB-200 2k/1k завершён —
   translated→translated 0.25514, original→original 0.17195, классы 2–4
   не предсказываются; отрицательный результат. Tilmash недоступен без
   HF-доступа.
3. **XLM-R-large tiny-overfit** (250 balanced, 500 steps) завершён: все
   предсказания класс 0, loss ≈ ln5; архитектура закрыта.
4. **MLM 3 epochs / sqrt weights** проверены; standalone ниже all6, но
   all6 + sqrt + MLM + XLM-R repro даёт exploratory **0.42177** (CI включает 0).
5. **Phase 4:** nested selection процедуры принят на validation; final test
   raw 0.42336 / calibrated 0.41770 — exploratory, не подтверждённый SotA.
6. **Оговорка:** published 0.39 округлён; per-example предсказаний авторов нет;
   заявляем potential new SotA, не confirmed.
