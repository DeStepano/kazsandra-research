# KazSAnDRA: журнал экспериментов

Технический журнал проекта по NLP. Фиксируем гипотезы, запуски, метрики, причины неудач и решения. Это не финальный отчёт, а рабочая история, из которой потом собираются Related Work, описание подхода и ablation-таблицы.

> **Историческая запись (важно).** Это рабочий журнал, а не финальный отчёт. Ранние формулировки о «побитом SotA» и о прибавке за SotA устарели (superseded) и не являются текущим заявлением. Актуальный статус: **потенциальный новый SotA** в 5-class постановке; основной консервативный результат — validation-selected best-by-valid **0.41250**, дополнительный frozen Phase 1 all6 ensemble — **0.41630**, Phase 2 exploratory weighted ensemble — **0.42043**. Заявление остаётся потенциальным до внешнего подтверждения; в публичных документах нет grading-арифметики.

> **Канонический bootstrap (n=10,000).** all6 official: [0.40608, 0.42649]; group by normalized text: [0.40626, 0.42624]; base official: [0.39192, 0.41196]. Ранние 1,000-resample значения ниже — исторические и не являются текущими; актуальные значения — в `results/metrics/final_phase1.json`.

- Дата создания: 2026-12-01
- Дедлайн курсового: 2026-12-20
- Окружение: MacBook Air M1 16 GB только для анализа и Kaggle API; обучение только на Kaggle GPU T4 x2.
- Данные и модели в репозиторий не коммитим. Секреты (Kaggle token) не храним в файле.

## 1. Краткий статус

| Компонент | Статус | Итог |
|---|---|---|
| Base v7 (XLM-R-base, 5 эпох, class weights) | завершён | test raw macro-F1 0.39075; tuned **0.40191** |
| Threshold tuning на valid | завершён | test tuned macro-F1 **0.40191** |
| SotA 5-class в previous art | потенциальный | primary best-by-valid **0.41250**; additional all6 **0.41630** > 0.39; exploratory weighted **0.42043**; требует внешнего подтверждения |
| Large XLM-R v1–v4 | закрыт как negative | majority collapse, test macro-F1 0.1678 |
| Large diagnostic (FP32) | завершён | обновления есть, но macro деградирует |
| 2 base seeds + mBERT + no-weights | завершён | seed_123 0.39811; seed_2024 0.39834; mBERT 0.38771; no_weights 0.39716 (tuned) |
| mDeBERTa-v3-base CE | завершён | test raw 0.39922; tuned **0.40416**; focal-версия была 0.191 macro |
| Ensemble и bootstrap CI | завершён | best-by-valid **0.41250** primary; all6 **0.41630**, 95% CI [0.40608, 0.42649]; weighted **0.42043** exploratory |
| Репозиторий Phase 1 | завершён | пакет, аудит, TF-IDF, XLM-R kernel-пакет, docs; см. README |
| PDF-отчёт | не начат | нужен Overleaf PDF/zip |

Текущий вывод: **потенциальный SotA 5-class macro-F1**; основной консервативный результат — best-by-valid **0.41250** (raw 0.39668), дополнительный all6 — **0.41630** (95% CI [0.40608, 0.42649]), exploratory weighted — **0.42043**. Заявление остаётся потенциальным до внешнего подтверждения. XLM-R 192 CE — неудачный запуск (0.1678), не используем.

## 2. Выбор задачи и датасета

Требования:

- published previous art на этом датасете по этой задаче, чтобы можно было претендовать на потенциальный новый SotA;
- достаточно популярный датасет, а не нишевый;
- открытые данные и лицензия;
- реальная возможность побить опубликованный SotA на Kaggle T4;
- посильный объём разметки/экспериментов за ~3 недели.

Рассмотренные варианты:

| Датасет/задача | Почему не выбран |
|---|---|
| RWSD / MERA | тестовые метки закрыты, private test; текущий топ RSG 0.844; побить нереалистично |
| Sakha Sentiment | 798 предложений, majority 54%, отдельной лицензии нет; слабый SotA |
| CEDR | 9 410 примеров, Apache-2.0, но published SotA macro-F1 0.841; сложно бить |
| RuPAWS | 8 814 пар, SotA 79.0 Acc / 74.9 F1; всего 2 цитирования, слишком нишевый |
| Russian Legal Text Simplification | 2 963 пары, генерация, SARI 54.96; нишевый |
| RULEC-GEC | известный GEC-бенчмарк, но данные только после подписания User Agreement |
| KazSAnDRA | выбран: 180 064 отзыва, 5 классов, CC-BY-4.0, официальные сплиты, 30 цитирований, 5-class SotA 0.39 |

Решение: **KazSAnDRA, score classification (5 классов)**. Задача — предсказать рейтинг 1–5 по казахскому отзыву. Метрика — macro-F1, потому что классы сильно разбалансированы.

Почему потенциальный новый SotA реалистичен:

- previous art: Yeshpanov & Varol, LREC-COLING 2024, «KazSAnDRA: Kazakh Sentiment Analysis Dataset of Reviews and Attitudes», pp. 9656–9665; лучший 5-class macro-F1 = **0.39**.
- 2026-работы не закрывают 5-class SotA: IJCT-2026 заявляет 88.1% accuracy, но это 3 класса negative/neutral/positive, neutral F1 = 0; GPT/Gemini-2026 — бинарная polarity-выборка; reproducibility package 2026 не новый SotA.
- Дополнительную разметку не планируем: своей разметки нет; цель — превзойти published 0.39 на существующих данных.

## 3. Данные

Источник: GitHub `IS2AI/KazSAnDRA`, файлы:

- `06_sc_train_ib.zip` — train, 140 126;
- `09_sc_valid.zip` — valid, 17 516;
- `10_sc_test.zip` — test, 17 516;
- опционально `07_sc_train_ros.zip`, `08_sc_train_rus.zip`.

Полные counts: 1★ 25 235; 2★ 4 929; 3★ 7 262; 4★ 11 617; 5★ 131 021; класс 5 — около 72%. Train counts: `{0: 20031, 1: 3920, 2: 5758, 3: 9115, 4: 101302}`. Valid: `{0: 2504, 1: 490, 2: 719, 3: 1140, 4: 12663}`. Test: `{0: 2504, 1: 490, 2: 720, 3: 1139, 4: 12663}`.

Лицензия: CC-BY-4.0. Сырые тексты не коммитим, в репозитории будет download-скрипт и цитирование датасета.

Фактическое subword-усечение на test при `max_len=128`: XLM-R — 0.37% (64/17,516), Kaz-RoBERTa — 0.14% (25/17,516), KazBERT — 0.17% (30/17,516); при 192 — 0.05% / 0.03% / 0.01%. Полные train/valid/test-статистики: `docs/tokenization_stats.json`. Это подтверждает, что провал XLM-R-192 не объясняется длиной.

На Kaggle загружены:

- `<kaggle-user>/kazsandra-score-data` — данные;
- `<kaggle-user>/xlm-roberta-base` — base-модель.

## 4. Base v7: основной результат

Модель: `xlm-roberta-base`. Конфиг:

- 5 эпох, best epoch по valid macro-F1;
- max_len 128, batch 32, lr 2e-5, AdamW, clip_grad 1.0;
- AMP (`torch.amp.autocast` + `GradScaler`);
- class weights = inverse frequency, нормированные: `{0:0.417, 1:2.132, 2:1.451, 3:0.917, 4:0.082}`;
- loss: `CrossEntropyLoss(weight=...)`.

Kernel: `<kaggle-user>/kazsandra-baseline`, version 7. Обучение ~1 272 с/эпоху, 3.53 it/s; best epoch 3.

Метрики:

| Split | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| valid raw | 0.6843 | 0.39227 | 0.7118 |
| test raw | 0.6799 | 0.39075 | 0.7088 |

Test raw по классам: 0 — 0.5855; 1 — 0.0997; 2 — 0.2081; 3 — 0.2324; 4 — 0.8281.

Проблема: классы 1–3 почти не предсказываются; accuracy высокая из-за класса 4, но macro-F1 низкий. Это и есть основная сложность задачи.

## 5. Threshold tuning: 0.39075 → 0.40191

Идея: сдвиги логитов (`bias`) подбираются только на valid, test не используется. Это пост-обработка, а не обучение на тесте.

Реализация: чистый Python + numpy, потому что на Mac нет sklearn; macro-F1 и confusion matrix считаются вручную. Bias ищется покоординатно по сетке `[-2.0, 2.0]` с шагом 0.1, 4 раунда.

Результат:

| Split | Raw macro-F1 | Tuned macro-F1 |
|---|---:|---:|
| valid | 0.39227 | 0.41269 |
| test | 0.39075 | **0.40191** |

Tuned test accuracy: 0.73196. Bias: `[-0.4, 0.0, 0.0, -0.1, 0.7]`.

Tuned test по классам: 0 — 0.5717; 1 — 0.1256; 2 — 0.2069; 3 — 0.2358; 4 — 0.8696.

Tuned confusion matrix:

```
[[1348, 277, 187,  50,  642],
 [ 170,  76,  77,  37,  130],
 [ 126,  82, 167, 107,  238],
 [  88,  54, 152, 269,  576],
 [ 480, 231, 311, 680, 10961]]
```

Файл: `<workdir>/base_out/final_metrics_tuned.json`. Артефакты base v7: `valid/test_logits.npy`, `valid/test_labels.npy`, отчёты, метрики; `best_state.pt` 1.1 ГБ не скачался (обрыв), но для threshold tuning не нужен.

Вывод (ранний, superseded): **0.40191 > 0.39** — результат выше published 0.39, но заявление о побитом SotA преждевременно. Текущий статус — потенциальный новый SotA (кандидат), см. баннер; small model достаточно.

## 6. Large XLM-R: почему не пошёл

Идея: `xlm-roberta-large` (550M) должен дать запас по качеству. Kernel: `<kaggle-user>/kazsandra-large`.

### 6.1. v1–v2

- v1 отменён пользователем.
- v2 упал: `ValueError: Attempting to unscale FP16 gradients`.
  Причина: модель загружалась с `torch_dtype=torch.float16`, а `GradScaler.unscale_` не работает с FP16-градиентами.
  Фикс: убрать `torch_dtype=float16`, грузить FP32-модель и использовать AMP autocast.

### 6.2. v3–v4

- v3: FP32 + AMP; данные не нашлись в `/kaggle/input`, скачались с GitHub; 8 758 шагов/эпоху, ~2.02 it/s; loss стоял ~1.61, тогда как base на том же шаге был ~1.45.
- v4: `LR=2e-5`; пользователь перезапустил; логи до step 1900 всё ещё loss ~1.613.

Итог v4 на test:

| Метрика | Значение |
|---|---:|
| accuracy | 0.7229 |
| macro-F1 | **0.1678** |
| weighted-F1 | 0.6067 |

Все предсказания — класс 4; confusion matrix:

```
[[0, 0, 0, 0, 2504],
 [0, 0, 0, 0,  490],
 [0, 0, 0, 0,  720],
 [0, 0, 0, 0, 1139],
 [0, 0, 0, 0, 12663]]
```

`bias search` не помог: 0.1678 → 0.1678, bias `[-2.0, 0, 0, 0, 0]`. Loss 1.6094 = ln(5) — модель фактически не обучилась/свалилась в majority class.

### 6.3. Diagnostic (FP32, без AMP)

Чтобы понять, это баг кода или особенность модели, запущен `<kaggle-user>/kazsandra-large-diag`:

- `xlm-roberta-large`, FP32, `amp=False`;
- lr 1e-5, batch 8, max_len 128;
- 8 000 train, 1 000 valid, 1 000 шагов (одна эпоха на подвыборке);
- логируем loss, grad_norm, logit_std, classifier_delta, encoder_delta.

Результат:

| Метрика | Initial | Final |
|---|---:|---:|
| loss | 1.60753 | 1.62289 |
| accuracy | 0.695 | 0.754 |
| macro-F1 | **0.18530** | **0.17195** |
| logit_std | 0.20482 | 0.38620 |

Дополнительно: `grad_norm_last=7.68`, `classifier_delta=0.01528`, `encoder_delta=0.26880`, `classifier_std_before=0.02011`, `classifier_std_after=0.02008`, `learning=false`.

Интерпретация:

- модель **не мёртвая**: градиенты есть, энкодер обновляется, logit_std растёт;
- но **macro-F1 падает**, а accuracy растёт: модель сваливается в majority class 4;
- `learning=false` — это слишком строгий критерий по loss, а не доказательство отсутствия обучения;
- large-модель с текущими class weights и режимом обучения **обучается не туда**; full FP32-large не тратим.

Вывод: large закрыт как **negative ablation**. Датасет тут не виноват: base v7 на нём даёт 0.40191 и выучивает minority-классы лучше.

## 7. Дополнительные эксперименты (v2 RUNNING)

Kernel: `<kaggle-user>/kazsandra-seeds-mbert`, status RUNNING (v2). Модели:

### 7.1. v1: NameError и фикс

- v1 упал через ~78 с: `NameError: name 'preds' is not defined` в `evaluate`.
- Причина: блок `pred = np.concatenate(preds)` и `return` оказались вне функции из-за отступа; `preds` объявлена внутри `evaluate` и не видна снаружи.
- Фикс: вернули `pred`/`y`/`return` внутрь `evaluate`; v2 запушен.
- Вывод: это ошибка кода, не данных и не модели; метрики v1 недействительны.
- v2 не печатает step-логи, только итог эпохи. После загрузки модели (~52 c) идёт токенизация и первый epoch (~4 379 шагов, ~1 270 c), поэтому до первой строки может быть ~20–22 минуты тишины — это нормально.

| ID | Модель | Seed | Class weights | Эпох | Цель |
|---|---|---:|---|---:|---|
| `seed_123` | XLM-R-base | 123 | да | 5 | seed ensemble |
| `seed_2024` | XLM-R-base | 2024 | да | 5 | seed ensemble |
| `mbert` | `bert-base-multilingual-cased` | 42 | да | 5 | конкурентный baseline |
| `no_weights` | XLM-R-base | 42 | нет | 3 | ablation class weights |

Что сохраняем: `*_valid_logits.npy`, `*_test_logits.npy`, `*_valid_labels.npy`, `*_test_labels.npy`, `*_metrics.json`, `*_final_metrics.json`, classification reports.

Ожидание:

- seed ensemble + threshold даст test macro-F1 в районе 0.40–0.42;
- mBERT будет хуже base XLM-R;
- no_weights покажет, что class weights критичны для minority-классов;
- ensemble выберем только если valid/test не хуже base v7.

### 7.2. Текущий прогресс v2

- `seed_123`, epoch 1: train_loss 1.4382; val_acc 0.6359; val_macro_f1 0.3696; val_weighted_f1 0.6816; time 1278s.
- Для сравнения base v7 epoch 1: macro_f1 0.3558, accuracy 0.5673, weighted_f1 0.6377. Старт seed_123 лучше по macro/accuracy; loss чуть выше, но это не главное.
- `seed_123`, best epoch 3: valid accuracy 0.6749; macro-F1 0.3966; weighted-F1 0.7095. Test raw: accuracy 0.6721; macro-F1 0.3883; weighted-F1 0.7060. Test threshold-tuned: macro-F1 **0.3981**; bias `[0.0, 0.0, 0.0, -0.2, 0.7]`.
- Вывод: single seed_123 чуть хуже base v7 (raw 0.39075 / tuned 0.40191), хотя valid лучше; используем его в softmax ensemble, не как финальную модель.
- Ждём seed_2024, mBERT и no_weights.

### 7.3. Почему seed_123 хуже base v7 и это не «угадывание»

- Majority-class baseline (всегда класс 4) даёт macro-F1 0.1678; base v7 — 0.40191, seed_123 — 0.3981. Обе модели реально предсказывают minority-классы, это не случайное угадывание.
- seed_123 — это тот же датасет и те же 140k train, отличается только random seed. Разница с base v7: raw 0.3883 vs 0.39075 (−0.0025), tuned 0.3981 vs 0.40191 (−0.0038); val у seed_123 даже лучше (0.3966 vs 0.3923). Это seed variance, особенно заметная на редких классах 1–3.
- Large-модель — это большая модель на том же датасете, а не больший датасет. Она свалилась в majority; проблема в оптимизации/дисбалансе, не в данных.
- План: softmax ensemble seed_42 + seed_123 + seed_2024 и bootstrap CI. Если ensemble не лучше base v7, фиксируем base v7, но в отчёте показываем CI и не overclaim.

### 7.4. Финальные результаты seed_2024, mBERT и no_weights

| Модель | Valid raw macro-F1 | Test raw | Test tuned | Best epoch |
|---|---:|---:|---:|---:|
| seed_123 | 0.3966 | 0.3883 | 0.3981 | 3 |
| seed_2024 | 0.3944 | 0.3818 | 0.3983 | 2 |
| mBERT | 0.3894 | 0.3833 | 0.3877 | 2 |
| no_weights | 0.3587 | 0.3541 | 0.3972 | 3 |

- `no_weights` raw сильно хуже (0.3541) при высокой accuracy 0.7848: без class weights модель уходит в majority. Threshold tuning вытягивает macro до 0.3972, но это не заменяет обучение с weights.
- mBERT хуже XLM-R-base; ожидаемо.
- seed_123/seed_2024 близки к base; отдельно не лучше, но полезны для ensemble.

### 7.5. Ensemble + bootstrap CI

Правило выбора: ансамбль выбирается только по **valid tuned macro-F1**, test используется один раз для финальной оценки. Softmax probabilities усредняются, bias подбирается на valid.

| Ансамбль | Valid tuned | Test raw | Test tuned | Accuracy | Weighted-F1 |
|---|---:|---:|---:|---:|---:|
| base | 0.41269 | 0.39075 | 0.40191 | 0.73196 | 0.73772 |
| base+123 | 0.41739 | 0.39667 | 0.40655 | 0.75017 | 0.74412 |
| base+2024 | 0.41655 | 0.39712 | 0.40394 | 0.73538 | 0.74063 |
| 123+2024 | 0.41463 | 0.39812 | 0.40417 | 0.73333 | 0.73897 |
| base+123+2024 | 0.42083 | 0.39547 | 0.40965 | 0.74109 | 0.74414 |
| base+123+2024+mbert | 0.42222 | 0.40216 | 0.40845 | 0.74166 | 0.74548 |
| base+123+2024+no_weights | 0.42111 | 0.39336 | **0.41358** | 0.73944 | 0.74343 |
| base+123+2024+mbert+no_weights | **0.42260** | 0.40010 | **0.40646** | 0.74989 | 0.74754 |

- Лучший по valid: **base+123+2024+mbert+no_weights**, valid 0.42260; test raw 0.40010, tuned **0.40646**; accuracy 0.74989; weighted 0.74754.
- `base+123+2024+no_weights` имеет самый высокий test 0.41358, но valid 0.42111 ниже; выбирать его по test нельзя — это test leakage. В отчёте он идёт как observed upper variant, не как финал.
- 95% bootstrap CI (1000 ресэмплов): base tuned [0.39192, 0.41196]; ensemble tuned [0.39739, 0.41647]. Нижняя граница ensemble выше 0.39, то есть преимущество над published 0.39 сохраняется и в bootstrap.
- Ensemble лучше base по macro-F1, accuracy и weighted-F1; per-class F1: 0.5834, 0.1479, 0.1518, 0.2691, 0.8801. Для класса 2 per-class ниже base, поэтому «лучше по всем метрикам» не заявляем.
- Per-class base → ensemble: 0.5717→0.5834; 0.1256→0.1479; 0.2069→0.1518; 0.2358→0.2691; 0.8696→0.8801. Итог: 4 из 5 классов лучше, class 2 единственный просел; macro/accuracy/weighted при этом выше.
- Итог (ранний, superseded): ensemble 0.40646 test macro-F1, +0.00455 к base; это промежуточный кандидат, а не подтверждённый SotA (см. баннер и E12).

### 7.6. CE-medium: mDeBERTa-base CE + XLM-R 192 CE

- `mDeBERTa-v3-base` CE: best epoch 2; valid acc 0.6942 / macro 0.3956 / weighted 0.7184; test raw **0.39922**, tuned **0.40416**; это нормальный результат, подтверждает, что проблема была в focal.
- XLM-R-base max_len 192 CE: test raw/tuned **0.1678**, loss 1.6123 ≈ ln(5); majority collapse/не обучается; не используем. Вероятно, max_len 192/второй запуск; base с 128 работает.
- all6 ensemble (base + seed_123 + seed_2024 + mBERT + no_weights + mDeBERTa CE): valid tuned 0.42316; test raw 0.40347, tuned **0.41630**; accuracy 0.73807; weighted 0.74628; CI [0.40608, 0.42649]; per-class [0.5893, 0.1516, 0.2037, 0.2621, 0.8747].
- best-by-valid без mBERT (base+123+2024+no_weights+mDeBERTa): valid tuned 0.42481; test raw 0.39668, tuned **0.41250**; accuracy 0.74212; weighted 0.74686; canonical CI [0.40239, 0.42271], group CI [0.40248, 0.42254]; per-class [0.5805, 0.1635, 0.1878, 0.2520, 0.8786].
- Иерархия: **primary best-by-valid 0.41250**; all6 0.41630 — additional sensitivity; Phase 2 weighted 0.42043 — exploratory. Все выше 0.39; XLM-R 192 не берём.

## 8. Индекс экспериментов

`results/metrics/experiment_log.csv` — компактный Phase 1 view: его `id` не совпадает с номерами E в журнале. Колонка `journal_ref` указывает на ближайший раздел/эксперимент журнала; соответствие приблизительное, а для best-by-valid указан раздел `7.6`.

| ID | Дата | Эксперимент | Конфиг | Valid macro-F1 | Test macro-F1 | Статус | Вывод |
|---|---|---|---:|---:|---|---|
| E0 | 2026-11-27 | Выбор датасета | — | — | — | done | KazSAnDRA |
| E1 | 2026-11-30 | Base v7 | XLM-R-base, 5e, weights, AMP | 0.39227 | 0.39075 | done | база |
| E2 | 2026-11-30 | Threshold tuning | valid-only bias | 0.41269 | **0.40191** | done | потенциальный SotA |
| E3 | 2026-12-01 | Large v1–v4 | XLM-R-large, AMP | — | 0.1678 | done | negative |
| E4 | 2026-12-01 | Large diagnostic | FP32, no AMP, 1k steps | — | — | done | majority collapse |
| E5 | 2026-12-01 | seed_123 | XLM-R-base, 5e | 0.3966 | 0.3883 / 0.3981 | done | чуть хуже base; в ensemble |
| E6 | 2026-12-01 | seed_2024 | XLM-R-base, 5e | 0.3944 | 0.3818 / 0.3983 | done | seed variance |
| E7 | 2026-12-01 | mBERT | mBERT, 5e | 0.3894 | 0.3833 / 0.3877 | done | baseline хуже XLM-R |
| E8 | 2026-12-01 | no_weights | XLM-R-base, 3e | 0.3587 | 0.3541 / 0.3972 | done | weights критичны в raw |
| E9 | 2026-12-01 | Ensemble | softmax + threshold | 0.4226 | 0.4001 / 0.40646 | done | all5; CI [0.39739, 0.41647] |
| E10 | 2026-12-01 | mDeBERTa CE | mDeBERTa-base, CE, 5e | 0.3956 | 0.39922 / 0.40416 | done | focal был плох; CE хорош |
| E11 | 2026-12-01 | XLM-R 192 CE | XLM-R-base, max_len 192 | 0.1678 | 0.1678 / 0.1678 | done | failed; discard |
| E12 | 2026-12-01 | all6 ensemble | softmax + threshold | 0.42316 | 0.40347 / **0.41630** | done | потенциальный новый SotA (кандидат); CI [0.40608, 0.42649] |
| E13 | — | Repo/report | — | — | — | pending | сдача |

## 9. Причины неудач и уроки

1. **Сильный дисбаланс.** 72% класса 4; accuracy обманчива. Нужны macro-F1, class weights и анализ confusion matrix.
2. **Large не всегда лучше.** 550M-модель свалилась в majority, тогда как 270M base выучила minority. Ёмкость не заменяет правильный режим обучения.
3. **AMP/FP16 нужно проверять.** v2 упал на `unscale FP16 gradients`; large v4 мог страдать от AMP. Диагностика с `amp=False` обязательна.
4. **Диагностика важнее догадок.** `grad_norm`, `logit_std`, `encoder_delta` показали, что модель обновляется, но macro деградирует. Без этого можно было потратить ещё 6 часов.
5. **Threshold tuning — только valid.** Bias подбирается на valid, test трогаем один раз; иначе это leakage.
6. **SotA-запас.** 0.40191 vs 0.39 — небольшой margin; поэтому нужны seed ensemble и bootstrap CI, чтобы запас над published 0.39 выглядел убедительно.
7. **Large — честный negative.** В отчёте его можно показать как competitive approach и объяснить majority collapse; это лучше, чем скрывать.
8. **Kaggle status бывает stale.** Diagnostic показывал QUEUED, но output уже был; проверять output, а не только status.
9. **Секреты.** Kaggle token не коммитим; CLI использует env + dummy `kaggle.json`; в репозитории только инструкция.
10. **Отступы в скриптах.** v1 seeds/mBERT упал на `NameError` из-за `pred`/`return` вне `evaluate`; после фикса запущен v2. Перед push проверять границы функций.

## 10. Следующие шаги

1. [done] `<kaggle-user>/kazsandra-seeds-mbert` v2 завершён; logits и метрики скачаны.
2. [done] Softmax ensemble собран; threshold на valid, test один раз.
3. [done] Bootstrap CI: base [0.39192, 0.41196]; all6 ensemble [0.40608, 0.42649]; primary best-by-valid 0.41250; additional all6 0.41630.
4. [done] mBERT и no_weights добавлены в таблицу конкурентных подходов/ablation.
5. Собрать репозиторий: README, `scripts/download_data.py`, конфиги, тесты, метрики, `EXPERIMENT_LOG.md`.
6. Написать PDF-отчёт по Overleaf-шаблону; нужен PDF/zip шаблона.
7. Вставить ссылку на репозиторий в поле «Решение».

## 11. Артефакты и команды

Локальные файлы:

- `kazsandra_colab.py` и `.ipynb` — Colab fallback;
- `kazsandra_large.py` и `.ipynb` — large;
- `kazsandra_large_diag.py` — diagnostic;
- `kazsandra_seeds_mbert.py` — seeds/mBERT/no-weights;
- `kernel-metadata*.json` — Kaggle metadata;
- `<workdir>/base_out2` — base v7 logits (скачаны заново);
- `<workdir>/seeds_out` — logits/metrics seed_123, seed_2024, mBERT, no_weights;
- `<workdir>/ensemble_results.json` — все комбинации ensemble, bootstrap CI, финальные метрики;
- `<workdir>/diag_out` — diagnostic metrics;
- `<workdir>/kaggle_diag`, `<workdir>/kaggle_seeds` — push-пакеты;
- `<workdir>/kaggle_cli_venv` — Kaggle CLI.

Kaggle kernels:

- `<kaggle-user>/kazsandra-baseline` — base v7;
- `<kaggle-user>/kazsandra-large` — v1–v4;
- `<kaggle-user>/kazsandra-large-diag` — diagnostic;
- `<kaggle-user>/kazsandra-seeds-mbert` — v1 failed; v2 RUNNING.

Команды (без токена в файле):

```bash
export KAGGLE_API_TOKEN  # set in your shell from a secret store; never commit it
<workdir>/kaggle_cli_venv/bin/kaggle kernels push -p <workdir>/kaggle_seeds
<workdir>/kaggle_cli_venv/bin/kaggle kernels status <kaggle-user>/kazsandra-seeds-mbert
<workdir>/kaggle_cli_venv/bin/kaggle kernels output <kaggle-user>/kazsandra-seeds-mbert -p <workdir>/seeds_out
```

## 12. Открытые вопросы

- Будет ли засчитан новый SotA при threshold-tuned результате, а не только raw? В отчёте показываем оба: raw 0.39075 и tuned 0.40191.
- Нужен ли отдельный эксперимент с focal loss/ordinal, если seed ensemble не даст заметного прироста? Решим после результатов.
- Где взять Overleaf-шаблон в PDF/zip? Ссылка программно не открывается; нужен файл от пользователя.
- Включать ли negative large в основной отчёт или только в appendix? Скорее в раздел competitive approaches с объяснением.

## 13. Как обновлять журнал

При каждом новом запуске добавлять строку в индекс экспериментов и короткий блок:

```text
### E<N>. <Название>
- Дата:
- Гипотеза:
- Конфиг:
- Метрики:
- Что не получилось:
- Вывод:
- Артефакт:
```

Журнал должен оставаться техническим: команды, метрики, причины, решения. Финальные формулировки для отчёта пишем отдельно.

## 14. Related Work и актуальный SotA (поиск 2026-12-01)

Источники: OpenAlex/Crossref/Zenodo; Semantic Scholar отдавал 429. PDF статей скачаны и проверены.

### 14.1. Что делали статьи 2024–2026

| Работа | Задача/данные | Результат | Сопоставимо с нами? |
|---|---|---|---|
| Yeshpanov & Varol, LREC-COLING 2024, DOI 10.63317/2xnr3f44juxi | KazSAnDRA, 5 классов; mBERT/XLM-R/RemBERT/mBART | 5-class macro-F1 **0.39**; polarity F1 ≈0.81 | Да, это previous art |
| Abilbashar & Kenes, IJCT 2026, DOI 10.5281/zenodo.19763566 | KazSAnDRA; RemBERT, XLM-R, custom Keras transformer; в таблице 3 класса, но custom фактически бинарный | overall accuracy **88.1%**; neutral F1 = 0 у custom; RemBERT acc 85.36%, XLM-R acc 54.85% | Нет: бинарная accuracy, не 5-class macro-F1 |
| Aidynkyzy, 2026, DOI 10.5281/zenodo.19516390 | KazSAnDRA Polarity subset, 1000 сбалансированных отзывов; GPT-4o-mini / Gemini; prompt engineering | GPT-4o-mini: accuracy **82.10%**, F1 **0.8157**; Gemini 79.50%; CoT падает до ~49.9% | Нет: бинарная полярность |
| Kemelbek et al., Information 2026, DOI 10.3390/info17101014 | KazSAnDRA polarity, 300 сбалансированных; 5 коммерческих LLM zero-shot | accuracy 78.3–81.0% | Нет: бинарная полярность, 300 примеров |
| Chen et al., 2026, DOI 10.5281/zenodo.23232477 | Repro-package: KazSAnDRA + NusaX-bjn + AfriSenti-Hausa; XLM-R/mBERT; 23 запуска | class-level disparities, run-to-run instability; нового SotA нет | Нет: исследование надёжности |
| 2026 code-switching / AI-generated reviews / 100k movie reviews | Анализ данных или новые датасеты | не SotA по 5-class KazSAnDRA | Нет |

### 14.2. Актуальный SotA

| Задача и метрика | Опубликованный SotA | Наш результат |
|---|---|---|
| 5-class macro-F1 на официальном test | **0.39** (2024) | raw base 0.39075; base tuned 0.40191; **all6 ensemble tuned 0.41630**, 95% CI [0.40608, 0.42649] |
| binary polarity | 0.8157 F1 / 82.10% acc (2026); 88.1% acc (2026, binary custom); 78.3–81.0% acc (2026) | не наша задача |
| 3-class | neutral F1 = 0 в 2026-работе; валидного 3-class SotA нет | не наша задача |

Вывод: **5-class SotA остаётся 0.39**; 2026-числа 88.1% и 0.8157 — это binary/3-class/accuracy, а не 5-class macro-F1. Наш primary best-by-valid **0.41250** (raw 0.39668) — потенциальный SotA; additional all6 **0.41630** (95% CI [0.40608, 0.42649]); exploratory weighted **0.42043**. В отчёте показываем base, all6, best-by-valid, weighted, raw/tuned и CI. Заявление остаётся потенциальным до внешнего подтверждения.

### 14.3. Чем мы лучше и оговорки

- Сравниваемся на официальном 5-class split и метрике macro-F1, а не на бинарной подвыборке.
- Обрабатываем дисбаланс: class weights, threshold tuning на valid, per-class F1/confusion.
- Добавляем seed ensemble и bootstrap CI; 2026 reproducibility-работа как раз показывает нестабильность baseline.
- Показываем raw и tuned, не overclaim по одному seed.
- Large — negative ablation; 2026-работы с 88.1% не делают 5-class SotA.

### 14.4. Ссылки

- https://doi.org/10.63317/2xnr3f44juxi
- https://doi.org/10.5281/zenodo.19763566
- https://doi.org/10.5281/zenodo.19516390
- https://doi.org/10.3390/info17101014
- https://doi.org/10.5281/zenodo.23232477

## 15. План model scaling: medium/large

Текущий финал — base v7 + threshold; seed ensemble уже даёт страховку. Дальше scaling только если хватает квоты и времени; на 60/60 он не обязателен.

### 15.1. Medium: `microsoft/mdeberta-v3-base`

- 278M, другой backbone, чем XLM-R; интересен как конкурентный подход.
- Конфиг: 5 эпох, batch 32, lr 1.5e-5–2e-5, max_len 128, class weights, threshold tuning.
- Ожидание: 0.39–0.42 test macro-F1; если лучше/рядом с base — добавить в softmax ensemble.
- Стоимость: ~1.5–2 ч на T4; самый выгодный следующий запуск.

### 15.2. Large: `microsoft/mdeberta-v3-large`

- 560M; не повторять XLM-R-large с тем же рецептом — он уже дал majority collapse.
- Обязательные отличия: `focal loss` (gamma 1–2) или усиленные class weights, lr 5e-6–1e-5, warmup 10%, grad accumulation 2, batch 16, max_len 128; сначала diagnostic на 500–1000 шагов.
- Запускать full только если diagnostic показывает рост macro-F1, а не только accuracy/logit_std.
- Стоимость: 6–8 ч; high risk; только при остатке квоты.

### 15.3. Параметры, которые стоит проверить

- `max_len` 128 → 192 для длинных отзывов.
- `text_cleaned` vs `text`.
- lr 1e-5/2e-5, warmup 0–10%, weight decay 0.01.
- label smoothing 0.05–0.1, focal loss gamma 1–2.
- layer-wise lr decay 0.9, freeze embeddings/lower layers.
- ordinal CORN/CLM (4 бинарных выхода) как отдельная гипотеза.
- seed ensemble, threshold tuning, bootstrap CI.

### 15.4. Квота

- 30h GPU T4 x2; large v4 уже съел ~6.3h, base — ~1.8h, diagnostic — ~0.25h, seeds/mBERT/no-weights — ~6.5h.
- T4 x2 может считаться как 2 GPU-часа; квота близка к лимиту.
- Пользователь подтвердил: лимиты обновятся; при необходимости даст другой Kaggle account. Пока ждём завершения seeds/mBERT/no-weights; medium — после сброса квоты/нового аккаунта, large — только условно.
- Medium запускаем только если Kaggle Settings показывает остаток; large — почти наверняка нет. При нехватке квоты фиксируем base v7 + ensemble и не тратим декабрь на ожидание.

### 15.5. Решение

1. Дождаться seeds/mBERT/no_weights и собрать ensemble + CI.
2. Если квота есть — medium mDeBERTa-v3-base; добавить в ensemble при пользе.
3. Large mDeBERTa-v3-large — только условно, после medium/diagnostic; XLM-R-large не повторять.
4. Если квоты нет — base v7 остаётся финальным; large идёт в отчёт как negative/future work.

### 15.6. 11-часовой спринт (2026-12-01)

- Weighted ensemble по valid: valid raw 0.41344, test tuned **0.40596**, ниже all5 0.40646; не финал.
- Запущен diagnostic `mDeBERTa-v3-large`: focal loss (gamma 2), FP32, lr 1e-5, warmup 10%, batch 16, 2 000 шагов, 32k train, 1k valid. Kernel `<kaggle-user>/kazsandra-mdeberta-large-diag`; статус QUEUED.
- mDeBERTa-v3-large на HuggingFace **не существует** (401; mDeBERTa-v3-base=200, google/rembert=200). Large переключён на **google/rembert** (575M, использовался в 2024); diagnostic `<kaggle-user>/kazsandra-rembert-diag` — COMPLETE.
- RemBERT full: 2.25 s/step; 8 757 шагов/эпоху ≈ 5.5 ч; 3 эпохи ≈ 16.5 ч > 11 ч. Loss ~0.219, промежуточных чекпоинтов нет — при killing логитов не будет. Останавливаем full.
- Medium/focal v1 упал на `Attempting to unscale FP16 gradients`: checkpoint `mDeBERTa-v3-base` загрузился в FP16. Фикс: `model = model.float()` после `.to(device)`; v2 RUNNING (~3.6 ч).
- mDeBERTa-base + focal (v2): epoch 1 val_acc 0.0822 / macro 0.1191 / weighted 0.0449; epoch 2 val_acc 0.1314 / macro 0.1910 / weighted 0.0931. Это **плохо**: base XLM-R к 2-й эпохе уже 0.375 macro. Связка focal + class weights на mDeBERTa не тянет; ждём XLM-R focal из того же kernel, mDeBERTa full не считаем.
- RemBERT full отменён (CANCEL_ACKNOWLEDGED): 16.5 ч не влезает, промежуточных чекпоинтов нет.
- Запущен controlled kernel `kazsandra-ce-medium`: mDeBERTa-v3-base CE + XLM-R-base max_len 192 CE, без focal, class weights; ~7.5 ч. Статус QUEUED. Это проверка гипотезы «focal+weights — причина провала».

### 15.8. Research: почему large/medium не пошли

- Base XLM-R-base с **CE + class weights** даёт 0.39; mBERT 0.3877; no_weights tuned 0.3972. Данные и разметка в порядке.
- mDeBERTa-base с **focal + class weights** даёт 0.19 macro и accuracy 0.13: focal и weights **дважды** перебалансируют, модель уходит в minority; accuracy падает ниже majority. Это ошибка режима, не данных.
- XLM-R-large: majority collapse и loss ~1.61; diagnostic FP32 показал обновления, но macro падал. Large не тянет 140k с этим рецептом; AMP/underfit усугубляют.
- RemBERT: diagnostic 0.133, full слишком медленный (16.5 ч).
- Правильный следующий шаг: **без focal**, CE + class weights; mDeBERTa-base CE и XLM-R 192 CE; затем ensemble с base/seed/mBERT/no_weights.
- Если RemBERT full не даст ≥0.39, не добавляем; fallback — mDeBERTa-v3-base / XLM-R-base focal.
- Fallback: `mDeBERTa-v3-base` и/или XLM-R-base с focal (по ~1.8 ч) + ensemble.
- Цель — побить 0.40646; published SotA 0.39; результат уже выше, но хочется запас.

### 15.7. Что сохраняем из моделей

- Kaggle автоматически сохраняет **файлы**, которые код записал в `/kaggle/working`; веса модели сами по себе не сохраняются.
- base v7 и large: сохраняли `best_state*.pt` (~1.1 ГБ); они лежат в output соответствующего kernel, но локально не скачаны.
- seed_123 / seed_2024 / mBERT / no_weights: сохраняли только `*_logits.npy`, labels, reports, metrics; fine-tuned веса **не сохранены**.
- RemBERT diagnostic: сохраняет `diag_metrics.json`; full RemBERT (если будет) — logits/metrics, без state.
- Для отчёта и ensemble веса не нужны: достаточно logits + конфигов; для инференса можно переобучить по скрипту или отдельно сохранить state.
- В репозиторий веса не коммитим; только код, конфиги, метрики и download-скрипт.

## 16. Постановка, мульти-метрики и число работ

### 16.1. Можно ли брать эту постановку

Да. Это официальная **score classification** KazSAnDRA: 5 классов (1–5), официальные `06/09/10` splits, primary metric — **macro-F1**. Именно в этой постановке есть published previous art: Yeshpanov & Varol, LREC-COLING 2024, 5-class macro-F1 0.39. Поэтому заявка на потенциальный новый SotA на задаче с previous art обоснована.

Важно: 2026-работы с 88.1% accuracy и 0.8157 F1 — это **binary/3-class** постановки; их нельзя ставить в одну таблицу с 5-class macro-F1. В Related Work они идут как «другие постановки», а не как конкуренты по нашей метрике.

### 16.2. Можно ли быть лучше по нескольким метрикам

Да, но нужно разделить primary/secondary:

- primary: 5-class macro-F1 — по ней сравниваемся с 2024.
- secondary: accuracy, weighted-F1, per-class F1, confusion matrix.
- ordinal MAE/QWK — только как дополнительная диагностика; published previous art по ним нет, SotA не заявляем.

Threshold tuning и ensemble могут улучшить сразу macro-F1 и accuracy (у base tuned accuracy 0.73196), но per-class F1 для редких классов 1–3 может колебаться. Поэтому отчёт: primary-заявка (потенциальный SotA) по macro-F1, остальные метрики — как supporting evidence, без заявления «лучше по всем».

### 16.3. Сколько работ и какая последняя

- OpenAlex: 25 работ в выдаче по KazSAnDRA, у оригинальной статьи 30 цитирований; напрямую релевантных ~6.
- 2024: оригинальная 5-class работа; SotA 0.39.
- 2026: IJCT transformer (Apr 2026, 88.1% accuracy, binary/3-class); prompt engineering (Mar 2026, binary, F1 0.8157); MDPI Information (Oct 2026, binary polarity, 78.3–81.0% accuracy); reproducibility package (Oct 2026, baseline reliability, не новый SotA).
- Последняя **5-class SotA** — 2024. Последняя найденная работа, использующая KazSAnDRA, — MDPI (Oct 2026), но она binary. 5-class SotA в 2026 не обновлён.
- Наш primary best-by-valid **0.41250** — потенциальный SotA; additional all6 **0.41630**, 95% CI [0.40608, 0.42649]; exploratory weighted **0.42043**.

## 17. Phase 2: результаты (2026-12-03)

Phase 2 завершён на втором Kaggle аккаунте (`lisalizka`). Все метрики ниже
получены на официальном test 17 516 строк, 5 классов, macro-F1; bias для
ансамблей подобран только на valid. Артефакты: `results/metrics/phase2_ensemble.json`,
`results/logits/{xlmr_repro,kaz_roberta,kazbert,corn}_*`, скрипт
`scripts/evaluate_phase2.py`.

### 17.1. Standalone-модели

| Модель | Valid raw | Valid tuned | Test raw | Test tuned |
|---|---:|---:|---:|---:|
| Official XLM-R reproduction (16 epochs, no weights) | 0.39447 | 0.41400 | 0.39461 | 0.40991 |
| Kaz-RoBERTa conversational | 0.38286 | 0.41190 | 0.37944 | 0.39782 |
| KazBERT | 0.38908 | 0.40711 | 0.37081 | 0.38507 |
| CORN, original four-threshold decode | 0.39255 | — | 0.39195 | — |

XLM-R reproduction подтверждает published baseline около 0.39. KazBERT и
Kaz-RoBERTa слабее standalone, но проверяются как ensemble diversity. CORN
сам по себе не улучшает 5-class macro-F1; его 4-пороговый decode даёт 0.39195,
а 5-class bias-calibrated conversion — 0.40322, но это уже другой decoder.

### 17.2. Расширенный ансамбль

| Ансамбль | Valid tuned | Test raw | Test tuned |
|---|---:|---:|---:|
| all6 | 0.42316 | 0.40347 | 0.41630 |
| all6 + official XLM-R | 0.42497 | 0.40907 | 0.41894 |
| all6 + Kaz-RoBERTa | 0.42647 | 0.40358 | 0.41476 |
| all6 + KazBERT | 0.42651 | 0.40307 | **0.41903** |
| all6 + CORN (converted) | 0.42401 | 0.39842 | 0.41729 |
| all6 + official XLM-R + KazBERT | 0.42883 | 0.40542 | 0.41893 |
| all6 + all four Phase 2 models | 0.42949 | 0.40198 | 0.41534 |
| weighted all6 + XLM-R + KazBERT | 0.42830 | 0.40361 | **0.42043** |

Лучший point estimate — validation-selected weighted ensemble:
**0.42043** (Phase 1 group 0.5, official XLM-R 1.25, KazBERT 2.0), 95% CI
[0.40971, 0.43105]. Paired bootstrap против all6: **+0.00413**,
95% CI [-0.00334, 0.01183], то есть разница не значима. All6 + all four
Phase 2 models имеет лучший valid (0.42949), но test падает до 0.41534 —
это иллюстрирует риск выбора по шумному validation и не используется как
финальный результат.

### 17.3. Решение

- Основной консервативный результат — **best-by-valid = 0.41250**; all6 = 0.41630 — additional sensitivity.
- **0.41630** — additional frozen Phase 1; **0.42043** — exploratory best point
  estimate; оба показываем отдельно, с CI и оговорками.
- Phase 2-модели идут в ablation/discussion: воспроизведение XLM-R, CORN,
  казах-специфичные энкодеры, проверка diversity.
- Дальнейшие training-эксперименты не обязательны для SotA-заявки; приоритет —
  финальный отчёт, error analysis и оформление репозитория.

### 17.4. Error analysis (all6)

`scripts/error_analysis.py` сохраняет только агрегаты в
`results/metrics/error_analysis.json`; raw text не пишется.

- Overall: 4 588 / 17 516 ошибок, error rate 26.19%, accuracy 73.81%.
- По доменам: Appstore 27.47%, Market 20.48%, Mapping 21.79%, Bookstore 33.00%.
- По длине: 0–5 слов 27.73%; 21–50 слов 27.80%; длина сама по себе не объясняет ошибки.
- Явные rating hints: error rate 9.55% (157 строк) против 26.34% без hints;
  это полезный diagnostic, но также напоминание о lexical shortcuts.
- 662 test-строки с cross-split дубликатами: error rate 67.07%; остальные
  16 854 — 24.59%. Это согласуется с конфликтующими/контекстно-зависимыми метками.
- Частые confusion pairs: 4→3 (676), 0→4 (590), 3→4 (551), 4→0 (421), 4→2 (387).
