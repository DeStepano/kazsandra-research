# KazSAnDRA: краткое описание исследования

> **Историческая справка.** Ниже сохранены Phase 1 формулировки и старые
> 1k bootstrap CI; актуальные замороженные результаты — в README и
> `results/metrics/final_phase1.json`, актуальные Phase 2 — в
> `results/metrics/phase2_ensemble.json`.

**Идея.** Мы решаем задачу 5-class score classification на казахском датасете отзывов KazSAnDRA: по тексту отзыва предсказать рейтинг 1–5. Primary metric — macro-F1 на официальном test split, потому что классы сильно разбалансированы (класс 5 — около 72%). В previous art именно для этой 5-class постановки опубликован лучший результат macro-F1 = 0.39 (Yeshpanov & Varol, LREC-COLING 2024). Работы 2026 года с числами 88.1% accuracy и F1 0.8157 используют binary/3-class постановки, поэтому с нашей 5-class macro-F1 напрямую не сравниваются.

**Почему датасет подходит.** KazSAnDRA содержит 180 064 отзыва из четырёх доменов, официальные train/valid/test splits (140 126 / 17 516 / 17 516), лицензию CC-BY-4.0 и около 30 цитирований. Для него есть published previous art именно по 5-class задаче, что позволяет сравнивать результат с published SotA на этой задаче. Данные открытые, splits фиксированные, а сильный дисбаланс делает задачу содержательной и позволяет честно сравнивать модели по macro-F1, а не только по accuracy.

**Анализ данных.** EDA по официальным SC-файлам: train/valid/test = 140 126 / 17 516 / 17 516, всего 175 158; полный корпус 180 064 (разница — удалённые авторами дубликаты). В test rating 5 (class_id 4) — 72.29%. По всему SC-корпусу (175 158 строк) rating 2 (class_id 1) — 4 900 / 175 158 = 2.80%, rating 3 (class_id 2) — 7 197 / 175 158 = 4.11%; по полному корпусу (180 064 строки) rating 2 — 4 929 / 180 064 = 2.74%, rating 3 — 7 262 / 180 064 = 4.03%. Доли приведены с явными знаменателями. Поэтому macro-F1 и class weights обоснованы, а самый редкий класс — rating 2, не class_id 2. Средняя длина — 8.7 слова, p99 ≈ 50–53 слова; по фактическим subword-токенам на test max_len=128 покрывает 99.63% XLM-R, 99.86% Kaz-RoBERTa и 99.83% KazBERT (усечение 0.37% / 0.14% / 0.17%), поэтому провал XLM-R 192 не объясняется длинами; полные статистики — в `docs/tokenization_stats.json`. 98% текстов с кириллицей, ~4% смешанных кириллица+латынь; домены appstore/market/mapping/bookstore, у market доля класса 5 — 82.9%. Найдены дубликаты: 2 833 группы одинаковых текстов, 1 112 групп пересекаются между split’ами; в test 662 строки имеют текст из train/valid, 139 строк — дубликаты внутри test, у 68 групп конфликт меток. Это потенциальная утечка/шум; dedup-аудит — это robustness analysis, а не доказательство отсутствия утечки: отфильтрованное подмножество имеет другое распределение сложности, поэтому baseline пересчитывается на тех же строках. На cross-split-only подмножестве all6 даёт 0.42392, base — 0.40811; на strict-подмножестве all6 — 0.42431, base — 0.40808. В 9.4% test-текстов встречаются цифры/звёзды/числовые слова; явные оценки вроде «5 жұлдыз» надо выносить в limitations и проверять отдельно.

**Подход.** Основная модель — XLM-R-base с class weights, 5 эпохами, AMP и early best epoch по valid macro-F1. Дополнительно обучены два seed-варианта XLM-R-base, mBERT, XLM-R без class weights и mDeBERTa-v3-base с CE + class weights. Финальный ансамбль усредняет softmax-вероятности шести моделей; bias для классов подбирается только на valid, test используется один раз. Для устойчивости считаем bootstrap 95% CI. Focal loss и XLM-R-large пробовали отдельно: XLM-R-large коллапсировал в majority-класс 4 (macro-F1 0.1678), а mDeBERTa с focal + class weights перекорректировался в minority (macro-F1 ≈0.19, accuracy ниже majority); оба варианта в финал не вошли.

**Результаты и иерархия.** Основной консервативный результат — validation-selected best-by-valid ensemble: test macro-F1 **0.41250**, raw **0.39668**. Дополнительный frozen Phase 1 результат — all6 ensemble: test macro-F1 **0.41630**, 95% bootstrap CI **[0.40608, 0.42649]** (n=10,000), accuracy 0.73807, weighted-F1 0.74628. Для сравнения: base v7 — 0.40191, mDeBERTa-v3-base CE — 0.40416, published SotA — 0.39. При одинаковой validation-only калибровке primary ансамбль выше XLM-R-base Phase 1 на **+0.01059** (paired CI [0.00285, 0.01859]), но выше official XLM-R reproduction только на **+0.00260** (paired CI [-0.00776, 0.01295], включает ноль). Поэтому преимущество над воспроизведённым XLM-R статистически не доказано. Лучший Phase 2 exploratory ensemble — all6 + sqrt + MLM + official XLM-R: **0.42177**, paired CI против all6 [-0.00124, 0.01242], включает ноль. Все результаты выше 0.39; главным остаётся 0.41250, all6 — additional, 0.42177 — exploratory.

**Аудит.** Использован официальный test split ровно на 17 516 объектов; метка — 5 классов, macro-F1. Bias настраивался только на valid. Состав all6 сравнивался после просмотра test в предыдущих экспериментах, поэтому all6 — additional all-model sensitivity, а primary validation-selected кандидат — best-by-valid 0.41250. Test не использовался для подбора bias. Сырой all6 (без bias) даёт **0.40347**, то есть выше 0.39 и без калибровки; tuned — 0.41630. Bootstrap CI по предсказаниям (n=10,000): [0.40608, 0.42649]; group bootstrap по нормализованным текстам (n=10,000): [0.40626, 0.42624]. Dedup-аудит: cross-split-only вариант (удалены test-строки, нормализованный текст которых встречается в train/valid) — all6 **0.42392**, base **0.40811** на 16 854 строках; strict-вариант (cross-split плюс удаление повторов внутри test по первому вхождению) — all6 **0.42431**, base **0.40808** на 16 829 строках. То есть дубликаты результат не завышают, но dedup нельзя напрямую сравнивать с 0.39 без baseline на том же подмножестве. По доменам all6: appstore 0.41418, market 0.45148, mapping 0.41869, bookstore 0.30188 (500 строк). Отдельно зафиксированы 2 833 группы дубликатов с разными метками и 9.4% test-текстов с возможными упоминаниями оценки; это ограничения benchmark и label noise, их нужно явно указать в отчёте. Риск выбора all6 после просмотра test признаём: primary — best-by-valid 0.41250, all6 0.41630 — all-model sensitivity, 0.42177 — Phase 2 exploratory.

**Сводка выбора и dedup.**

| Результат | Test macro-F1 | Статус |
|---|---:|---|
| base, tuned | 0.40191 | базовый конкурент |
| best-by-valid | 0.41250 | primary conservative; выбран по validation |
| all6, tuned | 0.41630 | additional all-model sensitivity; история состава включает просмотр test |
| weighted Phase 2, tuned | 0.42043 | exploratory; paired CI vs all6 включает ноль |
| all6 + sqrt + MLM + XLM-R, tuned | 0.42177 | best exploratory point estimate; paired CI vs all6 включает ноль |
| all6, raw | 0.40347 | без bias-калибровки |

| Dedup view | Rows | all6 | base |
|---|---:|---:|---:|
| official test | 17,516 | 0.41630 | 0.40191 |
| cross-split only | 16,854 | 0.42392 | 0.40811 |
| strict (cross + within) | 16,829 | 0.42431 | 0.40808 |

Dedup-результаты — robustness views, а не замена official test. Bookstore в domain-анализе содержит 500 test rows, поэтому 0.30188 для all6 следует читать как high-variance estimate, а не как устойчивую оценку домена.

| Домен | Test rows | all6 macro-F1 |
|---|---:|---:|
| Appstore | 13,257 | 0.41418 |
| Market | 2,910 | 0.45148 |
| Mapping | 849 | 0.41869 |
| Bookstore | 500 | 0.30188 |

**Phase 2: казах-специфичные модели и ordinal.** После заморозки Phase 1 обучены четыре Phase 2 модели. Официальное воспроизведение XLM-R по рецепту статьи (16 эпох, без class weights) дало test raw 0.39461 / tuned 0.40991, то есть подтверждает published baseline около 0.39. Kaz-RoBERTa conversational: raw 0.37944 / tuned 0.39782; KazBERT: raw 0.37081 / tuned 0.38507; Независимый cumulative-threshold BCE baseline с четырьмя выходами (не формальный CORN): native threshold-count decode 0.39195, без значимого улучшения. MLM 3 epochs + XLM-R: valid 0.41702 / test raw 0.39307 / tuned 0.40997; sqrt class weights: valid 0.41392 / test raw 0.40704 / tuned 0.40510. Лучший расширенный ансамбль — all6 + sqrt + MLM + official XLM-R: valid 0.42796, test raw 0.41274, test tuned **0.42177**, 95% CI [0.41129, 0.43231]. Однако paired bootstrap против all6 даёт +0.00547 с 95% CI [-0.00124, 0.01242], то есть прирост статистически не значим. Weighted Phase 2 даёт 0.42043 (paired CI [-0.00334, 0.01183]), all6 + KazBERT — 0.41903, all6 + official XLM-R — 0.41894; all6 + все Phase 2 модели имеет лучший valid (0.42949), но test 0.41534. Поэтому **основной консервативный результат — best-by-valid 0.41250**, additional all6 — 0.41630, а 0.42177 — лучший exploratory point estimate, не подтверждённый SotA. Phase 2 артефакты: `results/metrics/new_models_ensemble.json`, `results/logits/`, `scripts/evaluate_new_ensemble.py`.

**Error analysis.** Primary best-by-valid делает 4 517 ошибок из 17 516 (25.79%, accuracy 74.21%). Per-class F1: 1★ 0.5805, 2★ 0.1635, 3★ 0.1878, 4★ 0.2520, 5★ 0.8786. По доменам macro-F1/error rate: Appstore 0.4108/27.16%, Market 0.4222/20.07%, Mapping 0.4237/21.20%, Bookstore 0.3239/30.40%. Явные rating hints: 10.19% error на 157 строках против 25.93% без hints. 662 cross-split duplicate test-строки — 66.77% против 24.18% на остальных 16 854. Частые пары: 1→5 (650), 5→4 (596), 4→5 (587), 1→2 (372), 5→1 (360). Только агрегаты, без raw text: `results/metrics/error_analysis_primary.json`; скрипт `scripts/error_analysis.py`.

**Где код.** Репозиторий `kazsandra-research`: `scripts/download_data.py` скачивает официальные SC-сплиты, `results/metrics/data_integrity.json`, `results/metrics/audit_current.json` и `results/metrics/final_phase1.json` фиксируют проверки данных и замороженные метрики, `results/metrics/phase2_ensemble.json` — Phase 2. Данные и веса моделей не коммитятся; для воспроизведения достаточно скачать KazSAnDRA скриптом и запустить `scripts/audit_current.py`, `scripts/evaluate_final.py` и `scripts/evaluate_phase2.py`.

**Статус.** Phase 1 (аудит и воспроизводимая база) зафиксирован. Phase 2 (казах-специфичные модели, threshold-BCE baseline, MLM/sqrt и расширенный ансамбль) завершён: значимого улучшения над all6 нет, 0.42177 — exploratory point estimate. Phase 3 — выбор primary-кандидата, error analysis и подготовка отчёта — завершён; `report/main.tex` следует структуре разделов курса и собирается через XeLaTeX, готовый PDF лежит в `report/KazSAnDRA_report.pdf`.
