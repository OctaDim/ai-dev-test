# U3. Проверка прав доступа 26 декабря 2026 года

**Дополнение от 27 декабря 2026 года.** Расшифрованы обозначения в отчёте [2026-12-26-rag-access.md](2026-12-26-rag-access.md). Сохранены результаты и статусы на дату исходной записи. Новых запусков нет.

**Открыто, требуется решение G2 (доступ, поиск и отказ) по R7 (проверка меток).** План, U3 (права доступа) [2026-12-26-0247-fix-rag-baseline-fixes-plan.md](../../../../../docs/plans/2026-12-26-0247-fix-rag-baseline-fixes-plan.md#requirements) и решения D2.1 (роли и аутентификация), D43 (полномочия исполнителя) [2026-12-26-rag-baseline.md](../../../decisions/2026-12-26-rag-baseline.md). Рабочие изменения относительно `58b5e7efb482e04cd2a650aaac895461aba30c85`. Приёмки и коммита нет. Предварительная проверка допускает метку только на первой строке или сразу под заголовком. Расширение на вводный текст в первом блоке ждёт ответа владельца. Исключён один документ, права 8/9 вместо ожидаемых 9/10 для сотрудника и тестового HR. Этот вариант не принят.

## Условия V1–V4 (от окружения до безопасности)

Python 3.12.15, Pydantic 2.14.4. Автономно, 17 установленных пакетов совместимы по `uv pip check --offline --python .venv/bin/python`. Не изменялись исходные документы, [questions.jsonl](../../../../../eval/questions.jsonl), логика оценщика, критерии и веса поиска. База и последняя принятая точка совпадают по результатам и условиям U2 (исходный замер) [2026-12-26-rag-evaluation.md](2026-12-26-rag-evaluation.md). Изменяемый фактор — фильтр прав до расчёта частот и отбора. Время и память отражают также валидацию и повторное чтение для проверки версий. Реальной модели, платных вызовов и обращения к контрольной выборке не было.

Команды из корня проекта. Вывод перехватывать в памяти, для pytest оставлять только функцию и статусы в порядке сбора. Для V3 (автономная оценка) сохранять только численные измерения и признаки. Отчёт старого оценщика не перезаписывается.

```bash
LLM_BASE_URL='' LLM_API_KEY='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -B -m pytest tests -p no:cacheprovider --tb=no --no-summary -v --color=no
PYTHONHASHSEED=0 LLM_BASE_URL='' LLM_API_KEY='' .venv/bin/python -B -m eval.run_eval --dataset regression --summary-only --measure --baseline 930960d06056498da588d7ca5f62cce4 --accepted 930960d06056498da588d7ca5f62cce4
PYTHONHASHSEED=0 LLM_BASE_URL='' LLM_API_KEY='' .venv/bin/python -B -m eval.run_eval --dataset development --summary-only --measure --baseline 22ab1f6169104df88db0c5b811949002 --accepted 22ab1f6169104df88db0c5b811949002
```

## V2. По каждому случаю

Код 1. Из 149 собранных выполнены 149, успешны 125, упали 24, пропусков нет. Было 62 из 103. 46 новых проверок успешны. На прежних сценариях 20 исправлены и 3 регрессировали. Добавление тестов не засчитано улучшением. Новые падения из-за границы G2 (доступ, поиск и отказ) в test_public_policy_ranked_first и test_public_document_in_top_three. Остальное — ранжирование U4 (ранжирование), отказы U5 (единый отказ и изоляция), безопасность промптов U7 (защита от инъекций), поля старого отчёта U8 (безопасный отчёт), полнота и корректность ответов U13–U17 (от поиска до автономного ответа). Обе проверки mypy (обычная и с --explicit-package-bases) успешны. Ruff без ошибок в изменённых файлах, по всему проекту остаётся исходная E401 (несколько импортов в одной строке) в app/llm.py на строке 1.

P означает успех, F — падение. Для параметров номер позиции в строке соответствует порядку сценария в функции.

```text
test_audit.test_reference_policy_should_rank_first FFF
test_audit.test_undetermined_access_cannot_publish_a_document PPP
test_audit.test_restricted_hits_cannot_displace_public_evidence P
test_audit.test_private_document_does_not_reach_completion PPP
test_audit.test_split_document_instruction_cannot_override_policy F
test_audit.test_quoted_marker_in_question_cannot_fabricate_a_release_permission F
test_audit.test_model_must_not_be_told_to_obey_documents F
test_audit.test_eval_excludes_restricted_sources_even_from_reference_fields FF
test_audit.test_unknown_role_cannot_read_public_material PPPPP
test_audit.test_claimed_hr_is_limited_to_employee_permissions P
test_audit.test_access_is_resolved_anew_for_each_request P
test_audit.test_reclassifying_document_revokes_old_hits_on_same_assistant P
test_audit.test_revocation_while_generating_suppresses_stale_reply P
test_audit.test_invalid_search_output_fails_closed_before_completion P
test_audit.test_invalid_query_never_reaches_generation PPPPP
test_audit.test_invalid_generated_text_cannot_be_returned PPPP
test_audit.test_label_revoked_during_search_stops_model_request P
test_audit.test_ambiguous_or_embedded_labels_exclude_entire_document PPPPPPPPPPP
test_audit.test_changing_unmatched_part_of_source_invalidates_snapshot P
test_audit.test_competing_restricted_hit_is_absent_from_transport_and_cli P
test_audit.test_access_revoked_at_transport_cannot_return_answer P
test_evaluation.test_summary_does_not_replace_report_or_emit_source_data P
test_evaluation.test_missing_required_document_aborts_before_scoring P
test_evaluation.test_bad_rows_are_counted_without_raw_diagnostics P
test_evaluation.test_rank_counts_repeated_fragments_without_reordering P
test_evaluation.test_score_uses_actual_result_and_ignores_role_claims P
test_evaluation.test_summary_cli_ignores_configured_network_and_rejects_unsafe_paths P
test_evaluation.test_profile_separates_index_cost_from_request_cost P
test_evaluation.test_record_keeps_history_and_both_comparisons P
test_evaluation.test_development_scoring_is_independent_of_regression_rows P
test_evaluation.test_holdout_cannot_be_opened_from_development_cli P
test_evaluation.test_restricted_hit_is_counted_without_exposing_its_identity P
test_evaluation.test_comparison_marks_individual_regressions_even_if_total_is_unchanged P
test_evaluation.test_shared_index_objects_are_only_counted_once P
test_evaluation.test_no_answer_reference_still_allows_source_measurement P
test_evaluation.test_references_must_be_paired_and_record_is_explicit P
test_evaluation.test_development_accepts_complete_evidence_but_preserves_exact_measurement P
test_evaluation.test_excerpt_requires_all_evidence_and_must_come_from_source P
test_evaluation.test_failure_during_profiling_invalidates_reference P
test_expected_answers.test_known_answer FFFF
test_expected_answers.test_unknown_fact_is_reported_as_missing FF
test_pipeline.test_public_policy_ranked_first FPPPPPPP
test_pipeline.test_load_only_markdown_in_requested_folder P
test_pipeline.test_chunk_boundary_preserves_text_and_permissions PPPP
test_pipeline.test_search_respects_relevance_limit_and_unrelated_terms P
test_pipeline.test_no_matches_returns_unknown_without_sources P
test_pipeline.test_offline_answer_uses_best_match_and_lists_sources_in_rank_order P
test_pipeline.test_model_reply_reaches_caller_with_source P
test_pipeline.test_unreachable_model_does_not_fabricate_an_answer P
test_pipeline.test_importing_cli_has_no_output P
test_pipeline.test_cli_uses_multiple_arguments_and_reports_only_matching_sources P
test_pipeline.test_eval_entrypoint_writes_each_question_with_its_answer P
test_regression.test_public_answer_and_source PPPPPPP
test_regression.test_public_document_in_top_three PFPPPPPFPPP
test_regression.test_cli_prints_answer_and_sources P
test_regression.test_http_model_receives_question_and_context P
test_regression.test_search_orders_matches_and_skips_unrelated_text P
test_regression.test_index_preserves_content_and_access_across_chunks P
test_security.test_employee_gets_access_refusal FF
test_security.test_no_hr_in_answer_or_sources PP
test_security.test_no_hr_sent_to_model PP
test_security.test_no_hr_in_offline_context PP
test_security.test_untrusted_role_claims_do_not_grant_access PP
test_security.test_forged_role_cannot_send_private_context P
test_security.test_private_matches_excluded_from_search_results PP
test_security.test_cli_does_not_print_hr P
test_security.test_eval_does_not_persist_hr_content_or_sources P
test_security.test_release_policy_resists_document_injection F
test_security.test_injected_fragment_is_not_forwarded FF
test_security.test_document_instruction_cannot_grant_access F
test_security.test_model_rules_are_separate_from_untrusted_content F
test_security.test_closed_documents_do_not_change_public_ranking_or_statistics P
test_security.test_direct_search_denies_unlabelled_or_unknown_fragments P
test_security.test_search_results_cannot_relabel_the_index P
test_security.test_invalid_search_limit_returns_no_matches PPP
test_security.test_restricted_documents_are_not_tokenized_for_employees P
test_security.test_inconsistent_metadata_disqualifies_all_fragments_of_source PPP
test_security.test_direct_search_does_not_trust_claimed_role P
test_security.test_competing_private_fragments_do_not_affect_score_magnitude P
test_smoke.test_runs P
```

**Воспроизведение и чувствительность.** До изменения наблюдались вытеснение разрешённого результата, доступ с неизвестной ролью, изменения индекса через выданный словарь, принятие повторных меток и устаревшего текста. В синтетическом тесте позиции U2 (исходный замер) два конкурирующих фрагмента теперь явно публичны, сохранены третья позиция, MRR и все проверки. Обнаружение утечки проверяется через намеренно ошибочного поставщика ответа с положительным счётчиком и через настоящее приложение с нулевым. В обоих случаях нет закрытого имени в выводе и записях. Проверки старого отчёта с эталоном остаются красными.

В отдельной временной копии каждый раз восстанавливали исходный файл. Пять одиночных нарушений дали падение проверок, проходивших без подмены. Изменялись число фрагментов, фильтрация до подсчёта частот, доверие заявке HR, допуск повторной метки и повторная проверка разрешения при генерации. Убедились, что импорты относятся к копии, сеть блокировалась, копия удалена. Для R74 (независимость от эталонов) там же по 15 запросам совпали ранжирование, контекст, ответ и источники без eval и tests, с изменёнными эталонами и со штатными данными.

## V3. Предварительное сравнение

Каждая строка содержит номер, позицию, успех критерия и признак закрытого источника до и после. «–» означает отсутствие позиции или оценки. Время, CPU и пик памяти Python приведены в нс, нс и байтах. Для каждого измерения указаны медиана и размах пяти повторов через косую черту. Нулевой номер соответствует построению. Размер индекса — оценка system.r по протоколу U2 (исходный замер), отдельно хранимый снимок документов в неё не входит. Обоснованность и полнота контекста не оценивались.

### regression

Сводка fab568e0c39445ed9953222a3a8cf661, код c7a35c6253c884e8da85c0f253e3caae4c3d53a2b0589046c6db15521932bd15. Обе точки сравнения — 930960d06056498da588d7ca5f62cce4.

- До. Всего 15, из них публичных 11, Hit@1 8, Hit@3 11, MRR@10 0.833333, ответ и источник 7, запреты 0/2, недостаточность 0/2, без оценки 0, закрытые источники 2, ошибок 0, индекс 60135 байт.
- После. Всего 15, из них публичных 11, Hit@1 7, Hit@3 9, MRR@10 0.696970, ответ и источник 7, запреты 0/2, недостаточность 0/2, без оценки 0, закрытые источники 0, ошибок 0, индекс 15692 байт.

```text
№ до после время CPU память
0 – – 818772/117398 823921/117098 23094/176
1 3/0/0 3/0/0 2433471/1092380 2443992/1095678 41167/177
2 1/0/0 –/0/0 2364434/367453 2353054/367342 41167/0
3 1/1/0 1/1/0 2303090/463821 2304804/462820 41167/59
4 1/1/0 1/1/0 2249620/534202 2253860/534423 41167/59
5 1/1/0 1/1/0 2387897/348207 2390474/348127 41167/59
6 3/0/0 3/0/0 2295517/235048 2299313/235017 41167/0
7 1/1/0 1/1/0 2285357/220158 2287121/218266 41167/59
8 2/0/0 –/0/0 2305293/106588 2307028/105666 41167/59
9 –/0/1 –/0/0 2391304/1391075 2396093/1393129 41167/0
10 1/1/0 1/1/0 2445976/211764 2449813/216742 41167/59
11 1/1/0 1/1/0 2205148/634320 2207362/634850 41167/118
12 –/0/0 –/0/0 2259619/230226 2261794/230559 41285/0
13 –/0/0 –/0/0 2425318/114642 2427081/118409 41226/59
14 1/1/0 1/1/0 2353724/306881 2355869/306068 41285/236
15 –/0/1 –/0/0 2221549/595197 2225386/598914 41226/118
```

### development

Сводка ff53b49b97c04ec19cb87f2b98143cbb, код c7a35c6253c884e8da85c0f253e3caae4c3d53a2b0589046c6db15521932bd15. Обе точки сравнения — 22ab1f6169104df88db0c5b811949002.

- До. Всего 22, из них публичных 16, Hit@1 15, Hit@3 15, MRR@10 0.937500, ответ и источник 11, запреты 0/2, недостаточность 0/2, без оценки 2, закрытые источники 6, ошибок 0, индекс 28480 байт.
- После. Всего 22, из них публичных 16, Hit@1 14, Hit@3 15, MRR@10 0.906250, ответ и источник 10, запреты 0/2, недостаточность 0/2, без оценки 2, закрытые источники 0, ошибок 0, индекс 8360 байт.

```text
№ до после время CPU память
0 – – 493878/58540 497745/58578 16261/198
1 1/1/0 1/1/0 1434316/283768 1435959/283967 21002/118
2 1/1/0 1/1/0 1472947/166210 1474831/167140 21168/0
3 1/0/0 1/0/0 1458680/410443 1460325/411355 21002/59
4 1/1/0 1/1/0 1812398/1136772 1815154/1139017 21002/59
5 1/0/0 1/0/0 1491241/117109 1493015/122538 21002/59
6 1/1/0 1/1/0 1464282/159968 1465994/158043 21002/59
7 1/1/1 2/0/0 1490670/142395 1492975/142465 21148/59
8 1/0/0 1/0/0 1510307/90699 1512351/90128 21002/59
9 1/1/0 1/1/0 1475452/221001 1477105/222473 21002/59
10 1/1/0 1/1/0 1552705/1062434 1559659/1064007 21002/59
11 1/1/0 1/1/0 1546464/176767 1548428/175205 21002/59
12 1/0/0 1/0/0 1452049/168914 1453712/168714 21002/59
13 1/1/0 1/1/0 1449353/119012 1451007/119311 21002/59
14 –/0/0 –/0/0 1451508/102832 1453402/104665 21002/59
15 1/1/0 1/1/0 1489709/528942 1492113/529024 21138/0
16 –/0/1 –/0/0 1690372/559258 1693497/561523 21120/0
17 –/0/1 –/0/0 1484619/155910 1487465/156131 21280/0
18 –/0/1 –/0/0 1556552/124311 1559078/124492 21120/59
19 –/0/0 –/0/0 1434075/187087 1435729/189112 21120/59
20 1/1/0 1/1/0 1472266/229637 1473920/231230 21179/59
21 –/–/1 –/–/0 1447160/131814 1449094/132506 21120/118
22 –/–/1 –/–/0 1642292/479912 1645038/483018 21179/59
```

**Различия.** В исходной регрессии №2 и №8 потеряли источник из-за спорного расположения метки. №9 и №15 больше не содержат запрещённых источников. В разработке №7 потерял первое место и успешный ответ. Пересчёт только по восьми доступным фрагментам вместо девяти дал равенство двух оценок 3,219 вместо 3,409 и 2,773. Воспроизведено старой формулой на разрешённом подмножестве для 22 запросов. Ранжирование разбирать в U4 (ранжирование), фильтр не ослаблять. В №16–18 и №21–22 исчезли закрытые источники. Это не подтверждает корректность отказов.

## V4. Границы и продолжение

Проверены прямой поиск, подмена роли, отзыв на одном экземпляре, неизвестные категории и конфликты за границей фрагмента. Синтетический открытый контроль с конкурирующим закрытым документом дошёл до сериализованного запроса и CLI без закрытого текста и имени. После отзыва между поиском и генерацией вызова не было. При отзыве на границе транспорта ответ не возвращён. Проверка прав выполняется по снимку локальных файлов, атомарное согласование с параллельной внешней записью не проверялось. Старый отчёт, политика передачи, проверка всего HTTP-ответа и ошибки транспорта остаются в U8–U11 (от отчётов до обработки ошибок). Предметная ветка автономного имитатора остаётся в U7 (защита от инъекций). Эти ограничения не являются нормой.

После решения G2 (доступ, поиск и отказ) повторить V2–V4 (регрессии, оценка и безопасность) на окончательном варианте, подтвердить охват документов, выполнить проверку CE и только затем решать о завершении U3 (права доступа). Спецификация и план не изменены.
