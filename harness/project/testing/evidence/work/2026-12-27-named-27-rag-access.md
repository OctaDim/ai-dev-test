# Проверка доступа и переноса Markdown 27 декабря 2026 года

**Дополнение от 27 декабря 2026 года.** Расшифрованы обозначения в отчёте [2026-12-27-rag-access.md](2026-12-27-rag-access.md). Сохранены результаты и статусы на дату исходной записи. Новых запусков нет.

[2026-12-26-0247-fix-rag-baseline-fixes-plan.md](../../../../../docs/plans/2026-12-26-0247-fix-rag-baseline-fixes-plan.md#implementation-units) · [2026-12-26-rag-baseline.md](../../../decisions/2026-12-26-rag-baseline.md) · [2026-12-26-rag-evaluation.md](2026-12-26-rag-evaluation.md) · [2026-12-26-rag-access.md](2026-12-26-rag-access.md).

Прежний вопрос G2 (доступ, поиск и отказ) снят явным решением владельца. Утверждённая спецификация R1–R78 (полная спецификация RAG) сохранена. Проверен коммит d4d3a22d6944f1a94a718051c549b16f79109aa0 относительно 58b5e7efb482e04cd2a650aaac895461aba30c85. Версии приложения, данных и оценщика, все сводки, полные исходы по номерам, отличия и сырые серии измерений без содержимого документов сохранены в [2026-12-27-rag-access-measurements.json](2026-12-27-rag-access-measurements.json). Это отдельный журнал смены представления корпуса. Стандартный журнал отвергает несовместимые отпечатки. Его ограничения не ослаблялись. Служебные поля factor, purpose, status и differences добавлены при составлении отчёта.

## Воспроизведение V1–V3 (окружение, регрессии и оценка)

Python 3.12.15, Pydantic 2.14.4. В рабочей среде 17 совместимых пакетов по uv pip check. Установка ручная, зависимости не изменены. Без сети, модели и платы. Каждый вариант запускался в новой изолированной копии с пустыми переменными LLM_BASE_URL и LLM_API_KEY, PYTHONHASHSEED=0, блокировкой операций socket и перехватом вывода. Использовать команду `.venv/bin/python -B -m eval.run_eval --summary-only --measure --dataset regression`, для разработки заменить regression на development. Вывод не содержит текста вопросов. Оба варианта первоначального замера побайтно сверены по условиям и по исходам с сохранённой оценкой. Измерения времени зависят от среды.

- initial — пакет app из 3d01dda, оценщик и тестовые функции из 58b5e7e. accepted — все три пакета из 58b5e7e. В обеих копиях исходные данные. Наборы регрессии и разработки по 15 и 22 вопроса не смешивались.
- filter — из текущей версии. В изолированной копии перед прежним неизменным текстом поставить отдельный блок с тем же проверенным разрешением. Старый текст сохраняется в индексе только как контроль эксперимента. Запрос, алгоритм и лимит неизменны. Смена чтения разрешения в оценщике не затрагивает формулу и эталоны.
- migration — удалить только прежнюю строку метки, сохранив её назначение в YAML. format — последовательно оформить только рабочий корпус, как описано в [NOTES.md](../../../../../NOTES.md). Документы разработки адаптированы только по формату метаданных. По каждому шагу один фактор, кроме общего влияния валидации и обновления снимка на затраты фильтра. Смена версии представления зафиксирована явно. Данные независимого контроля не использовались.
- Восстановление и повтор подготовки — из data/.rag-migration/original и dev-original, инструкции в NOTES.md. Для контроля фильтра доступны локальные control и dev-control. Конечные результаты сверены с рабочим запуском. Старое приложение и старый экспорт использовать только изолированно.

## Результаты

Hit и ответ с источником считаются по 11 и 16 публичным вопросам соответственно. Для каждого шага время, процессор и пик выделений Python — медиана индивидуальных медиан по пяти повторам. Индекс — оценка Python для system.r по принятому протоколу. Внешний снимок текстов для проверки версии в эту оценку не входит. Нет оценки полноты фрагментов, обоснованности, RSS или устойчивости за пределами этих двух наборов.

| Набор | Вариант | Hit@1 | Hit@3 | MRR@10 | Ответ и источник | Закрытые источники | Время, нс | CPU, нс | Пик, Б | Индекс, Б |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| regression | initial | 8 | 11 | 0.833333 | 7 | 2 | 12514 | 13465 | 4074 | 60135 |
| regression | accepted | 8 | 11 | 0.833333 | 7 | 2 | 11792 | 13405 | 4074 | 60135 |
| regression | filter | 8 | 11 | 0.833333 | 7 | 0 | 1099784 | 1101989 | 44791 | 17530 |
| regression | migration | 8 | 11 | 0.833333 | 6 | 0 | 1099694 | 1103441 | 43779 | 16618 |
| regression | format | 8 | 11 | 0.833333 | 6 | 0 | 1206171 | 1208196 | 43670 | 16840 |
| development | initial | 15 | 15 | 0.9375 | 11 | 6 | 12343 | 13530 | 2624 | 28480 |
| development | accepted | 15 | 15 | 0.9375 | 11 | 6 | 8791 | 9773 | 2624 | 28480 |
| development | filter | 14 | 15 | 0.90625 | 10 | 0 | 622206 | 624120 | 21064 | 8360 |
| development | migration | 14 | 15 | 0.90625 | 11 | 0 | 628147 | 629931 | 20217 | 8051 |

**Разбор.** В регрессии после фильтрации №9 и №15 перестали выдавать закрытый источник. При переносе №14 сохранил первую позицию, но единственное совпадение сместилось со второго фрагмента к первому. Выдержка теперь обрывается до необходимых сведений. Это регрессия ответа, не устранена. Исправлять по плану разбиения и полноты ответа без специального условия. В разработке №7 потерял первое место из-за равенства весов после удаления недоступного фрагмента из статистики. №5 улучшился после переноса. №16–18 и №21–22 больше не показывают закрытые источники. Правильных отказов каждого вида по-прежнему 0/2 в обоих наборах. Оформление на регрессии измеримого выигрыша по качеству не дало. Доступ важнее прежних баллов. Дополнительные чтения всех документов и повторная валидация замедлили обработку. Измерения не подтверждают масштабируемость.

## Целостность и безопасность V4 (безопасность и контракты)

- На проверенном входе сохранились все десять имён, уровни и файловые права. При переносе остальной текст совпал побайтно. После оформления совпали слова с пунктуацией в исходном порядке при нормализации пробелов и удалении только новых префиксов разметки, последовательности чисел и каждая строка таблицы. Добавлено четыре подзаголовка из существующих подписей и три маркера списка. Пропущенные сведения не восстанавливались по догадке.
- Две реальные замены каталогов выполнены через атомарный обмен в локальной файловой системе после сверки с сохранёнными копиями. Проверены повторное построение обеих стадий, откат на временной копии, конфликт перед проверкой и после подготовки, сохранность более поздней записи и остальных файлов. На время переноса требуются отсутствие сторонних писателей и проверенная локальная копия. Резервные копии и файлы базы не входят в Git.
- Запрос сотрудника, тестового HR и снова сотрудника на одном экземпляре даёт область видимости 9, 10 и 9 документов. Неизвестная роль исключена. Проверены доступ до статистики, ложные метки в теле, ревокация до генерации и на HTTP-границе, ответ и источники, CLI и автономный оценщик. Нет проверки реальной внешней модели. Редактор файла способен изменить разрешение.
- Изолированно 15 запросов дали одинаковые выдачи, контексты и ответы с исходными, подменёнными и отсутствующими эталонами. Пять отдельных мутаций числа фрагментов, фильтрации, доверия заявленной роли, проверки дубликатов и отзыва во время генерации обнаружены. В рабочем режиме CLI совпал с Python, синтетический пример из инструкции работает. Сырые результаты старого экспорта, инструкции из текста и готовый предметный ответ имитатора остаются рисками последующих этапов.

## Проверки и ограничения

В исходном состоянии проходили 62 из 103 проверок, теперь 163 из 185. Из старых исправлено 20 падений, одна новая регрессия и 21 прежнее падение. Новые проверки считаются отдельно. Сценарии смещения фрагментов, утечек оценщика и инъекций сохранены. До заключительной проверки замечания ревью вариант после переноса и окончательное оформление дали одинаковую сводку 160/182. Затем добавлены три проверки обработки сбоя чтения. В ревью обнаружено молчаливое продолжение генерации при недоступном документе. Проверки до исправления воспроизвели два таких вызова и успешный выход CLI с неполной выдачей. После исправления загрузчик останавливает запрос при сбое чтения или декодирования. Список источников и текст не печатаются. После восстановления читаемости тот же экземпляр обслуживает запрос. Для неверной метки сохраняется исключение только соответствующего документа. Перечень ниже по функции и порядковому номеру внутри неё. P — успех, F — падение.

`LLM_BASE_URL='' LLM_API_KEY='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -B -m pytest tests -p no:cacheprovider --tb=no --no-summary -v --color=no`. Собраны и выполнены все 185, код 1. Использовать перехват в памяти и выводить только безопасные идентификаторы. Остаются ранжирование, ответы, отказы, инъекции и прежний экспорт. Ruff на изменённых файлах чист, в полном запуске остаётся E401 (несколько импортов в одной строке) в app/llm.py. Mypy прошёл.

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
test_audit.test_invalid_front_matter_never_grants_access PPPPPPPPPPPPPPPP
test_audit.test_front_matter_must_start_at_first_byte PPPP
test_audit.test_only_first_header_controls_access P
test_audit.test_metadata_is_not_searchable_or_forwarded P
test_audit.test_read_failure_stops_refresh_without_partial_or_cached_reply PP
test_audit.test_cli_hides_read_error_and_exits_without_answer P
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
test_evaluation.test_exposure_check_ignores_permission_examples_in_body P
test_expected_answers.test_known_answer FFFF
test_expected_answers.test_unknown_fact_is_reported_as_missing FF
test_migration.test_prepare_keeps_body_names_and_permissions PP
test_migration.test_invalid_legacy_file_cancels_whole_batch PPPPP
test_migration.test_structure_keeps_table_rows_limits_and_grouping P
test_migration.test_no_title_or_facts_are_invented P
test_migration.test_mixed_line_endings_survive_access_move P
test_pipeline.test_public_policy_ranked_first PPPPPPPP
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
test_regression.test_public_answer_and_source PPPPPPF
test_regression.test_public_document_in_top_three PPPPPPPPPPP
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

## Завершение проверки

Локальный коммит d4d3a22d6944f1a94a718051c549b16f79109aa0 в octadim/rag-baseline-fixes. Состав 22 файлов, дерево 2fdb2ee8224598828a7d832ad5f6e93e0a896125. Продуктовый контракт побайтно сохранён. Локальные данные, копии и результаты экспериментов в Git не добавлены. Внешней публикации не было.

Ревью CE mode:agent 20261227-000729-c910ee68 получило статус complete. Девять локальных проверяющих, без передачи проекта внешней модели. После разрешённого владельцем возобновления подтверждено единственное замечание №1 (P2 (приоритет замечания ревью), загрузка неполного корпуса). На проверенном снимке воспроизведено до исправления. Изменения загрузчика, CLI и проверок после снимка просмотрены отдельно. Три направленных проверки, полный запуск и реальный процесс CLI на синтетическом файле с недопустимым байтом подтвердили устранение. Процесс вернул код 1 и только общее сообщение. Проверены также отказы записи и переименования при подготовке копий. Оригиналы целы, временных результатов нет.

R4–R10 (контроль доступа) и AE1–AE2 (доступ и метки) проверены на ролях, кандидате с закрытыми конкурентами и отзыве. По R32 (проверка входных данных) проверены затронутые контракты. По R48 (сохранение защиты), R73–R74 (универсальность и изоляция эталонов) и R78 (проверка отсутствия подгонки) проверены границы доступа, отсутствие зависимости от эталонов и предметных условий в добавленном коде. Устаревший имитатор и прежний экспорт ещё требуют работ. Тесты с внешним API использовали локальную подмену транспорта. Независимая выборка не открывалась. По U3 (права доступа) завершены фильтрация, перенос, оформление и раздельные измерения. Переход к U4 (ранжирование) и приёмка всей итерации не выполнялись.
