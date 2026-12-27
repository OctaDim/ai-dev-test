---
name: comm-test-project-behavior
description: Use when choosing app algorithms or domain rules, changing or assessing app behavior (fixes, refactors, hardening, migrations, optimization, metrics), or checking for overfitting. Excludes harness mechanisms.
---

# Test behavior

Preserve purpose, scenarios and roles regardless of scores.

До выбора или оценки алгоритма либо предметного правила, а также до правки
или оценки с риском изменения функций, совместимости, ограничений, выбора,
ролей или подгонки под данные, тесты либо метрики прочитай файл
`harness/common/skills/comm-test-project-behavior/references/preservation.md`.

При переносе или смене реализации проверь поведение и старые состояния.
До составления или проверки критериев либо сценариев такой приёмки прочитай файл
`harness/common/skills/comm-test-project-behavior/references/migration-acceptance.md`.

1. Always identify contract, revision, environment and risks.
   Reuse sufficient tests; fill gaps. Design tests with `comm-assess-project-tests`.
2. New code, behavior changes and defects require TDD. Behavioral RED, minimal
   GREEN, then refactor while green. Syntax/import/environment failures cannot
   establish RED. New functions require unit and integration tests for contract,
   neighbors, boundaries and errors.
3. No artificial RED for behavior-preserving refactors. Check text links,
   syntax and rendering; automate significant gaps. Treat condition, permission,
   dependency, format and startup edits as behavior changes.
4. Supply missing infrastructure in scope or report blockers.
   Before completion run all relevant tests and assess coverage with
   `comm-run-project-checks`. Report evidence and gaps.

Для нового/изменённого Python-кода до проверки первой завершённой правки
прочитай файл `harness/common/skills/comm-run-project-checks/references/python-static-checks.md`
и применяй при разработке.
