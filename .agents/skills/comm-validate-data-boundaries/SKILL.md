---
name: comm-validate-data-boundaries
description: Use when designing or changing data flows, validating requests and responses, replacing an imported dataset, acting on parser or LLM output, or comparing their runs.
---

# Входящие и исходящие данные

Перед проектированием, реализацией, ревью и тестированием недоверенного ввода приложения прочитай файл `harness/common/skills/comm-ensure-application-security/SKILL.md` и примени его.

Определи для затронутых потоков контракт, точку проверки и модель Pydantic. Задай типы, обязательность, допустимые значения и ограничения. Явно задай строгие типы и структуру, если их требует контракт. Проверяй вход и результаты парсеров, агентов и моделей до прикладного использования, а фактический исходящий результат — до передачи. При ошибке останови зависимое действие или отправку, следуй контракту.

До реализации согласуй неясности, ограничения и исключения Pydantic. Запиши вопрос и ответ в документах маршрута, сверь реализацию. Установи доступность Pydantic по задаче или целевой среде. При подтверждённой недоступности Pydantic прочитай файл `harness/common/skills/comm-validate-data-boundaries/references/platform-validator.md` перед согласованием исключения.

Штатно проверь корректный поток, отсутствие обязательного поля, неверный тип, нарушение входного ограничения и ошибку выхода. Для строгого контракта проверь отказ на применимых нарушениях, включая лишнее поле и строку вместо числа.

- При полном импорте с заменой прочитай файл `harness/common/skills/comm-validate-data-boundaries/references/full-import.md`.
- Перед действием по извлечённым значениям прочитай файл `harness/common/skills/comm-validate-data-boundaries/references/extracted-values.md`.
- При сравнении прогонов парсера или модели прочитай файл `harness/common/skills/comm-validate-data-boundaries/references/comparable-runs.md`.
