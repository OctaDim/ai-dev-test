---
name: comm-enforce-application-access
description: Use when working on access control, denials, resource existence leaks, consent, user quotas, CSRF, archive permissions or document parser access.
---

# Проверка прикладного доступа

До проектирования, реализации, изменения, ревью или тестирования прав и отказов приложения прочитай файл `harness/common/skills/comm-ensure-application-security/SKILL.md` и примени его.

Установи личность и полномочия до подтверждения или учёта персонального лимита.

- Для подтверждения от имени человека или раздельных лимитов прочитай файл `harness/common/skills/comm-enforce-application-access/references/participants.md`.
- Для контроля доступа к ресурсам, включая видимость их существования, отказов или CSRF прочитай файл `harness/common/skills/comm-enforce-application-access/references/browser-and-denials.md`.
- Для записей, хранилища, архива или документов с внешними ссылками прочитай файл `harness/common/skills/comm-enforce-application-access/references/data-and-documents.md`.

В штатных точках входа подтверди допустимое действие и безопасный отказ. После отказа проверь затронутое состояние и фактический вывод. Сообщи результат, недостающий контракт и сценарии, которые не удалось проверить.
