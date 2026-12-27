---
name: comm-manage-production-rollout
description: Use when checking release artifact contents, restricted runtimes or a live release, preparing a production rollout, or recovering from failed or partial deployments. Covers tag push, auto-deploy push or merge, CI dispatch, live migration or rollback.
---

# Manage a production rollout

Перед каждой выкладкой приложения прочитай файл `harness/common/skills/comm-ensure-application-security/SKILL.md` и примени его.

Перед согласованием production-миграции прочитай файл
`harness/common/skills/comm-verify-database-migrations/SKILL.md`.

При изменении обязательного ресурса пакета со списком файлов или отличиях импортов, API, прав либо файлов среды прочитай файл `harness/common/skills/comm-manage-production-rollout/references/artifact-contents.md`.

1. Require explicit deploy instructions. Limit preflight to authorized read-only checks. Show environment, exact SHA or immutable
   artifact ID, included changes, trigger, prerequisites and material risks.
   Require later affirmative confirmation. Plan, PR and tool approvals remain separate. Wait before triggering deployment or
   performing prerequisites that change production.
2. Recheck approved parameters and prerequisites. A changed
   environment, artifact, trigger or material risk needs fresh confirmation.
   Respect confirmed scope.
3. Match run and live artifacts on affected targets to the approved release. Verify affected behavior at its normal entry. For schema changes, verify actual revision and exercise dependent behavior. Report run,
   delivery and behavior separately. Mark unavailable checks unverified.
4. При сбое или частично выполненном развёртывании прочитай файл `harness/common/skills/comm-manage-production-rollout/references/partial-rollout.md`.
