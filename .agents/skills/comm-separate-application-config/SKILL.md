---
name: comm-separate-application-config
description: Use when creating or changing application configuration, config templates, deployment settings, or Git exclusions for local configs.
---

# Separate application configuration

Для секретов или публичных параметров приложения до выбора критериев, проектирования, изменения или проверки прочитай файл `harness/common/skills/comm-ensure-application-security/SKILL.md` и примени его.

Preserve the project format.

1. Track shared defaults and placeholder templates in Git. Keep installation-specific
   settings and secrets in ignored local files. Assess address/path sensitivity individually. Separate public frontend settings from backend secrets.
2. Inspect existing loading/override precedence and tracked/staged paths without
   printing secrets. Create templates with placeholders; exclude exact local paths
   or bounded patterns without hiding shared configs/templates.
3. Document configuration sources, local overrides and missing-required-value errors.
   Keep backend secrets outside browser output and static-file serving roots;
   expose only explicitly selected public values. Never log secret values.
4. Check ignores with `git check-ignore -v --no-index -- path`; independently
   check tracking with `git ls-files --error-unmatch -- path`. Review staged changes locally. Redact reports.
5. Already tracked: .gitignore is insufficient. Obtain authority before removing
   only the named index entry while preserving its working file. Report prior
   secret exposure redacted; do not rewrite history or rotate credentials automatically.

Report paths, checks and gaps. Pause dependent changes pending configuration or authorization.
