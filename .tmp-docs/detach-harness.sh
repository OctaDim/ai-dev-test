#!/usr/bin/env bash
# Запуск из корня проекта. Без --apply только проверяет состав установки.
set -euo pipefail
export LC_ALL=C
if [[ $# -gt 1 || ($# -eq 1 && $1 != --apply) ]]; then
    echo "Использование: bash .tmp-docs/detach-harness.sh [--apply]" >&2
    exit 2
fi

baseline=.tmp-docs/PROJECT_BASELINE.md
manifest=.tmp-docs/HARNESS_FILES.sha256
installed=(.agents .claude harness AGENTS.md CLAUDE.md pytest.ini)
[[ -f "$baseline" && -f "$manifest" && ! -L .tmp-docs ]] || exit 1
if [[ $(grep -Ec '^[0-9a-f]{64}  ' "$baseline") != 11 ]] ||
    ! grep -Eq '^[0-9a-f]{64}  eval/questions\.jsonl$' "$baseline"; then
    echo "Проверьте исходную опись в $baseline" >&2
    exit 1
fi

# Изменения проекта допустимы. Пропавшие пути нужно проверить вручную.
while read -r hash path; do
    [[ -f "$path" && ! -L "$path" ]] || { echo "Проверьте путь $path" >&2; exit 1; }
    if [[ $(sha256sum -- "$path") != "$hash  $path" ]]; then
        echo "Изменён файл проекта $path" >&2
        [[ "$path" != eval/questions.jsonl ]] || exit 1
    fi
done < <(sed -n '/^[0-9a-f]\{64\}  /p' "$baseline")

# Сверяем весь набор, включая возможные новые файлы, до первого перемещения.
special=$(find "${installed[@]}" ! -type d ! -type f -print -quit)
[[ -z "$special" ]] || { echo "Проверьте тип файла $special" >&2; exit 1; }
if ! find "${installed[@]}" -type f -print0 | sort -z | xargs -0 -r sha256sum | diff -U0 "$manifest" -; then
    echo "Установка изменилась. Разберите отличия вручную. Перенос отменён." >&2
    exit 1
fi

echo "Состав harness совпадает с описью. К переносу: ${installed[*]} .tmp-docs"
[[ ${1:-} == --apply ]] || exit 0
backup=$(mktemp -d "../${PWD##*/}-harness.XXXXXXXX")
echo "Каталог для переноса: $backup"
for path in "${installed[@]}" .tmp-docs; do
    if ! mv -- "$path" "$backup/"; then
        echo "Перенос прерван. Возвращаю уже перенесённые файлы." >&2
        for saved in "$backup"/* "$backup"/.[!.]*; do
            [[ -e "$saved" ]] || continue
            mv -n -- "$saved" ./
        done
        exit 1
    fi
done
