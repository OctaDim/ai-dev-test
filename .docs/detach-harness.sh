#!/usr/bin/env bash
# Запуск из корня проекта. Без --apply только проверяет состав установки.
set -euo pipefail
export LC_ALL=C
if [[ $# -gt 1 || ($# -eq 1 && $1 != --apply) ]]; then
    echo "Использование: bash .docs/detach-harness.sh [--apply]" >&2
    exit 2
fi

baseline=.docs/PROJECT_BASELINE.md
manifest=.docs/HARNESS_FILES.sha256
local_manifest=.docs/HARNESS_LOCAL.sha256
installed=(.agents .claude harness AGENTS.md CLAUDE.md pytest.ini)
[[ -f "$baseline" && -f "$manifest" && ! -L .docs ]] || exit 1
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
manifests=("$manifest")
if [[ -e "$local_manifest" || -L "$local_manifest" ]]; then
    [[ -f "$local_manifest" && ! -L "$local_manifest" ]] || exit 1
    manifests+=("$local_manifest")
fi
expected=$(sort -k2 "${manifests[@]}")
if ! find "${installed[@]}" -type f -print0 | sort -z | xargs -0 -r sha256sum | diff -U0 <(printf '%s\n' "$expected") -; then
    echo "Установка изменилась. Разберите отличия вручную. Перенос отменён." >&2
    exit 1
fi

echo "Состав harness совпадает с описью. К переносу: ${installed[*]} .docs"
[[ ${1:-} == --apply ]] || exit 0
backup=$(mktemp -d "../${PWD##*/}-harness.XXXXXXXX")
echo "Каталог для переноса: $backup"
for path in "${installed[@]}" .docs; do
    if ! mv -- "$path" "$backup/"; then
        echo "Перенос прерван. Возвращаю уже перенесённые файлы." >&2
        for saved in "$backup"/* "$backup"/.[!.]*; do
            [[ -e "$saved" ]] || continue
            mv -n -- "$saved" ./
        done
        exit 1
    fi
done
