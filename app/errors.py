"""Safe CLI failure types available even if the filter cannot start."""

INSUFFICIENT = "Недостаточно данных"
MASKED = "Не удалось сформировать ответ."


class UnsafeGeneration(ValueError):
    """An untrusted model response was stopped before review or delivery."""
