"""Safe CLI failure types available even if the filter cannot start."""

INSUFFICIENT = "Недостаточно данных"
# Legacy name used by local measurement scripts.
MASKED = INSUFFICIENT


class UnsafeGeneration(ValueError):
    """An untrusted model response was stopped before review or delivery."""
