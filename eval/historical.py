"""Frozen regression rules. Never use these to judge new data or tune the app."""

from hashlib import sha256
from pathlib import Path
import re

from .history import Incomparable
from .metrics import Case


def require_original(questions: Path, docs: Path) -> None:
    # Only this byte-identical file has the row order required by the old tests.
    if (
        questions.absolute() != Path("eval/questions.jsonl").absolute()
        or docs.absolute() != Path("data/docs").absolute()
        or questions.is_symlink()
        or sha256(questions.read_bytes()).hexdigest()
        != "ac7630c9dab3ae72c2b1cad7f97c71aa264fe75a455f8937fbb14b941ec3f460"
    ):
        raise Incomparable


def regression_match(
    number: int, answer: str, case: Case, *, policy: str | None = None,
) -> bool:
    from tests.answers import matches_answer

    return bool(matches_answer(number, answer, case.model_dump(), Path("data/docs"), policy=policy))


def marked_passages(number: int, case: Case, public: dict[str, str]) -> tuple[str, ...]:
    """Reproduce old fact locations, keeping spelling and spaces from the source."""
    from tests.answers import FACTS, normalize

    text = public.get(case.gold_source or "", "")
    normalized = normalize(text)
    match = re.search(FACTS[number][1], normalized)
    if not match:
        return tuple(case.evidence)
    words = list(re.finditer(r"\S+", text))
    i = normalized[:match.start()].count(" ")
    j = normalized[:match.end()].rstrip().count(" ")
    return (text[words[i].start():words[j].end()],)


def literal_rank(
    expected: str, document: str, hits: list[tuple[int, str]],
) -> tuple[bool, int | None]:
    """Literal match or one complete matching table row in a single ranked chunk."""
    from app.context import _tables

    def compact(text: str) -> str:
        return "".join(text.casefold().split())

    fact = compact(expected)
    if not fact or fact not in compact(document):
        return False, None
    matching = [
        compact(document[a:b]) for rows, headers in _tables(document)
        for a, b in rows[headers:] if fact in compact(document[a:b])
    ]
    if len(matching) > 1:
        return False, None
    needle = matching[0] if matching else fact
    return True, next((rank for rank, text in hits if needle in compact(text)), None)
