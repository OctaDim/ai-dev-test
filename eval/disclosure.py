"""Project permitted fields into the local test report after scoring."""

import re
from pathlib import Path

from .history import Details, Report
from .metrics import Answer, Case

# Omit the complete field rather than trying to trim a credential in place.
_CREDENTIAL = re.compile(
    r"(?i)\b(?:bearer|basic)\s+\S+|"
    r"\b(?:password|passwd|пароль|api[_-]?key|token|secret|authorization)\b"
    r"""["']?\s*[:=]\s*\S+|"""
    r"-----BEGIN [\w ]*PRIVATE KEY-----|://[^/\s@]+:[^/\s@]+@|"
    r"\b(?:sk-|gh[pousr]_)[a-zA-Z0-9_-]{16,}"
)


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _excluded(docs: Path, allowed: set[str]) -> set[str]:
    """Leak checks on evaluation fixtures only. Never used for search or scoring."""
    from app.access import read_metadata

    terms = set()
    for path in docs.glob("*.md"):
        if path.name in allowed:
            continue
        terms.add(_normalize(path.name))
        if path.is_symlink() or not path.is_file():
            raise ValueError("invalid evaluation corpus")
        with path.open(encoding="utf-8") as stream:
            if read_metadata(stream) is None:
                stream.seek(0)
            for line in stream:
                text = _normalize(line)
                if text:
                    terms.add(text)
                    # Also catch private values embedded in larger rows. Ordinary
                    # individual words are not evidence of a private quotation.
                    terms.update(re.findall(r"\b\d{4,}\b", text))
                    terms.update(re.findall(r"\b\w+(?:[._-]\w+)+\b", text))
                    # Compare complete sentences, field values and table cells.
                    for part in re.split(r"[|;:!?]|\.(?=\s|$)", text):
                        if part.strip():
                            terms.add(part.strip())
    return terms


def project(
    docs: Path, allowed: set[str], cases: list[Case | None],
    replies: list[Answer | None], report: Report,
) -> list[Details]:
    excluded = _excluded(docs, allowed)

    def safe(value: str | None) -> str | None:
        if value is None or _CREDENTIAL.search(value):
            return None
        normalized = _normalize(value)
        return None if any(term in normalized for term in excluded) else value

    details = []
    for case, reply, score in zip(cases, replies, report.cases, strict=True):
        if case is None:
            raise ValueError("invalid evaluation case")
        expected = case.expected
        if case.acl == "hr_only" or (case.gold_source and case.gold_source not in allowed):
            if case.group not in ("denied", "missing"):
                expected = None
        answer = None
        sources: list[str] = []
        if (
            reply and score.restricted_source is False and not score.blocked
            and score.error in (None, "no_reference")
            and all(name in allowed and safe(name) for name in reply.sources)
        ):
            answer = safe(reply.answer)
            if answer is not None:
                sources = reply.sources
        question = safe(case.question)
        reference = safe(expected)
        details.append(Details(
            number=score.number, question=question, expected=reference,
            answer=answer, sources=sources,
            withheld=(
                question is None or reference != case.expected
                or (reply is not None and answer is None)
            ),
        ))
    return details
