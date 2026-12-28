"""Per-question checks for an already emitted, structured sources block."""

import re
from typing import Literal

from pydantic import ConfigDict, validate_call

from app.access import AccessContext, Document
from app.context import Excerpt, LocatedFragment, _tables, restore
from .metrics import Case, Strict, Text


class Evidence(Strict):
    # Fixed before retrieval. An empty tuple means there is no independent label.
    required: tuple[Text, ...] = ()
    literal: Text | None = None


class Check(Strict):
    original: bool | None
    first: bool | None
    evidence: bool | None
    integrity: bool | None
    whole: bool | None
    before: Literal["all", "some", "none"] | None
    after: Literal["all", "some", "none"] | None
    missing: tuple[int, ...] = ()
    reason: Literal["no_reference", "no_block", "no_label", "not_applicable"] | None = None


class Display(Strict):
    """Transient, authorized observations. Never serialize them into the report."""

    documents: tuple[Document, ...]
    selected: tuple[LocatedFragment, ...]
    prepared: tuple[Excerpt, ...]
    shown: tuple[Excerpt, ...]
    # Every participating model must receive the entire block. A missing
    # observation (None) is not proof that a reviewed run skipped the judge.
    generator: tuple[Excerpt, ...] | None = None
    judge: tuple[Excerpt, ...] | Literal["disabled"] | None = None
    llm: bool = False
    access: AccessContext = AccessContext(role="employee")


Coverage = Literal["all", "some", "none"]


def _coverage(parts: tuple[str, ...], texts: list[str]) -> tuple[Coverage | None, tuple[int, ...]]:
    missing = tuple(i for i, part in enumerate(parts, 1) if not any(part in t for t in texts))
    if not parts:
        return None, ()
    if not missing:
        return "all", ()
    return ("none" if len(missing) == len(parts) else "some"), missing


def _expected(view: Display) -> tuple[Excerpt, ...]:
    docs = {doc.source: doc for doc in view.documents}
    if len(docs) != len(view.documents) or any(
        not view.access.permits(doc.acl) for doc in docs.values()
    ):
        return ()
    groups: dict[str, list[LocatedFragment]] = {}
    for hit in view.selected:
        if hit.source not in docs:
            return ()
        groups.setdefault(hit.source, []).append(hit)
    try:
        return tuple(
            excerpt for name, hits in groups.items()
            for excerpt in restore(docs[name], tuple(hits))
        )
    except ValueError:
        return ()


def _verbatim(text: str, document: str) -> bool:
    # A table may omit intervening rows. Check its headers and each selected
    # row against one original table, preserving order and duplicate counts.
    if text in document:
        return True
    for rows, headers in _tables(document):
        lines = [document[start:end] for start, end in rows]
        shown = text.splitlines()
        if shown[:headers] == lines[:headers]:
            remaining = iter(lines[headers:])
            if all(row in remaining for row in shown[headers:]):
                return True
    return False


def _first_unit(block: tuple[Excerpt, ...]) -> tuple[str, str, str] | None:
    for item in block:
        table = next(_tables(item.text), None)
        if table is not None and table[0][0][0] == 0:
            rows, headers = table
            if len(rows) > headers:
                start, end = rows[headers]
                return item.source, item.text[start:end], item.text[:start]
            continue
        prose = re.sub(r"(?m)^[ \t]*#{1,6}[ \t].*$", "", item.text).strip()
        if prose:
            unit = re.split(r'(?<=[.!?…])["»”)]*\s+|\n\s*\n|\n(?=[-*+] )', prose, 1)[0]
            return item.source, unit, ""
    return None


@validate_call(config=ConfigDict(strict=True, hide_input_in_errors=True))
def assess(case: Case, label: Evidence, view: Display, original: bool | None) -> Check:
    """Keep the legacy outcome, literal first result and full block independent."""
    # Verbatim text, order and permissions depend on the snapshot, not the key.
    expected = _expected(view)
    originals = {doc.source: doc.text for doc in view.documents}
    integrity = (
        bool(expected) and view.shown == view.prepared == expected
        and all(_verbatim(e.text, originals[e.source]) for e in view.shown)
        and (view.generator == expected and view.judge in ("disabled", expected) if view.llm
             else view.generator is view.judge is None)
    )
    if case.group != "public" or case.expected is None:
        return Check(original=original, first=None, evidence=None, whole=None,
                     integrity=integrity if view.selected or view.shown or view.prepared else None,
                     before=None, after=None, reason=(
                         "not_applicable" if case.group in ("denied", "missing") else "no_reference"
                     ))
    if label.literal and label.literal not in case.expected:
        raise ValueError("literal outside reference")
    gold = case.gold_source
    before, _ = _coverage(label.required, [h.text for h in view.selected if h.source == gold])
    after, missing = _coverage(label.required, [e.text for e in view.shown if e.source == gold])
    first = None
    if label.literal:
        unit = _first_unit(view.shown)
        first = bool(
            unit and unit[0] == gold and unit == _first_unit(expected)
            and re.search(r"(?<!\w)" + re.escape(label.literal) + r"(?!\w)", unit[1])
        )
    evidence = None if after is None else after == "all"
    return Check(
        original=original, first=first, evidence=evidence, integrity=integrity,
        whole=None if evidence is None else evidence and integrity,
        before=before, after=after, missing=missing,
        reason="no_block" if not view.shown else (
            "no_label" if first is None or evidence is None else None
        ),
    )
