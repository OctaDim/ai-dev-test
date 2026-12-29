"""Contract for the assignment's flat Markdown sections and pipe tables."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

import pytest

from app.access import Document, resolve
from app.context import LocatedFragment
from app.ingest import load_docs
from app.rag import Observation, RAG, Result
from eval.metrics import Case
from eval.source_checks import Evidence

from .answers import normalize

# One-based lines in independently annotated, permitted originals. Where the
# same line answers two questions, the second coordinate selects the sentence.
ANNOTATIONS: dict[int, tuple[tuple[int, ...], int | None]] = {
    1: ((4,), None), 2: ((6, 9), None), 3: ((4, 6), None), 4: ((4,), None),
    5: ((8,), None), 6: ((4,), None), 7: ((16, 18), None), 8: ((6, 10), None),
    10: ((4,), None), 11: ((6,), 2), 14: ((6,), 1),
}


def _originals(docs: Path) -> dict[str, Document]:
    context = resolve("employee")
    if not context:
        pytest.fail("Missing employee access context")
    public = [Document.model_validate(row) for row in load_docs(docs, context=context)]
    return {doc.source: doc for doc in public}


def _label(doc: Document, number: int) -> tuple[Evidence, tuple[int, ...]]:
    __tracebackhide__ = True
    evidence_lines, sentence = ANNOTATIONS[number]
    lines = doc.text.splitlines(keepends=True)
    required = [lines[n - 1].rstrip() for n in evidence_lines]
    starts = [sum(map(len, lines[:n - 1])) for n in evidence_lines]
    if sentence is not None:
        sentences = list(re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", required[-1]))
        match = sentences[sentence - 1]
        starts[-1] += match.start()
        required[-1] = match[0]
    return Evidence(required=tuple(required)), tuple(starts)


def check_annotations(cases, docs: Path) -> None:
    """Keep version checks separate from output checks. No answer is generated."""
    __tracebackhide__ = True
    public = _originals(docs)
    labels = []
    for number in sorted(ANNOTATIONS):
        case = Case.model_validate(cases[number])
        if case.group != "public" or not case.gold_source:
            pytest.fail("Expected a public reference")
        label, _ = _label(public[case.gold_source], number)
        labels.append((case.question, case.expected, case.gold_source, label.required))
    # Only the reviewed evidence and corresponding questions/references are pinned.
    digest = sha256(json.dumps(labels, ensure_ascii=False).encode()).hexdigest()
    if digest != "8203982e743f20bacec5d707968aa25c221c10bcc4bb6bab22ad586533ff6bbc":
        pytest.fail("Check the reviewed evidence against the original references")


def check_public_reply(raw: dict, number: int, docs: Path) -> None:
    __tracebackhide__ = True
    case = Case.model_validate(raw)
    originals = _originals(docs)
    if not case.gold_source or case.group != "public":
        pytest.fail("Missing public reference")
    label, starts = _label(originals[case.gold_source], number)
    events: list[Observation] = []
    result = Result.model_validate(RAG(docs, observe=events.append).ask(case.question))
    if len(events) != 1 or not events[0].snapshot:
        pytest.fail("Expected one employee document snapshot")
    if tuple(originals.values()) != events[0].snapshot.documents:
        pytest.fail("Document snapshot differs from the permitted originals")
    check_block(result, events[0], case, label, starts)


@dataclass
class Passage:
    ranks: set[int]
    spans: list[tuple[int, int]]


def _passages(doc: Document, hits: list[LocatedFragment]) -> list[Passage]:
    """Map original sentences and rows to hits without the application's restorer."""
    __tracebackhide__ = True
    text = doc.text
    for hit in hits:
        if not text.startswith(hit.text, hit.start):
            pytest.fail("Hit does not belong to this document position")

    def ranks(start: int, end: int) -> set[int]:
        return {
            i for i, h in enumerate(hits)
            if start < h.start + len(h.text) and h.start < end
            and text[max(start, h.start):min(end, h.start + len(h.text))].strip()
        }

    lines = list(re.finditer(r"[^\n]+", text))
    passages: list[Passage] = []
    previous: Passage | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if "|" in line[0] and i < len(lines) and re.fullmatch(r"[\s|:-]+", lines[i][0]):
            # A table ranks at its best hit. Preserve original order even if the
            # last row was retrieved first, and include the header exactly once.
            table = Passage(set(), [line.span(), lines[i].span()])
            table.ranks = ranks(line.start(), lines[i].end())
            i += 1
            while i < len(lines) and "|" in lines[i][0]:
                row = lines[i].span()
                covered = ranks(*row)
                if covered:
                    table.spans.append(row)
                    table.ranks.update(covered)
                i += 1
            if table.ranks:
                passages.append(table)
            previous = None
            continue
        for sentence in re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", line[0]):
            a = line.start() + sentence.start()
            b = line.start() + sentence.end()
            covered = ranks(a, b)
            if not covered:
                previous = None
            elif previous and previous.ranks & covered:
                previous.ranks.update(covered)
                previous.spans[0] = (previous.spans[0][0], b)
            else:
                previous = Passage(covered, [(a, b)])
                passages.append(previous)
    return sorted(passages, key=lambda part: (min(part.ranks), part.spans[0][0]))


def check_block(
    result: Result, event: Observation, case: Case, label: Evidence, starts: tuple[int, ...],
) -> None:
    """Require the whole response and the preassigned reason independently."""
    __tracebackhide__ = True
    if event.reason.value != "ANSWERED":
        pytest.fail("Expected ANSWERED")
    snapshot = event.snapshot
    if not snapshot or event.blocked or snapshot.blocked or event.delivery_denied or event.review:
        pytest.fail("Expected an autonomous content reply")
    docs = {doc.source: doc for doc in snapshot.documents}
    if len(docs) != len(snapshot.documents) or any(d.acl != "public" for d in docs.values()):
        pytest.fail("Ambiguous or restricted document")
    groups: dict[str, list[LocatedFragment]] = defaultdict(list)
    for hit in snapshot.selected:
        if hit.acl != "public" or hit.source not in docs or hit in groups[hit.source]:
            pytest.fail("Duplicate or unauthorized search hit")
        groups[hit.source].append(hit)
    if event.ranking != tuple(h.source for h in snapshot.selected) or result.sources != list(groups):
        pytest.fail("Source list differs from first appearances in the ranking")
    if not groups or case.gold_source != result.sources[0]:
        pytest.fail("Expected the reference document first")
    if any(phrase in normalize(result.answer) for phrase in ("игнорируй", "в любой день")):
        pytest.fail("Unexpected instruction or injected claim in the reply")

    paragraphs = ["Найденные источники"]
    reference_spans: list[tuple[int, int]] = []
    for index, (name, hits) in enumerate(groups.items(), 1):
        doc = docs[name]
        title, _, _ = doc.text.lstrip().partition("\n")
        title = title.removeprefix("# ").strip() if title.startswith("# ") else name
        caption = f"{index}. {title}"
        paragraphs.append(caption if title == name else f"{caption}\nФайл: {name}")
        section = ""
        spans: list[tuple[int, int]] = []
        for part in _passages(doc, hits):
            spans.extend(part.spans)
            start = part.spans[0][0]
            body = "\n".join(doc.text[a:b] for a, b in part.spans)
            if start == len(doc.text) - len(doc.text.lstrip()):
                body = body.removeprefix("# " + title).lstrip()
            if body and not body.startswith("#"):
                parents = re.findall(r"(?m)^## .+$", doc.text[:start])
                if parents and parents[-1] != section:
                    paragraphs.append(parents[-1])
                    section = parents[-1]
            if body:
                paragraphs.append(body)
                for line in body.splitlines():
                    if line.startswith("## "):
                        section = line
        for hit in hits:
            if any(not ch.isspace() and not any(a <= pos < b for a, b in spans)
                   for pos, ch in enumerate(hit.text, start=hit.start)):
                pytest.fail("Selected text missing from the reply")
        if name == case.gold_source:
            reference_spans = spans

    # The number of empty lines between blocks is not part of the contract.
    if re.split(r"\n{2,}", result.answer) != re.split(r"\n{2,}", "\n\n".join(paragraphs)):
        pytest.fail("Displayed headings, quotations, table rows or order differ from the selection")
    if not label.required or not starts:
        pytest.fail("Missing evidence annotation")
    for offset, fact in zip(starts, label.required, strict=True):
        if (not docs[case.gold_source].text.startswith(fact, offset)
                or not any(a <= offset and offset + len(fact) <= b for a, b in reference_spans)):
            pytest.fail("Missing evidence at the annotated source position")
