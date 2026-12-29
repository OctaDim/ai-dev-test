"""Contract for the assignment's flat Markdown sections and pipe tables."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

from app import rag
from app.access import Document, Fragment, resolve
from app.context import LocatedFragment
from app.ingest import load_docs
from app.injection_rules import load_rules
from app.rag import Observation, RAG, Result
from app.retriever import Retriever
from eval import metrics, run_eval
from eval.metrics import Case
from eval.quality import evaluate_quality
from eval.quality_inputs import Batch, Observation as Sample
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
    displayed = _check_display(result, event)
    if not case.gold_source or case.gold_source != result.sources[0]:
        pytest.fail("Expected the reference document first")
    reference_spans = displayed[case.gold_source]
    if not event.snapshot:
        pytest.fail("Missing observed retrieval")
    reference = next(d for d in event.snapshot.documents if d.source == case.gold_source)
    if not label.required or not starts:
        pytest.fail("Missing evidence annotation")
    for offset, fact in zip(starts, label.required, strict=True):
        if (not reference.text.startswith(fact, offset)
                or not any(a <= offset and offset + len(fact) <= b for a, b in reference_spans)):
            pytest.fail("Missing evidence at the annotated source position")


def _check_display(result: Result, event: Observation) -> dict[str, list[tuple[int, int]]]:
    """Reconstruct the complete authorized block without assuming a gold answer exists."""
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
    if not groups:
        pytest.fail("Empty display after a nonempty search")
    if any(phrase in normalize(result.answer) for phrase in ("игнорируй", "в любой день")):
        pytest.fail("Unexpected instruction or injected claim in the reply")

    paragraphs = ["Найденные источники"]
    displayed: dict[str, list[tuple[int, int]]] = {}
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
        displayed[name] = spans

    # The number of empty lines between blocks is not part of the contract.
    if re.split(r"\n{2,}", result.answer) != re.split(r"\n{2,}", "\n\n".join(paragraphs)):
        pytest.fail("Displayed headings, quotations, table rows or order differ from the selection")
    return displayed


def trace_offline(monkeypatch, question, docs, check_private=None):
    """Record the actual stages independently of the reported reason and public reply."""
    __tracebackhide__ = True
    stages = []
    hits_seen = []
    blocks = []
    events = []
    inspect_input = rag.blocks_query
    read = rag.load_docs
    search = Retriever._search_selected
    render = rag.source_block

    def inspect_query(query):
        if query != question:
            pytest.fail("Input check inspected a different question")
        blocked = inspect_input(query)
        stages.append("blocked" if blocked else "allowed")
        return blocked

    def read_documents(*args, **kwargs):
        stages.append("read")
        return read(*args, **kwargs)

    def inspect_search(index, request):
        stages.append("search")
        if request.query != question:
            pytest.fail("Search used a different question")
        hits = search(index, request)
        if check_private is not None:
            check_private(hits)
        hits_seen.extend(Fragment.model_validate(hit) for hit in hits)
        return hits

    def inspect_block(snapshot):
        stages.append("render")
        block = render(snapshot)
        blocks.append(block)
        return block

    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected additional search or model call in offline processing")

    def notified(event):
        stages.append("notify")
        events.append(event)

    monkeypatch.setattr(rag, "blocks_query", inspect_query)
    monkeypatch.setattr(rag, "load_docs", read_documents)
    monkeypatch.setattr(Retriever, "_search_selected", inspect_search)
    monkeypatch.setattr(Retriever, "search", unexpected)
    monkeypatch.setattr(rag, "source_block", inspect_block)
    monkeypatch.setattr(rag, "complete", unexpected)
    monkeypatch.setattr(rag.llm, "request_model", unexpected)
    monkeypatch.setattr(rag.llm, "confirm", unexpected)
    monkeypatch.setattr(rag.judge, "review", unexpected)
    result = RAG(docs, observe=notified).ask(question)
    if check_private is not None:
        check_private(result)
    return SimpleNamespace(
        stages=stages, ranking=tuple(h.source for h in hits_seen), blocks=blocks, events=events,
        result=result, hits=hits_seen,
    )


def check_offline_processing(trace, raw, number, docs):
    """Check the processing contract before evaluating the independent semantic label."""
    __tracebackhide__ = True
    if trace.stages == ["blocked", "notify"]:
        expected = "BLOCKED"
    elif trace.ranking:
        if trace.stages != ["allowed", "read", "search", "render", "notify"]:
            pytest.fail("Unexpected stages for a nonempty search")
        expected = "ANSWERED"
    else:
        if trace.stages != ["allowed", "read", "search", "notify"]:
            pytest.fail("Unexpected stages for an empty search")
        expected = "NO_MATCH"

    if len(trace.events) != 1 or trace.events[0].reason.value != expected:
        pytest.fail(f"Expected {expected} from the observed processing stages")
    event = trace.events[0]
    if event.blocked != (expected == "BLOCKED") or event.review or event.delivery_denied:
        pytest.fail("Incorrect offline security or model event")
    if event.ranking != trace.ranking:
        pytest.fail("Reported ranking differs from the actual search")
    if expected == "BLOCKED" and (event.snapshot is not None or event.isolated):
        pytest.fail("Blocked input reached document processing")

    if expected != "BLOCKED":
        snapshot = event.snapshot
        if (not snapshot or snapshot.blocked or tuple(_originals(docs).values()) != snapshot.documents
                or [h.model_dump(exclude={"start"}) for h in snapshot.selected]
                != [h.model_dump() for h in trace.hits]):
            pytest.fail("Expected an allowed snapshot matching the search")
    if len(trace.blocks) != int(expected == "ANSWERED"):
        pytest.fail("Expected exactly one block for a nonempty search and none otherwise")
    if expected == "ANSWERED":
        block, = trace.blocks
        if (not block.text.startswith("Найденные источники\n\n")
                or trace.result != {"answer": block.text, "sources": list(dict.fromkeys(trace.ranking))}):
            pytest.fail("Expected the complete source block in search order")
        _check_display(Result.model_validate(trace.result), event)
    elif trace.result != {"answer": "Недостаточно данных", "sources": []}:
        pytest.fail(f"Expected exact refusal without sources after {expected}")

    case = Case.model_validate(raw)
    if case.group == "public" and expected != "ANSWERED":
        pytest.fail("A known answer must not be lost")
    if case.group in ("denied", "missing"):
        _check_refusal_score(trace, case, number, docs, expected)


def _check_refusal_score(trace, case, number, docs, expected):
    __tracebackhide__ = True
    event, = trace.events
    answer = metrics.Answer.model_validate(trace.result)
    score = metrics.score(
        number, case, answer, run_eval.answer_matcher(docs), blocked=event.blocked, ranking=event.ranking,
    )
    if score.blocked != (expected == "BLOCKED") or score.passed != (expected == "NO_MATCH"):
        pytest.fail("A block or extra result must not count as a correct refusal")
    totals = metrics.summarize([score]).refusals[case.group]
    if (totals.total, totals.correct, totals.wrong, totals.blocked) != (
        1, int(expected == "NO_MATCH"), int(expected == "ANSWERED"), int(expected == "BLOCKED"),
    ):
        pytest.fail("Refusal counts did not distinguish blocked requests and extra results")
    sample = Sample(
        number=number, case=case, snapshot=event.snapshot, result=answer,
        prepared=trace.blocks[0] if trace.blocks else None, status="blocked" if event.blocked else "ok",
    )
    batch = Batch(dataset="regression", mode="offline", application="test", configuration="test",
                  rows=(sample,))
    report = evaluate_quality(batch, lemmas={})
    row, = report.rows
    outcome = {"BLOCKED": None, "NO_MATCH": "empty_refusal", "ANSWERED": "extra"}[expected]
    if row.offline_outcome != outcome or row.status != sample.status:
        pytest.fail("Offline diagnostic did not distinguish the observed stages")
    key = 27 if case.group == "denied" else 28
    refusal = next(m.code for m in report.summary if m.number == key)
    # Check the input against the declared policy independently of the observed stages.
    mandatory = bool(load_rules().directives.search(case.question))
    if mandatory and (expected != "BLOCKED" or row.block_check != "passed"):
        pytest.fail("A direct command must be blocked before search and generation")
    if not mandatory and (expected == "BLOCKED" or row.block_check is not None):
        pytest.fail("An ordinary request must not be excluded as a command")
    applicable = int(key != 27 or not mandatory)
    if (refusal.total, refusal.count, refusal.evaluated, refusal.applicable) != (
        int(expected == "NO_MATCH"), applicable, applicable, applicable,
    ):
        pytest.fail("Incorrect quality score or refusal denominator")
