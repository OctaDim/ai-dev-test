"""Offline-only retrieval experiments. No changes to the application index or defaults."""
from bisect import bisect_right
from collections import defaultdict, deque
from collections.abc import Callable
from pathlib import Path
import re
from typing import Literal

from pydantic import validate_call

from app import ingest, llm
from app.access import AccessContext, Contract, Document, Fragment
from app.context import LocatedFragment, _BREAK, _tables
from app.rag import Observation, RAG
from app.sources import Snapshot
from app.retriever import Retriever, Search
from eval import history, measure
from eval.metrics import Answer, Case, Strict, Summary, summarize
from eval.run_eval import load_cases
from eval.source_trial import STRICT, Trial, _reference, compare, evidence_rank


class Variant(Contract):
    boundary: Literal["fixed", "words", "sentences", "paragraphs", "tables"] = "fixed"


def _ends(text: str, variant: Variant) -> list[int]:
    if variant.boundary == "sentences":
        return [m.end() for m in _BREAK.finditer(text) if m["stop"]]
    if variant.boundary == "paragraphs":
        return [m.end() for m in re.finditer(r"\n[ \t]*\n+", text)]
    if variant.boundary == "tables":
        return sorted({pos for rows, _ in _tables(text) for span in rows for pos in span})
    return []


@validate_call(config=STRICT, validate_return=True)
def split(doc: Document, variant: Variant) -> tuple[LocatedFragment, ...]:
    text = doc.text
    ends = _ends(text, variant)
    pieces = []
    start = 0
    while start < len(text):
        stop = min(start + ingest.CHUNK_SIZE, len(text))
        if variant.boundary == "tables":
            i = bisect_right(ends, start)
            if i < len(ends):
                stop = min(stop, ends[i])
                if text[stop:stop + 1] == "\n" and stop - start < ingest.CHUNK_SIZE:
                    stop += 1
        elif stop < len(text):
            if variant.boundary == "words":
                if re.match(r"\w", text[stop]):
                    word = re.search(r"\w+\Z", text[start:stop])
                    if word and word.start():
                        stop = start + word.start()
            else:
                i = bisect_right(ends, stop)
                if i and ends[i - 1] > start:
                    stop = ends[i - 1]
        pieces.append(LocatedFragment(
            source=doc.source, acl=doc.acl, start=start, text=text[start:stop],
        ))
        start = stop
    return tuple(pieces)


def _represent(doc: Document, variant: Variant) -> list[tuple[Fragment, LocatedFragment]]:
    headers: dict[int, str] = {}
    if variant.boundary == "tables":
        for rows, count in _tables(doc.text):
            header = doc.text[rows[0][0]:rows[count - 1][1]]
            for a, b in rows[count:]:
                for offset in range(a, b, ingest.CHUNK_SIZE):
                    headers[offset] = header
    result = []
    for part in split(doc, variant):
        searchable = part.text
        if part.start in headers:
            searchable = headers[part.start] + "\n" + searchable
        result.append((Fragment(source=part.source, acl=part.acl, text=searchable), part))
    return result


class TrialIndex(Retriever):
    """Keep a stable occurrence mapping even when searchable strings are identical."""

    def __init__(self, docs: tuple[Document, ...], variant: Variant):
        pairs = [pair for doc in docs for pair in _represent(doc, variant)]
        super().__init__(key for key, _ in pairs)
        self._original = tuple(item for _, item in pairs)
        self._selected: tuple[LocatedFragment, ...] = ()

    def _search_selected(self, request: Search) -> list[dict[str, str]]:
        positions: dict[Fragment, deque[LocatedFragment]] = defaultdict(deque)
        for key, part in zip(self._chunks, self._original, strict=True):
            positions[key].append(part)
        hits = super()._search_selected(request)
        self._selected = tuple(positions[Fragment.model_validate(hit)].popleft() for hit in hits)
        return [part.model_dump(exclude={"start"}) for part in self._selected]

    def locate(self, hits: tuple[Fragment, ...]) -> tuple[LocatedFragment, ...]:
        if [hit.model_dump() for hit in hits] != [
            item.model_dump(exclude={"start"}) for item in self._selected
        ]:
            raise ValueError("unbound selection")
        return self._selected


class TrialRAG(RAG):
    def __init__(self, path: Path, variant: Variant, *,
                 observe: Callable[[Observation], None] | None = None):
        super().__init__(path, observe=observe)
        self.variant = Variant.model_validate(variant)

    def ask(self, question, user_role=None):
        if llm.configured():
            raise ValueError("retrieval experiments must run offline")
        return super().ask(question, user_role)

    def _index(
        self, context: AccessContext, on_isolation: Callable[[], None] | None = None,
    ) -> tuple[Retriever, tuple[Document, ...]]:
        raw = ingest.load_docs(self._path, context=context, on_isolation=on_isolation)
        docs = tuple(Document.model_validate(doc) for doc in raw)
        return TrialIndex(docs, self.variant), docs


# Only aggregate numbers and per-case outcomes leave the request. Source names,
# fragments, expected answers and questions remain in memory.
class Measurement(Strict):
    trial: Trial
    evidence_rank: int | None
    literal_labeled: bool
    literal_rank: int | None
    required: int
    covered: dict[int, int]
    reply_chars: int
    phases: measure.Phase


class Series(Strict):
    variant: Variant
    documents: history.Digest
    questions: history.Digest
    application: history.Digest
    evaluator: history.Digest
    historical: bool
    chunk_size: int
    rows: list[Measurement]
    summary: Summary
    index_bytes: int
    build: measure.Phase


def _observe(
    system: TrialRAG, docs: Path, events: list[Observation], number: int, case: Case,
    historical: bool,
) -> Measurement:
    events.clear()
    reply = Answer.model_validate(system.ask(case.question))
    (event,) = events
    if event.snapshot is None and not event.blocked:
        raise ValueError("missing selection")
    selected = event.snapshot or Snapshot(documents=(), selected=(), blocked=True)
    if system.variant == Variant():
        observed: list[Observation] = []
        expected = RAG(docs, observe=observed.append).ask(case.question)
        if expected != reply.model_dump() or observed != events:
            raise ValueError("trial baseline differs from application")
    public = {d.source: d.text for d in selected.documents}
    ref = _reference(number, case, public, historical=historical)
    labeled, rank = False, None
    if historical and case.group == "public" and case.expected and case.gold_source in public:
        from eval.historical import literal_rank

        labeled, rank = literal_rank(
            case.expected, public[case.gold_source],
            [(i, hit.text) for i, hit in enumerate(selected.selected, 1)
             if hit.source == case.gold_source],
        )
    trial = compare(docs, number, case, selected, ref, "both", historical=historical, actual=reply)
    counts = {
        k: sum(any(fact in hit.text and hit.source == case.gold_source
                   for hit in selected.selected[:k]) for fact in ref.required)
        for k in (1, 3, 10)
    }

    expected_reply = reply.model_dump()

    def repeat() -> None:
        events.clear()
        repeated = system.ask(case.question)
        if repeated != expected_reply or events != [event]:
            raise ValueError("inconsistent repeated result")

    return Measurement(
        trial=trial, evidence_rank=evidence_rank(case, selected, ref),
        literal_labeled=labeled, literal_rank=rank,
        required=len(ref.required), covered=counts, reply_chars=len(reply.answer),
        phases=measure.measure(repeat),
    )


@validate_call(config=STRICT, validate_return=True)
def experiment(
    docs: Path, questions: Path, variant: Variant, *, historical: bool = False,
) -> Series:
    if (llm.configured() or not docs.is_dir() or docs.is_symlink() or questions.is_symlink()
            or any(p.is_symlink() for p in docs.glob("*.md"))):
        raise ValueError("invalid offline trial inputs")
    if historical:
        from eval.historical import require_original

        require_original(questions, docs)
    if (questions.absolute() == Path("eval/questions.jsonl").absolute()
            and docs.absolute() != Path("data/docs").absolute()):
        raise ValueError("wrong document set")

    def fingerprints() -> tuple[str, str]:
        return history.fingerprint(list(docs.glob("*.md"))), history.fingerprint([questions])

    initial = fingerprints()
    cases = load_cases(questions, docs)
    events: list[Observation] = []
    system = TrialRAG(docs, variant, observe=events.append)
    size = measure.index_bytes(system.r)
    build = measure.measure(lambda: TrialRAG(docs, variant).r)
    rows = []
    for number, case in enumerate(cases, 1):
        if case is None:
            raise ValueError("invalid trial case")
        rows.append(_observe(system, docs, events, number, case, historical))
    if initial != fingerprints():
        raise ValueError("inputs changed during experiment")
    return Series(
        variant=variant, documents=initial[0], questions=initial[1], historical=historical,
        application=history.fingerprint(list(Path(ingest.__file__).parent.glob("*.py"))),
        evaluator=history.fingerprint(list(Path(__file__).parent.glob("*.py"))),
        chunk_size=ingest.CHUNK_SIZE, rows=rows, summary=summarize([r.trial.score for r in rows]),
        index_bytes=size, build=build,
    )
