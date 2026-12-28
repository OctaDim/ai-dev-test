"""Offline-only retrieval experiments. No changes to the application index or defaults."""
from bisect import bisect_right
from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from pathlib import Path
import re
from typing import Literal, Self

from pydantic import Field, ValidationError, model_validator, validate_call

from app import ingest, llm
from app.access import AccessContext, Contract, Document, Fragment
from app.context import LocatedFragment, _BREAK, _tables
from app.rag import Observation, RAG
from app.safety import blocks_query
from app.sources import Snapshot, _HEADING
from app.retriever import DEFAULT_TOP_K, Retriever, Search, tokenize
from eval import history, measure
from eval.metrics import Answer, Case, Strict, Summary, summarize
from eval.run_eval import load_cases
from eval.source_trial import STRICT, Trial, _reference, compare, evidence_rank


class Variant(Contract):
    boundary: Literal["fixed", "words", "sentences", "paragraphs", "tables", "whole_sentences"] = "fixed"
    overlap: int | Literal["3_words", "6_words", "sentence", "adaptive"] = 0
    max_overlap_pct: int | None = None
    headings: bool = False
    normalize_yo: bool = False
    top_k: int | None = Field(default=None, gt=0)
    rerank: bool = False

    @model_validator(mode="after")
    def check_step(self) -> Self:
        if self.max_overlap_pct is not None and (
            self.overlap != "adaptive" or self.max_overlap_pct not in (5, 10, 15, 20)
        ):
            raise ValueError("only adaptive overlap supports the trial percentage limits")
        if isinstance(self.overlap, int):
            if not 0 <= self.overlap < ingest.CHUNK_SIZE or (self.overlap and self.boundary != "fixed"):
                raise ValueError("character overlap requires a positive step and fixed boundaries")
        elif self.boundary != ("whole_sentences" if self.overlap == "sentence" else "words"):
            raise ValueError("overlap and boundaries are incompatible")
        return self

    def search_text(self, text: str) -> str:
        return text.replace("ё", "е").replace("Ё", "Е") if self.normalize_yo else text


def _ends(text: str, variant: Variant) -> list[int]:
    if variant.boundary in ("sentences", "whole_sentences") or variant.overlap == "adaptive":
        return [m.end() for m in _BREAK.finditer(text) if m["stop"]]
    if variant.boundary == "paragraphs":
        return [m.end() for m in re.finditer(r"\n[ \t]*\n+", text)]
    if variant.boundary == "tables":
        return sorted({pos for rows, _ in _tables(text) for span in rows for pos in span})
    return []


def _word_end(text: str, start: int, stop: int) -> int:
    if stop < len(text) and re.match(r"\w", text[stop]):
        word = re.search(r"\w+\Z", text[start:stop])
        if word and word.start():
            return start + word.start()
    return stop


def _next_start(text: str, start: int, stop: int, ends: list[int], variant: Variant) -> int:
    overlap = variant.overlap
    if isinstance(overlap, int):
        return stop - overlap
    if overlap in ("3_words", "6_words"):
        count = 3 if overlap == "3_words" else 6
        words = list(re.finditer(r"\w+", text[start:stop]))
        if len(words) < count:
            return stop
        left = start + words[-count].start()
        limit = min(left + ingest.CHUNK_SIZE, len(text))
        return left if left > start and _word_end(text, left, limit) > stop else stop

    i = bisect_right(ends, stop)
    finished = i > 0 and ends[i - 1] == stop
    if finished != (overlap == "sentence"):
        return stop
    # Repeat either one complete sentence or only the interrupted prefix.
    first = i - 2 if finished else i - 1
    left = ends[first] if first >= 0 else 0
    right = ends[i] if i < len(ends) else len(text)
    if left <= start:
        return stop
    if overlap == "adaptive":
        # Sentence separators consume trailing whitespace, which may span a cut.
        if not text[stop:right].strip():
            return stop
        right = left + len(text[left:right].rstrip())
    # Never truncate the repeated prefix: that would split the sentence again.
    if variant.max_overlap_pct is not None:
        if stop - left > ingest.CHUNK_SIZE * variant.max_overlap_pct // 100:
            return stop
    return left if right - left <= ingest.CHUNK_SIZE else stop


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
                stop = _word_end(text, start, stop)
            else:
                i = bisect_right(ends, stop)
                if i and ends[i - 1] > start:
                    stop = ends[i - 1]
                elif variant.boundary == "whole_sentences":
                    stop = _word_end(text, start, stop)
        pieces.append(LocatedFragment(
            source=doc.source, acl=doc.acl, start=start, text=text[start:stop],
        ))
        if stop == len(text):
            break
        start = _next_start(text, start, stop, ends, variant)
    return tuple(pieces)


def _with_headings(
    text: str, pieces: tuple[LocatedFragment, ...],
) -> Iterator[tuple[LocatedFragment, str]]:
    # Read complete lines once, even when a boundary splits a heading.
    headings = _HEADING.finditer(text)
    heading = next(headings, None)
    path: list[tuple[int, str]] = []
    for part in pieces:
        body = part.text.lstrip()
        if not body:
            yield part, part.text
            continue
        first = part.start + len(part.text) - len(body)
        while heading is not None and heading.start() <= first:
            depth = len(heading[1])
            while path and path[-1][0] >= depth:
                path.pop()
            path.append((depth, heading[0].strip()))
            heading = next(headings, None)
        prefix = [line for _, line in path]
        if prefix and body.startswith(prefix[-1]):
            prefix.pop()
        yield part, "\n".join([*prefix, part.text])


def _represent(doc: Document, variant: Variant) -> list[tuple[Fragment, LocatedFragment]]:
    headers: dict[int, str] = {}
    if variant.boundary == "tables":
        for rows, count in _tables(doc.text):
            header = doc.text[rows[0][0]:rows[count - 1][1]]
            for a, b in rows[count:]:
                for offset in range(a, b, ingest.CHUNK_SIZE):
                    headers[offset] = header
    pieces = split(doc, variant)
    texts = (_with_headings(doc.text, pieces) if variant.headings
             else ((part, part.text) for part in pieces))
    result = []
    for part, searchable in texts:
        if part.start in headers:
            searchable = headers[part.start] + "\n" + searchable
        searchable = variant.search_text(searchable)
        result.append((Fragment(source=part.source, acl=part.acl, text=searchable), part))
    return result


class TrialIndex(Retriever):
    """Keep a stable occurrence mapping even when searchable strings are identical."""

    def __init__(self, docs: tuple[Document, ...], variant: Variant):
        self._variant = variant
        pairs = [pair for doc in docs for pair in _represent(doc, variant)]
        super().__init__(key for key, _ in pairs)
        self._original = tuple(item for _, item in pairs)
        self._selected: tuple[LocatedFragment, ...] = ()

    def _restore_hits(self, query: str, raw: list[dict[str, str]]) -> list[dict[str, str]]:
        positions: dict[Fragment, deque[LocatedFragment]] = defaultdict(deque)
        for key, part in zip(self._chunks, self._original, strict=True):
            positions[key].append(part)
        hits = [Fragment.model_validate(hit) for hit in raw]
        if self._variant.rerank:
            terms = set(tokenize(query))
            hits.sort(key=lambda hit: -len(terms.intersection(tokenize(hit.text))))
        self._selected = tuple(positions[hit].popleft() for hit in hits)
        return [part.model_dump(exclude={"start"}) for part in self._selected]

    def _search_selected(self, request: Search) -> list[dict[str, str]]:
        query = self._variant.search_text(request.query)
        search = Search(query=query, k=self._variant.top_k or request.k)
        return self._restore_hits(query, super()._search_selected(search))

    def search(
        self, query: str, k: int = DEFAULT_TOP_K, *, user_role: object = None,
    ) -> list[dict[str, str]]:
        try:
            request = Search(query=query, k=k)
        except ValidationError:
            return []
        if blocks_query(request.query):
            return []
        text = self._variant.search_text(request.query)
        limit = self._variant.top_k if k == DEFAULT_TOP_K and self._variant.top_k else k
        return self._restore_hits(text, super().search(text, limit, user_role=user_role))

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
class Repetition(Strict):
    hits: int = Field(ge=0)
    characters: int = Field(ge=0)
    repeated_characters: int = Field(ge=0)
    overlapping_hits: int = Field(ge=0)
    overlapping_without_new_fact: int = Field(ge=0)

    @model_validator(mode="after")
    def check_totals(self) -> Self:
        if (self.repeated_characters > self.characters
                or not self.overlapping_without_new_fact <= self.overlapping_hits <= self.hits):
            raise ValueError("invalid repetition counts")
        return self


@validate_call(config=STRICT, validate_return=True)
def repetition(
    hits: tuple[LocatedFragment, ...], source: str | None, facts: tuple[str, ...],
) -> Repetition:
    """Measure positions repeated in search order, before merging excerpts."""
    seen: dict[str, set[int]] = defaultdict(set)
    covered: set[str] = set()
    repeated = overlapping = redundant = 0
    for hit in hits:
        positions = seen[hit.source]
        before = len(positions)
        positions.update(range(hit.start, hit.start + len(hit.text)))
        shared = len(hit.text) - (len(positions) - before)
        found = {fact for fact in facts if fact in hit.text} if hit.source == source else set()
        if shared:
            repeated += shared
            overlapping += 1
            if facts and found <= covered:
                redundant += 1
        covered.update(found)
    return Repetition(
        hits=len(hits), characters=sum(len(hit.text) for hit in hits),
        repeated_characters=repeated, overlapping_hits=overlapping,
        overlapping_without_new_fact=redundant,
    )


class Measurement(Strict):
    trial: Trial
    evidence_rank: int | None
    literal_labeled: bool
    literal_rank: int | None
    required: int
    covered: dict[int, int]
    repetition: dict[int, Repetition] = Field(default_factory=dict)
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
    trial = compare(docs, number, case, selected, ref, "both", historical=historical,
                    actual=reply, isolated=event.isolated)
    limit = system.variant.top_k or DEFAULT_TOP_K
    depths = {1, 3, DEFAULT_TOP_K, limit}
    counts = {
        k: sum(any(fact in hit.text and hit.source == case.gold_source
                   for hit in selected.selected[:k]) for fact in ref.required)
        for k in sorted(depths) if k <= limit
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
        repetition={
            k: repetition(selected.selected[:k], case.gold_source, ref.required) for k in counts
        },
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
