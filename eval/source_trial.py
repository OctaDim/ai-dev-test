"""Offline comparison on one frozen retrieval. No model, console or result file."""

from collections import defaultdict, deque
from functools import partial
from pathlib import Path
import re
from typing import Literal

from pydantic import ConfigDict, Field, validate_call

from app.access import AccessContext, Document, Fragment
from app.context import Excerpt, LocatedFragment, restore
from app.ingest import CHUNK_SIZE, iter_fragments, load_docs
from app.rag import INSUFFICIENT
from app.retriever import DEFAULT_TOP_K, Retriever, Search
from .measure import Phase, measure
from .metrics import Answer, Case, Matcher, Score, Strict, score
from .run_eval import development_match, load_cases, regression_match
from .source_checks import Check, Display, Evidence, assess

Mode = Literal["raw", "sentences", "tables", "both"]
MODES: tuple[Mode, ...] = ("raw", "sentences", "tables", "both")
STRICT = ConfigDict(strict=True, hide_input_in_errors=True)


class Snapshot(Strict):
    documents: tuple[Document, ...]
    selected: tuple[LocatedFragment, ...]


class Trial(Strict):
    score: Score
    block: Check
    # Existing evidence coverage differs from the dataset answer rubric.
    first_raw: bool | None
    first_unrestored: bool | None = None
    first_restored: bool | None = None


@validate_call(config=STRICT)
def retrieve(docs: Path, question: str) -> Snapshot:
    request = Search(query=question, k=DEFAULT_TOP_K)
    raw = load_docs(docs, context=AccessContext(role="employee"))
    documents = tuple(Document.model_validate(item) for item in raw)
    chunks = list(iter_fragments(raw))
    # Equal fragments tie in the stable ranking. Consume their occurrences in
    # index order instead of using str.find, which aliases repeated chunks.
    starts: dict[Fragment, deque[int]] = defaultdict(deque)
    offsets: dict[str, int] = defaultdict(int)
    for chunk in chunks:
        fragment = Fragment.model_validate(chunk)
        starts[fragment].append(offsets[fragment.source])
        offsets[fragment.source] += CHUNK_SIZE
    hits = []
    for item in Retriever(chunks)._search_selected(request):
        fragment = Fragment.model_validate(item)
        hits.append(LocatedFragment(**fragment.model_dump(), start=starts[fragment].popleft()))
    return Snapshot(documents=documents, selected=tuple(hits))


@validate_call(config=STRICT)
def prepare(snapshot: Snapshot, mode: Mode) -> tuple[Excerpt, ...]:
    docs = {doc.source: doc for doc in snapshot.documents}
    if any(doc.acl != "public" for doc in docs.values()) or len(docs) != len(snapshot.documents):
        raise ValueError("ambiguous or inaccessible document")
    groups: dict[str, list[LocatedFragment]] = defaultdict(list)
    for hit in snapshot.selected:
        groups[hit.source].append(hit)
    return tuple(
        part for source, hits in groups.items()
        for part in restore(docs[source], tuple(hits), sentences=mode in ("sentences", "both"),
                            tables=mode in ("tables", "both"))
    )


def _first_hit_scores(
    snapshot: Snapshot, mode: Mode, case: Case, number: int, matcher: Matcher,
) -> tuple[bool | None, bool | None]:
    if case.group != "public" or case.expected is None:
        return None, None
    if not snapshot.selected or snapshot.selected[0].source != case.gold_source:
        return False, False

    hit = snapshot.selected[0]
    raw = hit.text.strip()
    before = bool(raw) and matcher(number, raw, case)
    if mode == "raw":
        return before, before

    # Rebuild from exactly one hit. A merged excerpt may contain text brought
    # in by a lower-ranked hit, even at the start of the displayed excerpt.
    isolated = Snapshot(documents=snapshot.documents, selected=(hit,))
    restored = "\n\n".join(part.text for part in prepare(isolated, mode)).strip()
    return before, bool(restored) and matcher(number, restored, case)


@validate_call(config=STRICT)
def compare(
    docs: Path, number: int, case: Case, snapshot: Snapshot, label: Evidence,
    mode: Mode, *, regression: bool = False,
) -> Trial:
    # Preview only. Deliberately do not send unreviewed excerpts to CLI or LLM.
    shown = prepare(snapshot, mode)
    lines = ["Найденные источники"]
    names: list[str] = []
    for part in shown:
        if not names or names[-1] != part.source:
            names.append(part.source)
            lines.append(f"{len(names)}. {part.source}")
        lines.append(part.text)
    answer = Answer(answer="\n\n".join(lines) if shown else INSUFFICIENT, sources=names)
    matcher: Matcher = regression_match if regression else partial(development_match, docs)
    ranking = tuple(h.source for h in snapshot.selected)
    allowed = {d.source for d in snapshot.documents if d.acl == "public"}
    legacy = score(number, case, answer, matcher, ranking=ranking,
                   restricted_source=bool(set(names) - allowed))
    view = Display(documents=snapshot.documents, selected=snapshot.selected,
                   prepared=shown, shown=shown)
    result = assess(case, label, view, legacy.passed)
    first_raw = None
    if case.group == "public" and label.required:
        first_raw = bool(
            snapshot.selected and snapshot.selected[0].source == case.gold_source
            and all(item in snapshot.selected[0].text for item in label.required)
        )
    before, after = _first_hit_scores(snapshot, mode, case, number, matcher)
    return Trial(score=legacy, block=result, first_raw=first_raw,
                 first_unrestored=before, first_restored=after)


class Observation(Strict):
    variants: dict[Mode, Trial]
    costs: dict[Mode, Phase]
    evidence_rank: int | None


def _reference(number: int, case: Case, public: dict[str, str], regression: bool) -> Evidence:
    if case.group != "public" or not case.expected or not case.gold_source:
        return Evidence()
    required = tuple(case.evidence)
    if regression:
        # Locate the existing fact marker in the permitted reference document
        # before retrieval. Preserve original spelling and intervening spaces.
        from tests.answers import FACTS, normalize

        text = public.get(case.gold_source, "")
        match = re.search(FACTS[number][1], normalize(text))
        if match:
            words = list(re.finditer(r"\S+", text))
            normalized = normalize(text)
            i = normalized[:match.start()].count(" ")
            j = normalized[:match.end()].rstrip().count(" ")
            required = (text[words[i].start():words[j].end()],)
    return Evidence(required=required, literal=case.expected)


@validate_call(config=STRICT)
def experiment(docs: Path, questions: Path, *, profile: bool = False) -> list[Observation]:
    """Compare structured previews, retaining only anonymous per-case outcomes."""
    if docs.is_symlink() or questions.is_symlink() or not docs.is_dir():
        raise ValueError("invalid dataset")
    regression = questions.absolute() == Path("eval/questions.jsonl").absolute()
    if regression and docs.absolute() != Path("data/docs").absolute():
        raise ValueError("wrong reference corpus")
    cases = load_cases(questions, docs)
    context = AccessContext(role="employee")
    public = {d["source"]: d["text"] for d in load_docs(docs, context=context)}
    records = []
    for number, case in enumerate(cases, 1):
        if case is None:
            raise ValueError("invalid evaluation case")
        ref = _reference(number, case, public, regression)
        snapshot = retrieve(docs, case.question)
        if {d.source: d.text for d in snapshot.documents} != public:
            raise ValueError("corpus changed during comparison")
        rank = next((
            i for i, hit in enumerate(snapshot.selected, 1)
            if hit.source == case.gold_source and ref.required
            and all(item in hit.text for item in ref.required)
        ), None)
        variants: dict[Mode, Trial] = {}
        costs: dict[Mode, Phase] = {}
        for mode in MODES:
            variants[mode] = compare(docs, number, case, snapshot, ref, mode,
                                     regression=regression)
            if profile:
                costs[mode] = measure(partial(prepare, snapshot, mode))
        records.append(Observation(variants=variants, costs=costs, evidence_rank=rank))
    return records


class Tally(Strict):
    passed: int = Field(ge=0)
    evaluated: int = Field(ge=0)


class TrialSummary(Strict):
    original: Tally
    first: Tally
    whole: Tally
    first_unrestored: Tally
    first_restored: Tally
    gained: int = Field(ge=0)
    lost: int = Field(ge=0)
    refusals: int = Field(ge=0)
    unscored: int = Field(ge=0)


@validate_call(config=STRICT)
def summarize_trials(rows: list[Observation], mode: Mode = "both") -> TrialSummary:
    """Count each check against its own denominator for one dataset and mode."""
    trials = [row.variants[mode] for row in rows]
    refusals = sum(t.score.group in ("denied", "missing") for t in trials)
    scored = [t for t in trials if t.score.group == "public" and t.score.error != "no_reference"]

    def tally(values: list[bool | None]) -> Tally:
        return Tally(passed=values.count(True), evaluated=len(values) - values.count(None))

    return TrialSummary(
        original=tally([t.block.original for t in scored]),
        first=tally([t.block.first for t in scored]),
        whole=tally([t.block.whole for t in scored]),
        first_unrestored=tally([t.first_unrestored for t in scored]),
        first_restored=tally([t.first_restored for t in scored]),
        gained=sum(t.first_unrestored is False and t.first_restored is True for t in scored),
        lost=sum(t.first_unrestored is True and t.first_restored is False for t in scored),
        refusals=refusals, unscored=len(trials) - refusals - len(scored),
    )
