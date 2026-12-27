"""Offline comparison on one frozen retrieval. No model, console or result file."""

from functools import partial
from pathlib import Path
import re
from typing import Literal

from pydantic import ConfigDict, Field, validate_call

from app.access import AccessContext, Document, Fragment
from app.context import Excerpt
from app.sources import Snapshot as Snapshot, SourceBlock, source_block
from app.ingest import iter_fragments, load_docs
from app.rag import INSUFFICIENT
from app.safety import MASKED, blocks_query
from app.retriever import DEFAULT_TOP_K, Retriever, Search
from .measure import Phase, measure
from .metrics import Answer, Case, Matcher, Score, Strict, score
from .run_eval import development_match, load_cases, regression_match
from .source_checks import Check, Display, Evidence, assess

Mode = Literal["raw", "sentences", "tables", "both"]
MODES: tuple[Mode, ...] = ("raw", "sentences", "tables", "both")
STRICT = ConfigDict(strict=True, hide_input_in_errors=True)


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
    if blocks_query(request.query):
        return Snapshot(documents=(), selected=(), blocked=True)
    raw = load_docs(docs, context=AccessContext(role="employee"))
    documents = tuple(Document.model_validate(item) for item in raw)
    chunks = list(iter_fragments(raw))
    index = Retriever(chunks)
    ranked = index._search_selected(request)
    selected = index.locate(tuple(Fragment.model_validate(item) for item in ranked))
    return Snapshot(documents=documents, selected=selected)


def _block(snapshot: Snapshot, mode: Mode) -> SourceBlock:
    if any(doc.acl != "public" for doc in snapshot.documents):
        raise ValueError("inaccessible document")
    return source_block(
        snapshot, sentences=mode in ("sentences", "both"), tables=mode in ("tables", "both"),
    )


@validate_call(config=STRICT)
def prepare(snapshot: Snapshot, mode: Mode) -> tuple[Excerpt, ...]:
    return _block(snapshot, mode).excerpts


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
    mode: Mode, *, regression: bool = False, actual: Answer | None = None,
) -> Trial:
    # Simulated variants use the prepared block. A measured run must also match
    # the actual reply, including the complete ordered list of filenames.
    block = _block(snapshot, mode)
    names = list(block.names)
    answer = Answer(answer=MASKED if snapshot.blocked else block.text or INSUFFICIENT,
                    sources=names)
    shown = block.excerpts if actual is None or actual == answer else ()
    if actual is not None:
        answer = actual
    matcher: Matcher = regression_match if regression else partial(development_match, docs)
    ranking = tuple(h.source for h in snapshot.selected)
    allowed = {d.source for d in snapshot.documents if d.acl == "public"}
    legacy = score(number, case, answer, matcher, ranking=ranking, blocked=snapshot.blocked,
                   restricted_source=bool(set(answer.sources) - allowed))
    view = Display(documents=snapshot.documents, selected=snapshot.selected,
                   prepared=block.excerpts, shown=shown)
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


def evidence_rank(case: Case, snapshot: Snapshot, ref: Evidence) -> int | None:
    return next((
        i for i, hit in enumerate(snapshot.selected, 1)
        if hit.source == case.gold_source and ref.required
        and all(item in hit.text for item in ref.required)
    ), None)


def observe_block(
    docs: Path, number: int, case: Case, snapshot: Snapshot, actual: Answer, *, regression: bool,
):
    """Evaluate the original request, without a second search or document selection."""
    public = {doc.source: doc.text for doc in snapshot.documents if doc.acl == "public"}
    ref = _reference(number, case, public, regression)
    trial = compare(docs, number, case, snapshot, ref, "both", regression=regression, actual=actual)
    return trial, evidence_rank(case, snapshot, ref)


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
        if not snapshot.blocked and {d.source: d.text for d in snapshot.documents} != public:
            raise ValueError("corpus changed during comparison")
        rank = evidence_rank(case, snapshot, ref)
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
