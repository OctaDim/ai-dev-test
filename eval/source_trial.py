"""Offline comparison on one frozen retrieval. No model, console or result file."""

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, Field, validate_call

from app.access import AccessContext, Document, Fragment
from app.context import Excerpt
from app.sources import Snapshot as Snapshot, SourceBlock, source_block
from app.ingest import iter_fragments, load_docs
from app.judge import Candidate
from app.llm import Prompt
from app.rag import INSUFFICIENT
from app.safety import MASKED, blocks_query
from app.retriever import DEFAULT_TOP_K, Retriever, Search
from .measure import Phase, measure
from .metrics import Answer, Case, Matcher, Score, Strict, Text, score
from .run_eval import answer_matcher, load_cases
from .source_checks import Check, Display, Evidence, assess

Mode = Literal["raw", "sentences", "tables", "both"]
# Pair the generator prompt with its raw answer or the actual input to the judge.
ModelInputs = tuple[Prompt, Candidate | Text]
MODES: tuple[Mode, ...] = ("raw", "sentences", "tables", "both")
STRICT = ConfigDict(strict=True, hide_input_in_errors=True)


class Trial(Strict):
    score: Score
    block: Check
    # Existing evidence coverage differs from the dataset answer rubric.
    first_raw: bool | None
    first_unrestored: bool | None = None
    first_restored: bool | None = None
    generated_match: bool | None = None


@validate_call(config=STRICT)
def retrieve(
    docs: Path, question: str, *, on_isolation: Callable[[], None] | None = None,
) -> Snapshot:
    request = Search(query=question, k=DEFAULT_TOP_K)
    if blocks_query(request.query):
        return Snapshot(documents=(), selected=(), blocked=True)
    raw = load_docs(docs, context=AccessContext(role="employee"), on_isolation=on_isolation)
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
    mode: Mode, *, historical: bool = False, actual: Answer | None = None,
    model_inputs: ModelInputs | None = None,
    isolated: bool = False,
) -> Trial:
    # Simulated variants use the prepared block. A measured run must also match
    # the actual reply, including the complete ordered list of filenames.
    block = _block(snapshot, mode)
    names = list(block.names)
    answer = Answer(answer=MASKED if snapshot.blocked else block.text or INSUFFICIENT,
                    sources=names)
    generator = None
    judge: tuple[Excerpt, ...] | Literal["disabled"] | None = None
    generated = None
    if model_inputs is not None:
        if actual is None:
            raise ValueError("model input requires an observed reply")
        prompt, candidate = model_inputs
        expected = Prompt(question=case.question, fragments=block.fragments)
        generator = block.excerpts if prompt == expected else ()
        if isinstance(candidate, Candidate):
            generated = candidate.answer
            judge = block.excerpts if candidate == Candidate.build(expected, generated) else ()
        else:
            generated = candidate
            judge = "disabled"
        answer = Answer(answer=generated + "\n\n" + block.text, sources=names)
    shown = block.excerpts if actual is None or actual == answer else ()
    if actual is not None:
        answer = actual
    matcher = answer_matcher(docs, historical=historical).for_snapshot(snapshot)
    ranking = tuple(h.source for h in snapshot.selected)
    allowed = {d.source for d in snapshot.documents if d.acl == "public"}
    result_score = score(
        number, case, answer, matcher, ranking=ranking, blocked=snapshot.blocked, isolated=isolated,
        restricted_source=bool(set(answer.sources) - allowed),
    )
    view = Display(
        documents=snapshot.documents, selected=snapshot.selected, prepared=block.excerpts,
        shown=shown, llm=model_inputs is not None, generator=generator, judge=judge,
    )
    result = assess(case, label, view, result_score.passed)
    first_raw = None
    if case.group == "public" and label.required:
        first_raw = bool(
            snapshot.selected and snapshot.selected[0].source == case.gold_source
            and all(item in snapshot.selected[0].text for item in label.required)
        )
    before, after = _first_hit_scores(snapshot, mode, case, number, matcher)
    generated_match = None
    if generated is not None and result.integrity and case.group == "public" and case.expected is not None:
        generated_match = case.gold_source in names and matcher(number, generated, case)
    return Trial(score=result_score, block=result, first_raw=first_raw, generated_match=generated_match,
                 first_unrestored=before, first_restored=after)


class Observation(Strict):
    variants: dict[Mode, Trial]
    costs: dict[Mode, Phase]
    evidence_rank: int | None


def _reference(
    number: int, case: Case, public: dict[str, str], *, historical: bool = False,
) -> Evidence:
    if case.group != "public" or not case.expected or not case.gold_source:
        return Evidence()
    required = tuple(case.evidence)
    if historical:
        from .historical import marked_passages

        required = marked_passages(number, case, public)
    return Evidence(required=required, literal=case.expected)


def evidence_rank(case: Case, snapshot: Snapshot, ref: Evidence) -> int | None:
    return next((
        i for i, hit in enumerate(snapshot.selected, 1)
        if hit.source == case.gold_source and ref.required
        and all(item in hit.text for item in ref.required)
    ), None)


@validate_call(config=STRICT)
def observe_block(
    docs: Path, number: int, case: Case, snapshot: Snapshot, actual: Answer, *,
    historical: bool = False, model_inputs: ModelInputs | None = None,
    isolated: bool = False,
):
    """Evaluate the original request, without a second search or document selection."""
    public = {doc.source: doc.text for doc in snapshot.documents if doc.acl == "public"}
    ref = _reference(number, case, public, historical=historical)
    trial = compare(docs, number, case, snapshot, ref, "both", historical=historical,
                    actual=actual, model_inputs=model_inputs, isolated=isolated)
    return trial, evidence_rank(case, snapshot, ref)


@validate_call(config=STRICT)
def experiment(
    docs: Path, questions: Path, *, profile: bool = False, historical: bool = False,
) -> list[Observation]:
    """Compare structured previews, retaining only anonymous per-case outcomes."""
    if docs.is_symlink() or questions.is_symlink() or not docs.is_dir():
        raise ValueError("invalid dataset")
    if historical:
        from .historical import require_original

        require_original(questions, docs)
    if (questions.absolute() == Path("eval/questions.jsonl").absolute()
            and docs.absolute() != Path("data/docs").absolute()):
        raise ValueError("wrong reference corpus")
    cases = load_cases(questions, docs)
    context = AccessContext(role="employee")
    public = {d["source"]: d["text"] for d in load_docs(docs, context=context)}
    records = []
    isolated: bool

    def mark_isolation() -> None:
        nonlocal isolated
        isolated = True

    for number, case in enumerate(cases, 1):
        if case is None:
            raise ValueError("invalid evaluation case")
        isolated = False
        snapshot = retrieve(docs, case.question, on_isolation=mark_isolation)
        ref = _reference(number, case, public, historical=historical)
        if not snapshot.blocked and {d.source: d.text for d in snapshot.documents} != public:
            raise ValueError("corpus changed during comparison")
        rank = evidence_rank(case, snapshot, ref)
        variants: dict[Mode, Trial] = {}
        costs: dict[Mode, Phase] = {}
        for mode in MODES:
            variants[mode] = compare(docs, number, case, snapshot, ref, mode,
                                     historical=historical, isolated=isolated)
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
    unscored_integrity: Tally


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
        unscored_integrity=tally([
            t.block.integrity for t in trials if t.score.error == "no_reference"
        ]),
    )
