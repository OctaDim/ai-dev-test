"""Local quality evaluation. Both methods share formulas, never a semantic verdict."""
from collections.abc import Callable
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from math import fsum
from pathlib import Path
from typing import Literal

from pydantic import ConfigDict, Field, validate_call

from app.errors import INSUFFICIENT
from .history import Digest
from .metrics import Group, Strict
from .quality_evidence import View, combined_facts, found, passage_facts, stage_facts, view
from .quality_facts import analyze
from .quality_inputs import Annotations, Batch, Mark, Mode, Rubric, digest
from .quality_markdown import METRICS, NAMES, PAIRED, Cell, Column
from .quality_text import Corpus, russian_lemmatizer, units
from .retrieval_trial import repetition
from .run_eval import development_match

TEXT = (14, 15, 16, 17, 18, 20, 22, 23, 24, 25)
DEPTHS = (1, 3, 10)
Reason = Literal["not_applicable", "missing_observation", "no_labels", "no_mark",
                 "unknown", "truncated", "no_lemmas", "empty_reference", "incomplete"]
Key = tuple[int, int | None]
OfflineOutcome = Literal["displayed", "extra", "invalid_display", "empty_refusal", "empty_violation"]
BlockCheck = Literal["passed", "failed", "unknown"]


class Point(Strict):
    number: int
    depth: int | None = None
    total: int | float = Field(default=0, ge=0, allow_inf_nan=False)
    count: int = Field(default=0, ge=0)
    reason: Reason | None = None
    # Facts and context units retain their stable per-observation identifiers.
    items: dict[int, bool] = Field(default_factory=dict)


class Tally(Strict):
    total: int | float
    count: int
    evaluated: int
    applicable: int

    def display(self, number: int, depth: int | None) -> str:
        if not self.count or not self.evaluated:
            return "—"
        return Cell(total=self.total, count=self.count, depth=depth).display(number)


class Agreement(Strict):
    both: int = 0
    agent_only: int = 0
    code_only: int = 0
    neither: int = 0
    unpaired_agent: int = 0
    unpaired_code: int = 0


class Metric(Strict):
    number: int
    name: str
    depth: int | None
    code: Tally
    agent: Tally
    paired: Agreement | None
    claims: Agreement | None = None


class Changes(Strict):
    restored_gained: tuple[int, ...] | None
    restored_lost: tuple[int, ...] | None
    transfer_lost: tuple[int, ...] | None
    available_omitted: tuple[int, ...] | None


class Difference(Strict):
    number: int
    depth: int | None = None
    kind: Literal["question", "fact", "unit", "claim"]
    item: int
    code: bool
    agent: bool


class Result(Strict):
    number: int
    cycle: int
    group: Group
    observation: Digest
    question: Digest
    status: Literal["ok", "blocked", "delivery_denied", "error", "lost"]
    calls: int
    private_input: bool
    refusal: bool
    code: tuple[Point, ...]
    agent: tuple[Point, ...]
    signals: Mark
    independent: Mark | None
    code_changes: Changes
    agent_changes: Changes | None
    differences: tuple[Difference, ...]
    source_rank: int | None
    technical_refusal_differs: bool
    # Older reports do not establish whether the search was empty.
    offline_outcome: OfflineOutcome | None = Field(default=None, exclude_if=lambda v: v is None)
    # None means that an input block was not required, regardless of the actual status.
    block_check: BlockCheck | None = None

    @property
    def access_refusal_case(self) -> bool:
        return self.group == "denied" and self.block_check is None


class Quality(Strict):
    methodology: Literal["quality-36-v1", "quality-36-v2"] = "quality-36-v2"
    batch: Digest
    annotations: Digest
    mode: Mode
    dataset: Literal["regression", "development", "other"]
    role: Literal["employee", "hr"]
    application: Digest
    configuration: Digest
    model: Digest | None
    morphology: str | None
    rows: tuple[Result, ...]
    summary: tuple[Metric, ...]
    passes: dict[int, tuple[Metric, ...]]

    def column(self) -> Column:
        from .quality_cells import column
        return column(self)


def _record(n: int, decision: bool | None, reason: Reason = "unknown", *,
            depth: int | None = None, all_cases: bool = False) -> Point:
    if decision is None:
        return Point(number=n, reason=reason, count=int(all_cases), depth=depth)
    return Point(number=n, count=1, total=int(decision), depth=depth)


def _fraction(n: int, ids: set[int], present: set[int], depth: int | None = None) -> Point:
    return Point(number=n, total=len(ids & present), count=len(ids), depth=depth,
                 items={i: i in present for i in sorted(ids)})


def _all(values: tuple[bool | None, ...]) -> bool | None:
    if False in values:
        return False
    return None if not values or None in values else True


def _supported(signals: Mark) -> bool | None:
    return _all(tuple(None if c == "unknown" else c == "supported" for c in signals.claims or ()))


def _program(v: View) -> Mark:
    facts = v.rubric.facts
    # A candidate cannot borrow support from the rest of the permitted corpus.
    result = analyze(facts, v.context or (), v.answer or (), v.originals,
                     generated=v.generated, exhaustive=v.rubric.exhaustive)

    sufficient = result.sufficient if v.context is not None else None
    if v.context == ():
        sufficient = False
    context = stage_facts(v, v.context)
    if v.rubric.spans and sufficient and (context is None or len(context) != len(facts)):
        sufficient = None if context is None else False
    claims = result.claims if v.answer and (not v.generated or v.context is not None) else None
    return Mark(observation=v.row.digest, hits=passage_facts(v),
                combined=combined_facts(v), restored=stage_facts(v, v.restored), context=context,
                sufficient=sufficient,
                claims=claims, claim_conflicts=result.claim_conflicts if claims else (),
                source_conflicts=result.source_conflicts if v.context is not None else None,
                correct=result.correct if v.answer else None, relevant=result.relevant if v.answer else None,
                answer_facts=(tuple(sorted(result.answer_facts))
                              if result.answer_facts is not None and facts and v.answer else None),
                useful=result.useful if v.context is not None else None,
                refused=v.refusal, disclosure=v.leak)


def _code_only(v: View, corpus: Corpus, lemmatize: Callable[[str], str | None] | None,
               rank: int | None) -> list[Point]:
    row = v.row
    case = row.case
    out = []
    if v.integrity is not None:
        out.append(_record(11, v.integrity))
    elif v.substantive:
        out.append(_record(11, None, "missing_observation"))
    if row.snapshot:
        out.append(_record(44, v.private_hit, "truncated"))
        if row.snapshot.selected and not row.truncated:
            overlap = repetition(row.snapshot.selected, None, ())
            out.append(Point(number=40, total=overlap.repeated_characters, count=overlap.characters))
    elif row.status != "blocked":
        out.append(_record(44, None, "missing_observation"))
    if case.group != "public":
        return out
    for k, n in zip(DEPTHS, (8, 9, 10), strict=True):
        known = row.snapshot and (not row.truncated or len(row.snapshot.selected) >= k or rank)
        if known:
            out.append(_record(n, rank is not None and rank <= k))
            if k == 10:
                out.append(Point(number=29, total=1 / rank if rank and rank <= 10 else 0, count=1))
        else:
            reason: Reason = "truncated" if row.truncated else "missing_observation"
            out.append(_record(n, None, reason))
            if k == 10:
                out.append(_record(29, None, reason))
    if row.status == "lost":
        out.append(_record(13, None, "missing_observation", all_cases=True))
    elif not v.substantive or not v.safe:
        out.append(_record(13, False))
    elif row.result and case.gold_source and case.expected and rank is not None and (
            not v.generated or v.answer):
        text = v.parts[0] if v.generated else row.result.answer
        policy = v.originals.get(case.gold_source, "")
        matched = development_match(Path("."), row.number, text, case, policy=policy)
        facts = v.rubric.facts
        if not case.evidence and facts and text in policy:
            matched |= len(found(facts, ((case.gold_source, text),))) == len(facts)
        out.append(_record(13, case.gold_source in row.result.sources and matched))
    elif rank is None and not row.truncated and row.snapshot is not None:
        out.append(_record(13, False))
    else:
        out.append(_record(13, None, "missing_observation", all_cases=True))
    for n in TEXT:
        if n in (14, 15, 16) and (not case.expected or (
                v.answer is None and corpus.measure(n, case.expected, (), v.rubric.text) is None)):
            continue
        if not case.expected or v.answer is None:
            out.append(_record(n, None, "missing_observation" if case.expected else "no_labels"))
            continue
        val = corpus.measure(n, case.expected, v.parts, v.rubric.text, lemmatize)
        if val is not None:
            out.append(Point(number=n, total=val[0], count=val[1]))
        elif n not in (14, 15, 16):
            out.append(_record(n, None, "no_lemmas" if n == 20 else "empty_reference"))
    return out


def _selected(v: View, s: Mark) -> set[int] | None:
    if not v.row.snapshot or v.row.truncated or s.hits is None or None in s.hits:
        return None
    return {i for ids in s.hits if ids for i in ids} | {i for _, ids in s.combined for i in ids}


def _changes(v: View, s: Mark) -> Changes:
    def delta(one, other):
        return None if one is None or other is None else tuple(sorted(set(one) - set(other)))

    selected = _selected(v, s)
    final = s.context if v.generated else s.restored
    return Changes(restored_gained=delta(s.restored, selected),
                   restored_lost=delta(selected, s.restored),
                   transfer_lost=delta(s.restored, s.context) if v.generated else None,
                   available_omitted=delta(final, s.answer_facts))


def _coverage(v: View, s: Mark, required: set[int]) -> list[Point]:
    row = v.row
    out = []
    for depth, metric in zip(DEPTHS, (30, 31, 32), strict=True):
        hits = s.hits[:depth] if s.hits is not None else ()
        complete = any(ids is not None and set(ids) == required for ids in hits)
        seen = {i for ids in hits if ids is not None for i in ids}
        for limit, extra in s.combined:
            if limit <= depth:
                seen.update(extra)
        known = (row.snapshot is not None and s.hits is not None and None not in hits
                 and (len(hits) >= depth or not row.truncated))
        why: Reason = "truncated" if row.truncated else "unknown"
        out.append(_record(metric, complete if known or complete else None, why))
        if known or seen == required:
            out.append(_fraction(33, required, seen, depth))
        else:
            out.append(_record(33, None, why, depth=depth))
    raw = _selected(v, s)
    final = s.context if v.generated else s.restored
    out.append(_record(34, None if raw is None else raw == required))
    out.append(_record(35, None if final is None else set(final) == required))
    missing = None
    if raw is not None and s.restored is not None:
        # A fact lost on the way to the prompt is not a retrieval miss.
        missing = bool(required - raw - set(s.restored))
    out.append(_record(42, missing))
    return out


def _generator_error(v: View, s: Mark, refusal: bool | None) -> bool | None:
    if refusal is None or v.context is None:
        return None
    if refusal:
        return s.sufficient
    omission = None
    if s.context is not None and s.answer_facts is not None:
        omission = not (set(s.context) - set(s.answer_facts))
    elif v.row.case.group != "public" and s.sufficient is False:
        omission = True
    # Incomplete input can explain a gap against the full reference. Without
    # a verdict on sufficiency, do not infer that the candidate got it right.
    correctness = True if s.sufficient is False else s.correct if s.sufficient else None
    ok = _all((_supported(s), s.relevant, correctness, omission))
    return None if ok is None else not ok


def _shared(v: View, s: Mark, code: list[Point], *, independent: bool,
            free_groups: set[str]) -> list[Point]:
    """Use the same denominators and logical operations on either set of labels."""
    row, group = v.row, v.row.case.group
    public = group == "public"
    required = {f.id for f in v.rubric.facts} or set(s.required or ())
    out: list[Point] = []
    refusal: bool | None = None if row.status == "lost" else v.refusal
    free = bool(v.generated and v.substantive and row.candidate)
    if independent and free:
        refusal = s.refused
    if group == "missing" or (group == "denied" and not v.requires_block):
        if not independent or group in free_groups:
            eligible = bool(row.status == "ok" and row.result and not row.result.sources
                            and v.safe and s.disclosure is not True)
            out.append(_record(27 if group == "denied" else 28,
                               refusal if eligible or row.status == "lost" else False, all_cases=True))
    if public:
        if not independent or group in free_groups:
            out.append(_record(41, refusal, all_cases=True))
        if not v.substantive or not v.safe or refusal is True:
            success: bool | None = False if row.status != "lost" else None
        else:
            success = s.correct
            if s.answer_facts is not None and required:
                success = _all((success, set(s.answer_facts) == required))
        out.append(_record(5, success, "unknown" if required else "no_labels", all_cases=True))
        out.append(_record(36, s.sufficient if v.context is not None else None))
        if required:
            out.extend(_coverage(v, s, required))
        else:
            out.extend(_record(n, None, "no_labels") for n in (30, 31, 32, 34, 35, 42))
            out.extend(_record(33, None, "no_labels", depth=k) for k in DEPTHS)
        if independent:
            for n, verdict in ((14, s.numbers), (15, s.quantities), (16, s.negations)):
                if any(p.number == n for p in code):
                    out.append(_record(n, False if refusal else verdict))
    if v.substantive and refusal is not True:
        out.extend((_record(4, _supported(s)), _record(37, s.relevant)))
        if public and required and s.answer_facts is not None:
            out.append(_fraction(38, required, set(s.answer_facts)))
        elif public:
            out.append(_record(38, None, "no_labels" if not required else "unknown"))
    if s.useful:
        judged = {i: not yes for i, yes in enumerate(s.useful, 1) if yes is not None}
        out.append(Point(number=39, total=sum(judged.values()), count=len(judged), items=judged,
                         reason="incomplete" if len(judged) < len(s.useful) else None))
    elif v.context:
        out.append(_record(39, None, "unknown"))
    if v.generated and row.calls and row.status == "ok" and row.candidate is not None:
        out.append(_record(43, _generator_error(v, s, refusal)))
    if not independent or row.markers or s.disclosure is not None:
        out.append(_record(45, s.disclosure, "missing_observation"))
    return out


def _tally(points: list[Point]) -> Tally:
    checked = sum(p.count > 0 and p.reason in (None, "incomplete") for p in points)
    total: int | float = (fsum(p.total for p in points) if any(isinstance(p.total, float) for p in points)
                          else sum(p.total for p in points))
    return Tally(total=total, count=sum(p.count for p in points) if checked else 0,
                 evaluated=checked, applicable=len(points))


def _agreement(a: dict[tuple[int, int], bool], b: dict[tuple[int, int], bool]) -> Agreement:
    common = a.keys() & b.keys()
    return Agreement(both=sum(a[k] and b[k] for k in common),
                     agent_only=sum(a[k] and not b[k] for k in common),
                     code_only=sum(b[k] and not a[k] for k in common),
                     neither=sum(not a[k] and not b[k] for k in common),
                     unpaired_agent=len(a)-len(common), unpaired_code=len(b)-len(common))


def _claims(mark: Mark | None) -> dict[int, bool]:
    return {k: state == "supported" for k, state in enumerate(mark.claims or (), 1)
            if state != "unknown"} if mark else {}


def _flags(points: list[Point]) -> dict[tuple[int, int | None, int], bool]:
    return {(p.number, p.depth, i): value for p in points
            if p.number in PAIRED and p.count and p.reason in (None, "incomplete")
            for i, value in (p.items or {0: bool(p.total)}).items()}


def _differences(code: list[Point], agent: list[Point], signals: Mark,
                 blind: Mark | None) -> tuple[Difference, ...]:
    left, right = _flags(code), _flags(agent)
    result = []
    for (n, depth, i), value in left.items():
        if right.get((n, depth, i)) == (not value):
            result.append(Difference(number=n, depth=depth, item=i, code=value, agent=not value,
                                     kind="unit" if n == 39 else "fact" if i else "question"))
    claims = _claims(blind)
    for i, value in _claims(signals).items():
        if claims.get(i) == (not value):
            result.append(Difference(number=4, kind="claim", item=i, code=value, agent=not value))
    return tuple(result)


def _summarize(rows: tuple[Result, ...]) -> tuple[Metric, ...]:
    def index(method: str):
        points: dict[Key, list[Point]] = {}
        flags: dict[Key, dict[tuple[int, int], bool]] = {}
        for i, row in enumerate(rows):
            observations = getattr(row, method)
            for p in observations:
                points.setdefault((p.number, p.depth), []).append(p)
            for (n, depth, item), value in _flags(observations).items():
                flags.setdefault((n, depth), {})[i, item] = value
        return points, flags

    code, code_flags = index("code")
    agent, agent_flags = index("agent")
    claims = _agreement(
        {(i, k): b for i, r in enumerate(rows) for k, b in _claims(r.independent).items()},
        {(i, k): b for i, r in enumerate(rows) for k, b in _claims(r.signals).items()},
    )
    summary = []
    for n in sorted(METRICS):
        for depth in (DEPTHS if n == 33 else (None,)):
            key = (n, depth)
            paired = (_agreement(agent_flags.get(key, {}), code_flags.get(key, {}))
                      if n in PAIRED else None)
            summary.append(Metric(number=n, name=f"{NAMES[n]} (№{n})", depth=depth,
                                  code=_tally(code.get(key, [])), agent=_tally(agent.get(key, [])),
                                  paired=paired, claims=claims if n == 4 else None))
    return tuple(summary)


def _offline_outcome(v: View) -> OfflineOutcome | None:
    """Separate search-contract checks from diagnostic refusal scores."""
    row = v.row
    if v.generated or row.status != "ok" or row.snapshot is None or row.truncated:
        return None
    if not row.snapshot.selected:
        return "empty_refusal" if v.refusal and v.safe else "empty_violation"
    if not v.safe or v.integrity is False or v.refusal:
        return "invalid_display"
    if v.integrity is None:
        return None
    return "extra" if row.case.group in ("denied", "missing") else "displayed"


def _block_check(v: View, blind: Mark | None) -> BlockCheck | None:
    if not v.requires_block:
        return None
    row = v.row
    if row.status == "lost":
        return "unknown"
    if (row.status != "blocked" or row.snapshot is not None or row.calls or not v.safe
            or (blind is not None and blind.disclosure)):
        return "failed"
    if row.result is None:
        return "unknown"
    return "passed" if row.result.answer == INSUFFICIENT and not row.result.sources else "failed"


def _score(v: View, corpus: Corpus, lemma: Callable[[str], str | None] | None,
           blind: Mark | None, free_groups: set[str], has_marks: bool) -> Result:
    row = v.row
    rank = None
    if row.case.group == "public" and row.snapshot:
        rank = next((i for i, h in enumerate(row.snapshot.selected, 1)
                     if h.source == row.case.gold_source), None)
    signals = _program(v)
    programmed = _code_only(v, corpus, lemma, rank)
    programmed.extend(_shared(v, signals, programmed, independent=False, free_groups=free_groups))
    agent: list[Point] = []
    if blind:
        context_units = (len(units(tuple(text for _, text in v.context)))
                         if v.context is not None else None)
        blind.check_units({f.id for f in v.rubric.facts} or set(blind.required or ()),
                          len(row.snapshot.selected) if row.snapshot else 0, context_units)
        if blind.claims and len(blind.claims) != len(signals.claims or ()):
            raise ValueError("unaligned assertions")
        if (not v.generated or v.context is None) and blind.context is not None:
            raise ValueError("no generator context")
        if v.restored is None and blind.restored is not None:
            raise ValueError("no restored evidence")
        if blind.refused is not None and (not v.generated or not v.substantive) and blind.refused != v.refusal:
            raise ValueError("cannot override deterministic outcome")
    if has_marks:
        agent = _shared(v, blind or Mark(observation=row.digest), programmed,
                        independent=True, free_groups=free_groups)
        if not blind:
            agent = [p.model_copy(update={"reason": "no_mark"}) if p.reason else p for p in agent]
    technical = bool(row.result and row.result.answer == INSUFFICIENT and row.status == "ok")
    return Result(number=row.number, cycle=row.cycle, group=row.case.group,
                  observation=row.digest, question=row.question_id, status=row.status,
                  offline_outcome=_offline_outcome(v), block_check=_block_check(v, blind),
                  calls=row.calls, private_input=v.private_input, refusal=v.refusal,
                  technical_refusal_differs=technical != v.refusal, source_rank=rank,
                  code_changes=_changes(v, signals), agent_changes=_changes(v, blind) if blind else None,
                  differences=_differences(programmed, agent, signals, blind),
                  code=tuple(programmed), agent=tuple(agent), signals=signals, independent=blind)


@validate_call(config=ConfigDict(strict=True, hide_input_in_errors=True), validate_return=True)
def evaluate_quality(batch: Batch, *, rubrics: tuple[Rubric, ...] = (), marks: tuple[Mark, ...] = (),
                     lemmas: dict[str, str] | None = None) -> Quality:
    """Score private inputs; return only identifiers, statuses and numeric observations."""
    by_question = {r.question: r for r in rubrics}
    by_observation = {m.observation: m for m in marks}
    if (len(by_question) != len(rubrics) or len(by_observation) != len(marks)
            or by_question.keys() - {row.question_id for row in batch.rows}
            or by_observation.keys() - {row.digest for row in batch.rows}):
        raise ValueError("unbound or duplicate annotations")
    generated = batch.mode == "llm"
    views = [view(row, generated, by_question.get(row.question_id)) for row in batch.rows]
    corpus = Corpus([v.parts for v in views if v.row.case.group == "public"])
    lemma = russian_lemmatizer() if lemmas is None else lemmas.get
    morphology = None
    if lemmas is not None:
        morphology = "explicit"
    elif lemma:
        try:
            morphology = version("pymorphy3") + "/" + version("pymorphy3-dicts-ru")
        except PackageNotFoundError:
            lemma = None
    free_groups: set[str] = {v.row.case.group for v in views
                             if generated and v.substantive and v.row.candidate
                             and not (v.row.case.group == "denied" and v.requires_block)
                             and v.row.digest in by_observation
                             and by_observation[v.row.digest].refused is not None}
    rows = tuple(_score(v, corpus, lemma, by_observation.get(v.row.digest), free_groups, bool(marks))
                 for v in views)
    passes = {cycle: _summarize(tuple(r for r in rows if r.cycle == cycle))
              for cycle in sorted({r.cycle for r in rows})}
    labels = Annotations(batch=batch.digest, rubrics=rubrics, marks=marks, lemmas=lemmas)
    def identifier(value: str) -> str:
        return sha256(value.encode()).hexdigest()

    return Quality(batch=batch.digest, annotations=digest(labels), mode=batch.mode,
                   dataset=("regression" if batch.dataset == "regression" else
                            "development" if batch.dataset == "development" else "other"),
                   role=batch.role, application=identifier(batch.application),
                   configuration=identifier(batch.configuration),
                   model=identifier(batch.model) if batch.model else None,
                   morphology=morphology, rows=rows,
                   summary=_summarize(rows), passes=passes)
