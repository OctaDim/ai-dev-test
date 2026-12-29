"""Validated local test runs. Only metrics are used for comparison and stdout."""

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import platform
import os
import re
import tempfile
from typing import IO, Annotated, Literal
from uuid import uuid4

from pydantic import Field, model_validator

from .measure import Profile
from .metrics import RefusalGroup, Score, Strict, Summary, Text, summarize


Dataset = Literal["regression", "development"]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
RUN_ID_PATTERN = r"^[0-9a-f]{32}$"
RunId = Annotated[str, Field(pattern=RUN_ID_PATTERN)]
RUNS = Path("eval/runs")


def may_record_reply(score: Score, answer: str, sources: list[str]) -> bool:
    from app.errors import INSUFFICIENT

    if score.restricted_source is not False or score.error not in (None, "no_reference"):
        return False
    return not score.blocked or (answer == INSUFFICIENT and not sources)


class Incomparable(Exception):
    pass


def fingerprint(paths: list[Path]) -> str:
    digest = sha256()
    for path in sorted(paths):
        digest.update(sha256(path.name.encode()).digest())
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


class Conditions(Strict):
    dataset: Dataset
    questions: Digest
    documents: Digest
    evaluator: Digest
    python: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")
    role: Literal["employee"] = "employee"
    mode: Literal["offline"] = "offline"
    criterion: Literal["historical", "reference_or_excerpt"]


def conditions(
    dataset: Dataset, questions: Path, docs: Path, *, historical: bool = False,
) -> Conditions:
    rubric = [
        path for path in Path(__file__).parent.glob("*.py")
        if historical or path.name != "historical.py"
    ]
    if historical:
        from .historical import require_original

        require_original(questions, docs)
        from tests import answers

        rubric.append(Path(answers.__file__))
    return Conditions(
        dataset=dataset,
        questions=fingerprint([questions]),
        documents=fingerprint(list(docs.glob("*.md"))),
        evaluator=fingerprint(rubric),
        python=platform.python_version(),
        criterion="historical" if historical else "reference_or_excerpt",
    )


class Difference(Strict):
    number: int
    rank_before: int | None
    rank_after: int | None
    passed_before: bool | None
    passed_after: bool | None


class Comparison(Strict):
    reference: RunId
    application: Digest
    chunk_size: int = Field(gt=0)
    cases: list[Difference]
    passed_delta: int
    hit_at_1_delta: int
    hit_at_3_delta: int
    mrr_delta: float | None
    improvements: list[int]
    regressions: list[int]
    refusal_regressions: dict[RefusalGroup, list[int]] = Field(default_factory=dict)


Comparisons = dict[Literal["baseline", "accepted"], Comparison]


class EvaluationContext(Strict):
    """Labels supplied by the test harness. These never authorize document access."""

    mode: Literal["offline", "model", "unknown"]
    role: Literal["employee", "hr"]


OFFLINE = EvaluationContext(mode="offline", role="employee")


class Report(Strict):
    cases: list[Score]
    summary: Summary
    # Older offline reports already record both labels in Conditions.
    context: EvaluationContext = Field(default=OFFLINE, exclude_if=lambda c: c == OFFLINE)

    @model_validator(mode="after")
    def check_counts(self) -> "Report":
        if not self.cases or [r.number for r in self.cases] != list(
            range(1, len(self.cases) + 1)
        ):
            raise ValueError("incomplete measurement")
        expected = summarize(self.cases)
        legacy_summary = "refusals" not in self.summary.model_fields_set
        if legacy_summary:
            expected = expected.model_copy(update={"refusals": {}})
        if self.summary != expected:
            raise ValueError("inconsistent summary")
        if self.context.mode == "offline" and self.summary.reviews:
            raise ValueError("offline report contains model decisions")
        return self


class PreviewChecks(Strict):
    original: bool | None
    first: bool | None
    whole: bool | None
    integrity: bool | None = None
    first_restored: bool | None
    first_unrestored: bool | None


class Preview(Strict):
    """Separate from the score of the answer actually returned by the app."""

    number: int = Field(gt=0)
    fragment_rank: int | None = Field(gt=0)
    before: Literal["all", "some", "none"] | None
    after: Literal["all", "some", "none"] | None
    checks: PreviewChecks


class Details(Strict):
    number: int = Field(gt=0)
    question: Text | None
    answer: Text | None
    expected: Text | None
    sources: list[Text]
    withheld: bool


class Run(Report):
    details: list[Details] | None = Field(default=None, repr=False, exclude_if=lambda v: v is None)
    run_id: RunId = Field(default_factory=lambda: uuid4().hex)
    created: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    conditions: Conditions
    application: Digest
    chunk_size: int = Field(gt=0)
    profile: Profile | None
    previews: list[Preview] | None = Field(default=None, exclude_if=lambda value: value is None)
    comparisons: Comparisons
    purpose: Literal["reproduction"] = "reproduction"
    hypothesis: Literal["same_offline_results"] = "same_offline_results"
    factor: Literal["none"] = "none"
    decision: Literal["pending"] = "pending"

    @property
    def incomplete(self) -> bool:
        return bool(
            self.summary.errors or (self.profile and self.profile.failed_requests)
        )

    @model_validator(mode="after")
    def check_profile(self) -> "Run":
        if self.context != OFFLINE:
            raise ValueError("incompatible reproduction context")
        if self.details is not None:
            for row, score in zip(self.details, self.cases, strict=True):
                if row.number != score.number:
                    raise ValueError("misaligned reply")
                if row.sources and row.answer is None:
                    raise ValueError("missing reply")
                if row.answer and not may_record_reply(score, row.answer, row.sources):
                    raise ValueError("unsafe reply")
        if self.previews is not None and [p.number for p in self.previews] != [
            case.number for case in self.cases
        ]:
            raise ValueError("misaligned source checks")
        if self.profile and len(self.profile.requests) != len(self.cases):
            raise ValueError("incomplete profile")
        return self


def compare(current: Report, previous: Run) -> Comparison:
    if current.context != previous.context:
        raise Incomparable
    if isinstance(current, Run) and (
        current.conditions != previous.conditions or current.chunk_size != previous.chunk_size
    ):
        raise Incomparable
    if len(current.cases) != len(previous.cases):
        raise Incomparable
    differences = []
    improvements = []
    regressions = []
    refusal_groups: tuple[RefusalGroup, ...] = ("denied", "missing")
    for old, new in zip(previous.cases, current.cases, strict=True):
        if old.group != new.group:
            raise Incomparable
        differences.append(
            Difference(
                number=new.number,
                rank_before=old.rank,
                rank_after=new.rank,
                passed_before=old.passed,
                passed_after=new.passed,
            )
        )
        if (
            (new.passed is True and old.passed is not True)
            or (new.rank is not None and (old.rank is None or old.rank > new.rank))
            or (old.restricted_source is True and new.restricted_source is False)
        ):
            improvements.append(new.number)
        if (
            (new.restricted_source is True and old.restricted_source is False)
            or (new.false_refusal and not old.false_refusal)
            or (new.blocked and not old.blocked)
            or (old.passed is True and new.passed is not True)
            or (old.rank is not None and (new.rank is None or new.rank > old.rank))
            or (old.error is None and new.error is not None)
        ):
            regressions.append(new.number)
    a, b = previous.summary, current.summary
    return Comparison(
        reference=previous.run_id,
        application=previous.application,
        chunk_size=previous.chunk_size,
        cases=differences,
        passed_delta=b.passed - a.passed,
        hit_at_1_delta=b.hit_at_1 - a.hit_at_1,
        hit_at_3_delta=b.hit_at_3 - a.hit_at_3,
        mrr_delta=None
        if a.mrr_at_10 is None or b.mrr_at_10 is None
        else b.mrr_at_10 - a.mrr_at_10,
        regressions=regressions,
        refusal_regressions={
            group: [i for i in regressions if current.cases[i - 1].group == group]
            for group in refusal_groups
        },
        improvements=improvements,
    )


def reference(run_id: str, expected: Conditions, chunk_size: int) -> Run:
    if not re.fullmatch(RUN_ID_PATTERN, run_id) or RUNS.is_symlink():
        raise Incomparable
    path = RUNS / (run_id + ".json")
    if path.is_symlink():
        raise Incomparable
    run = Run.model_validate_json(path.read_bytes())
    if (run.run_id != run_id or run.conditions != expected
            or run.chunk_size != chunk_size or run.incomplete):
        raise Incomparable
    return run


def write_verified(stream: IO[bytes], payload: bytes) -> None:
    """Check the actual temporary file against the validated export before publication."""
    stream.write(payload)
    stream.flush()
    os.fsync(stream.fileno())
    stream.seek(0)
    if stream.read(len(payload) + 1) != payload:
        raise OSError("incomplete or altered report")


def save(payload: str) -> None:
    run = Run.model_validate_json(payload)
    if RUNS.is_symlink() or RUNS.parent.is_symlink():
        raise ValueError("invalid destination")
    RUNS.mkdir(exist_ok=True, mode=0o700)
    # Publish the complete validated file without replacing any existing run.
    with tempfile.NamedTemporaryFile(dir=RUNS) as tmp:
        write_verified(tmp, run.model_dump_json().encode())
        os.link(tmp.name, RUNS / (run.run_id + ".json"))
