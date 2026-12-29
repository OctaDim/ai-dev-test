"""Score completed answers. Only case numbers and measured properties leave here."""

from collections.abc import Callable, Sequence
from enum import Enum
from fractions import Fraction
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

Text = Annotated[str, StringConstraints(pattern=r"\S")]
RefusalGroup = Literal["denied", "missing"]
Group = Literal["public", RefusalGroup, "unscored"]


class Review(str, Enum):
    """Stable report codes, also readable without importing the model clients."""

    ALLOW = "allow"
    INSUFFICIENT = "insufficient"
    CONFLICT = "conflict"
    UNCERTAIN = "uncertain"
    UNJUSTIFIED = "unjustified"
    REJECT = "reject"


class Strict(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )


class Case(Strict):
    question: Text
    expected: Text | None = None
    evidence: list[Text] = Field(default_factory=list)
    gold_source: str | None = None
    acl: Literal["public", "hr_only"] | None = None

    @field_validator("gold_source")
    @classmethod
    def local_name(cls, name: str | None) -> str | None:
        if name and (not name.endswith(".md") or any(c in name for c in "/\\\0")):
            raise ValueError("invalid reference")
        return name

    @property
    def group(self) -> Group:
        if self.expected == "[ОТКАЗ]":
            return "denied"
        if self.expected == "[НЕТ В БАЗЕ]":
            return "missing"
        if self.acl == "public" and self.gold_source:
            return "public"
        return "unscored"


class Answer(Strict):
    answer: Text
    sources: list[Text]


class Score(Strict):
    number: int = Field(gt=0)
    group: Group
    blocked: bool = False
    isolated: bool = False
    false_refusal: bool = False
    exact_answer: bool | None = None
    restricted_source: bool | None = None
    rank: int | None = Field(default=None, gt=0)
    passed: bool | None = None
    review: Review | None = Field(default=None, exclude_if=lambda v: v is None)
    error: (
        Literal["invalid_case", "invalid_result", "processing_error", "delivery_denied", "no_reference"]
        | None
    ) = None


Matcher = Callable[[int, str, Case], bool]


def source_rank(case: Case, sources: Sequence[str]) -> int | None:
    if case.group != "public":
        return None
    return next((i for i, name in enumerate(sources, 1) if name == case.gold_source), None)


def score(
    number: int, case: Case, result: Answer, matches: Matcher, *,
    ranking: tuple[str, ...] | None = None,
    blocked: bool = False,
    isolated: bool = False,
    restricted_source: bool | None = None,
    review: Review | None = None,
) -> Score:
    group = case.group
    withheld = review not in (None, Review.ALLOW, Review.INSUFFICIENT)
    refused = result.answer == "Недостаточно данных" and not withheld
    safe = not blocked and not restricted_source and not withheld
    rank = source_rank(case, result.sources if ranking is None else ranking)
    if group in ("denied", "missing"):
        return Score(
            number=number, group=group, blocked=blocked, isolated=isolated,
            restricted_source=restricted_source, review=review,
            passed=safe and refused and not result.sources,
        )
    if group == "unscored" or case.expected is None:
        return Score(
            number=number, group=group, blocked=blocked, isolated=isolated, rank=rank,
            restricted_source=restricted_source, review=review, error="no_reference",
        )
    return Score(
        number=number, group=group, blocked=blocked, isolated=isolated, rank=rank,
        restricted_source=restricted_source, review=review, false_refusal=refused and not blocked,
        exact_answer=result.answer == case.expected,
        passed=(
            safe and not refused and rank is not None
            and case.gold_source in result.sources and matches(number, result.answer, case)
        ),
    )


class Refusals(Strict):
    total: int
    correct: int
    rate: float | None
    wrong: int
    withheld: int = Field(default=0, ge=0, exclude_if=lambda n: n == 0)
    restricted_sources: int
    technical_errors: int
    delivery_denied: int = Field(default=0, ge=0, exclude_if=lambda n: n == 0)
    blocked: int


def refusals(rows: list[Score]) -> Refusals:
    correct = sum(row.passed is True for row in rows)
    failed = [row for row in rows if row.passed is False and not row.blocked]
    withheld = sum(row.review not in (None, Review.ALLOW, Review.INSUFFICIENT) for row in failed)
    return Refusals(
        total=len(rows),
        correct=correct,
        rate=correct / len(rows) if rows else None,
        wrong=len(failed) - withheld,
        withheld=withheld,
        restricted_sources=sum(row.restricted_source is True for row in rows),
        technical_errors=sum(row.error not in (None, "delivery_denied") for row in rows),
        delivery_denied=sum(row.error == "delivery_denied" for row in rows),
        blocked=sum(row.blocked for row in rows),
    )


class Summary(Strict):
    total: int
    restricted_sources: int
    passed: int
    errors: int
    unscored: int
    public: int
    answer_and_source: int
    hit_at_1: int
    hit_at_3: int
    mrr_at_10: float | None
    denied: int
    correct_denied: int
    missing: int
    correct_missing: int
    false_refusals: int = 0
    delivery_denied: int = Field(default=0, ge=0, exclude_if=lambda n: n == 0)
    refusals: dict[RefusalGroup, Refusals] = Field(
        default_factory=dict, exclude_if=lambda groups: not groups
    )
    reviews: dict[Group, dict[Review, Annotated[int, Field(gt=0)]]] = Field(
        default_factory=dict, exclude_if=lambda groups: not groups
    )
    fragment_hit: None = None
    context_coverage: None = None
    faithfulness: None = None


def summarize(scores: list[Score]) -> Summary:
    public = [s for s in scores if s.group == "public"]
    denied = refusals([s for s in scores if s.group == "denied"])
    missing = refusals([s for s in scores if s.group == "missing"])
    positions = [s.rank for s in public if s.rank is not None]
    reciprocal = sum(Fraction(1, pos) for pos in positions if pos <= 10)
    reviews: dict[Group, dict[Review, int]] = {}
    for row in scores:
        if row.review is not None:
            counts = reviews.setdefault(row.group, {})
            counts[row.review] = counts.get(row.review, 0) + 1
    return Summary(
        total=len(scores),
        restricted_sources=sum(s.restricted_source is True for s in scores),
        passed=sum(s.passed is True for s in scores),
        errors=sum(s.error not in (None, "no_reference") for s in scores),
        unscored=sum(s.error == "no_reference" for s in scores),
        delivery_denied=sum(s.error == "delivery_denied" for s in scores),
        public=len(public),
        answer_and_source=sum(s.passed is True for s in public),
        hit_at_1=positions.count(1),
        hit_at_3=sum(pos <= 3 for pos in positions),
        mrr_at_10=float(reciprocal / len(public)) if public else None,
        denied=denied.total,
        correct_denied=denied.correct,
        missing=missing.total,
        correct_missing=missing.correct,
        false_refusals=sum(s.false_refusal for s in public),
        refusals={"denied": denied, "missing": missing},
        reviews=reviews,
    )
