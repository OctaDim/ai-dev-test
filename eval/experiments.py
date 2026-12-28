"""Post-hoc comparison for fixed generator candidates. No text or model calls."""
from typing import Literal, Self

from pydantic import ConfigDict, model_validator, validate_call

from .history import RunId
from .judge_diagnostics import Context, Diagnostic
from .metrics import Strict

Verdict = Literal["agree", "false_allow", "false_reject", "wrong_refusal_review"]


class AnswerChecks(Strict):
    # The first three refer only to what was supplied to the model.
    supported: bool | None
    relevant: bool | None
    complete: bool | None
    correct: bool | None
    overall: bool | None


class BlindAssessment(Strict):
    candidate_id: RunId
    answerable: bool | None
    context: Context
    refused: bool
    checks: AnswerChecks | None

    @model_validator(mode="after")
    def check_kind(self) -> Self:
        if self.refused != (self.checks is None):
            raise ValueError("expected answer checks only for a substantive answer")
        return self


class RecordedReview(Strict):
    candidate_id: RunId
    diagnostic: Diagnostic | None


class Comparison(Strict):
    candidate_id: RunId
    retrieval_miss: bool | None = None
    answer_error: bool | None = None
    context_agrees: bool | None = None
    decision: Verdict | None = None


def _all_true(*facts: bool | None) -> bool | None:
    if False in facts:
        return False
    return None if None in facts else True


def _decision(mark: BlindAssessment, outcome: str, admissible: bool | None) -> Verdict | None:
    if outcome == "uncertain":
        return None
    if mark.refused:
        if outcome in ("allow", "reject"):
            raise ValueError("answer review attached to refusal")
        if mark.context not in ("sufficient", "insufficient"):
            return None
        # A validated conflict also requires an unjustified refusal. The
        # disagreement about conflicting sources belongs in context_agrees.
        justified = outcome == "insufficient"
        return "agree" if justified == (mark.context == "insufficient") else "wrong_refusal_review"
    if outcome == "unjustified":
        raise ValueError("refusal review attached to answer")
    if admissible is None:
        return None
    if (outcome == "allow") == admissible:
        return "agree"
    return "false_reject" if admissible else "false_allow"


def _compare(mark: BlindAssessment, review: Diagnostic | None) -> Comparison:
    sufficient = {"sufficient": True, "insufficient": False}.get(mark.context)
    miss = not sufficient if mark.answerable and sufficient is not None else None

    # Do not hold the working judge responsible for facts outside its input.
    checks = mark.checks
    admissible = None
    if checks is None:
        answer_error = sufficient
    else:
        admissible = _all_true(False if mark.context == "contradictory" else sufficient,
                               checks.supported, checks.relevant, checks.complete)
        correct = _all_true(admissible, checks.correct, checks.overall)
        answer_error = None if correct is None else not correct

    agrees = None
    decision = None
    if review and review.failure == "none":
        if mark.context != "unverifiable" and review.context is not None:
            agrees = mark.context == review.context
        decision = _decision(mark, review.outcome, admissible)
    return Comparison(candidate_id=mark.candidate_id, retrieval_miss=miss,
                      answer_error=answer_error, context_agrees=agrees, decision=decision)


@validate_call(config=ConfigDict(strict=True, hide_input_in_errors=True), validate_return=True)
def compare_reviews(
    assessments: tuple[BlindAssessment, ...], reviews: tuple[RecordedReview, ...],
) -> tuple[Comparison, ...]:
    """Compare one variant at a time. Bind IDs before hiding order and decisions."""
    by_id = {row.candidate_id: row.diagnostic for row in reviews}
    if not assessments or len(by_id) != len(reviews) or len(by_id) != len(assessments):
        raise ValueError("empty or unpaired comparison")
    if set(by_id) != {mark.candidate_id for mark in assessments}:
        raise ValueError("mismatched candidates")
    return tuple(_compare(mark, by_id[mark.candidate_id]) for mark in assessments)
