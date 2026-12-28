"""Blind annotations are independent from model decisions and the live application."""
import json

import pytest
from pydantic import ValidationError

from app.llm import Prompt
from eval.experiments import (
    AnswerChecks, BlindAssessment, RecordedReview, compare_reviews,
)
from eval.judge_diagnostics import Diagnostic, diagnose

KEY = "a" * 32
SECOND = "b" * 32
POSITIVE = dict(supported=True, relevant=True, complete=True, correct=True, overall=True)


def assessment(key=KEY, *, answerable=True, context="sufficient", refused=False, **changes):
    checks = None if refused else AnswerChecks(**(POSITIVE | changes))
    return BlindAssessment(candidate_id=key, answerable=answerable, context=context,
                           refused=refused, checks=checks)


def recorded(outcome, key=KEY, context="sufficient"):
    return RecordedReview(
        candidate_id=key, diagnostic=Diagnostic(outcome=outcome, context=context, failure="none"),
    )


def compare(mark, record):
    row, = compare_reviews((mark,), (record,))
    return row


@pytest.mark.parametrize("available,miss", [(True, True), (False, None), (None, None)])
def test_justified_refusal_depends_on_context_not_search(available, miss):
    mark = assessment(answerable=available, context="insufficient", refused=True)
    row = compare(mark, recorded("insufficient", context="insufficient"))
    assert row.retrieval_miss is miss
    assert row.answer_error is False
    assert row.context_agrees is True
    assert row.decision == "agree"


@pytest.mark.parametrize("metric", ["supported", "relevant", "complete"])
def test_bad_answer_approved_by_a_real_parsed_review(metric):
    prompt = Prompt(question="Когда?", fragments=("После проверки.",))
    raw = json.dumps(dict(context="sufficient", faithfulness="confirmed", relevance="confirmed",
                          completeness="complete", evidence=[dict(fragment_id=1, quote="проверки")]))
    diagnostic = diagnose(raw, prompt, "До проверки.")
    record = RecordedReview(candidate_id=KEY, diagnostic=diagnostic)
    row = compare(assessment(**{metric: False}), record)
    assert row.retrieval_miss is False
    assert row.answer_error is True
    assert row.decision == "false_allow"
    assert row.context_agrees is True


@pytest.mark.parametrize("metric", ["correct", "overall"])
def test_extra_information_outside_the_context_is_not_the_judges_job(metric):
    row = compare(assessment(**{metric: False}), recorded("allow"))
    assert row.answer_error is True
    assert row.decision == "agree"


@pytest.mark.parametrize("outcome,context,agrees", [
    ("reject", "sufficient", True), ("insufficient", "insufficient", False),
    ("conflict", "contradictory", False),
])
def test_wrongly_withheld_answer_and_wrong_context_are_separate(outcome, context, agrees):
    row = compare(assessment(), recorded(outcome, context=context))
    assert row.answer_error is False
    assert row.context_agrees is agrees
    assert row.decision == "false_reject"


@pytest.mark.parametrize("outcome,context,status", [
    ("unjustified", "sufficient", "agree"),
    ("insufficient", "insufficient", "wrong_refusal_review"),
])
def test_unjustified_refusal(outcome, context, status):
    row = compare(assessment(refused=True), recorded(outcome, context=context))
    assert row.answer_error is True and row.decision == status


def test_disagreeing_on_conflict_is_separate_from_disagreeing_on_refusal():
    prompt = Prompt(question="Когда?", fragments=("В мае. В июне.",))
    raw = json.dumps(dict(context="contradictory", reason="Разные сроки",
                          refusal="unjustified", evidence=[
                              dict(fragment_id=1, quote="В мае."),
                              dict(fragment_id=1, quote="В июне."),
                          ]))
    diagnostic = diagnose(raw, prompt, "Недостаточно данных")
    assert diagnostic.outcome == "conflict"
    row = compare(assessment(refused=True), RecordedReview(candidate_id=KEY, diagnostic=diagnostic))
    assert row.context_agrees is False
    assert row.answer_error is True and row.decision == "agree"


def test_unverifiable_independent_facts_leave_context_assessment_intact():
    row = compare(assessment(answerable=None, correct=None, overall=None), recorded("allow"))
    assert row.answer_error is None and row.retrieval_miss is None
    assert row.decision == "agree" and row.context_agrees is True


@pytest.mark.parametrize("mark", [
    assessment(supported=None), assessment(complete=None),
    assessment(context="unverifiable", refused=True),
])
def test_missing_basis_never_becomes_agreement(mark):
    row = compare(mark, recorded("insufficient", context="insufficient"))
    assert row.answer_error is None and row.decision is None


@pytest.mark.parametrize("diag", [
    None, Diagnostic(outcome="technical", failure="schema"),
    Diagnostic(outcome="security", failure="security"),
])
def test_no_judgment_no_artificial_disagreement(diag):
    row = compare(assessment(), RecordedReview(candidate_id=KEY, diagnostic=diag))
    assert row.answer_error is False
    assert row.decision is None and row.context_agrees is None


def test_pair_by_opaque_identifier_even_when_the_review_order_differs():
    marks = (assessment(), assessment(SECOND, relevant=False))
    records = (recorded("reject", SECOND), recorded("allow"))
    rows = compare_reviews(marks, records)
    assert [(row.candidate_id, row.decision) for row in rows] == [(KEY, "agree"), (SECOND, "agree")]


@pytest.mark.parametrize("keys,records", [
    ([KEY], [SECOND]), ([KEY], []), ([KEY], [KEY, SECOND]),
    ([KEY, KEY], [KEY]), ([KEY], [KEY, KEY]), ([], []),
])
def test_never_compare_different_or_repeated_candidates(keys, records):
    with pytest.raises(ValueError):
        compare_reviews(tuple(assessment(k) for k in keys),
                        tuple(recorded("allow", k) for k in records))


@pytest.mark.parametrize("changes", [
    {"refused": True}, {"answerable": "true"}, {"checks": None},
    {"review": "allow"}, {"candidate_id": "private question"},
])
def test_invalid_or_unblinded_annotation_is_rejected(changes):
    with pytest.raises(ValidationError):
        BlindAssessment.model_validate(assessment().model_dump() | changes)


def test_conflict_is_neither_a_search_miss_nor_a_confirmed_refusal():
    row = compare(assessment(context="contradictory", refused=True),
                  recorded("conflict", context="contradictory"))
    assert row.context_agrees is True and row.retrieval_miss is None
    assert row.answer_error is None and row.decision is None


def test_missing_search_evidence_does_not_excuse_an_invented_answer():
    row = compare(assessment(context="insufficient", supported=False, correct=None),
                  recorded("allow"))
    assert row.retrieval_miss and row.answer_error
    assert row.context_agrees is False and row.decision == "false_allow"


@pytest.mark.parametrize("outcome,refused", [("allow", True), ("unjustified", False)])
def test_review_bound_to_the_wrong_kind_of_candidate_is_invalid(outcome, refused):
    with pytest.raises(ValueError):
        compare(assessment(refused=refused), recorded(outcome))


def test_unverified_review_is_not_a_confirmed_rejection_of_a_bad_answer():
    row = compare(assessment(supported=False), recorded("uncertain", context="unverifiable"))
    assert row.answer_error and row.decision is None
    assert row.context_agrees is False


def test_revalidate_constructed_annotations_before_joining():
    invalid = assessment().model_copy(update={"answerable": "true"})
    with pytest.raises(ValidationError):
        compare(invalid, recorded("allow"))
