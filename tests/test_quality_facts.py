"""Synthetic, independently declared facts for both saved-output modes."""
import pytest
from pydantic import ValidationError

from eval.quality_facts import Fact, analyze


SOURCE = "schedule.md"
BASE = "Поезд прибывает в 17:30 по пятницам."
ALIAS = "По пятницам поезд приходит в половине шестого вечера."
TRAIN = Fact(
    id=1, source=SOURCE, evidence=(BASE,), subject="поезд", relation="прибывает в",
    value="17:30", conditions=("по пятницам",), variants=(ALIAS,),
)
PRICE = Fact(
    id=2, source=SOURCE, evidence=("Билет стоит 25 рублей.",),
    subject="билет", relation="стоит", value="25", unit="рублей",
)


def assess(text, *, facts=(TRAIN,), shown=BASE, original=BASE, generated=True, exhaustive=False):
    context = ((SOURCE, shown),) if shown else ()
    answer = (("" if generated else SOURCE, text),) if text else ()
    return analyze(facts, context, answer, {SOURCE: original}, generated=generated, exhaustive=exhaustive)


def test_truth_and_grounding_have_independent_sources():
    row = assess(ALIAS, shown="На вокзале открыт буфет.")
    assert row.correct and row.relevant and row.answer_facts == {1}
    assert row.claims == ("unsupported",) and row.supported is False
    assert row.sufficient is False
    assert assess(ALIAS).supported


def test_two_annotated_statements_are_sufficient_even_when_one_is_omitted_by_model():
    source = "hall.md"
    before = "До мая ремонт длится 7 дней."
    after = "В июне ремонт длится 9 дней."
    facts = (Fact(id=1, source=source, evidence=(before,)),
             Fact(id=2, source=source, evidence=(after,)))
    row = analyze(facts, ((source, before), (source, after)), (("", after),),
                  {source: before + "\n\n" + after}, generated=True)
    assert row.answer_facts == {2} and row.sufficient
    assert row.supported and row.correct is False


def test_heading_does_not_hide_a_complete_claim_or_cancel_an_exception():
    header = "# Город\n## Рейсы\n"
    row = assess(BASE, shown=header + BASE, original=header + BASE)
    assert row.sufficient and row.supported
    row = assess(BASE, shown=header + BASE.split(" по ")[0], original=header + BASE)
    assert row.sufficient is False and row.supported is False


def test_visible_title_from_the_original_is_not_a_separate_assertion():
    original = "# Город\n## Рейсы\n" + BASE
    visible = ((SOURCE, "Город"), (SOURCE, "## Рейсы"), (SOURCE, BASE))
    row = analyze((TRAIN,), ((SOURCE, original),), visible, {SOURCE: original}, generated=False)
    assert row.claims == ("supported",) and row.correct and row.supported
    # A fabricated title must not disappear from the output under this rule.
    changed = ((SOURCE, "Город закрыт."),) + visible[1:]
    row = analyze((TRAIN,), ((SOURCE, original),), changed, {SOURCE: original}, generated=False)
    assert row.supported is not True


def test_unparsed_tail_and_unbound_number_do_not_pass_as_complete_facts():
    row = assess(BASE.rstrip(".") + " и иногда раньше.")
    assert row.supported is None and row.correct is None
    fragment = "17:30"
    bare = Fact(id=1, source=SOURCE, evidence=(fragment,))
    row = assess(fragment, shown=fragment, facts=(bare,))
    assert row.supported is row.correct is row.sufficient is None
    assert row.relevant is None


@pytest.mark.parametrize("reply", [
    "# Прибытие по пятницам в 19:00\n" + BASE,
    BASE.rstrip(".") + "?",
])
def test_free_heading_or_question_cannot_turn_into_an_affirmed_statement(reply):
    result = assess(reply)
    assert result.supported is not True and result.correct is not True


def test_explicit_negative_facts_have_a_polarity():
    condition = "Студент не платит 40 рублей."
    required = Fact(id=1, source=SOURCE, subject="студент", relation="платит",
                    value="40", unit="рублей", evidence=(condition,), negated=True)
    good = assess(condition, shown=condition, original=condition, facts=(required,))
    bad = assess(condition.replace(" не", ""), shown=condition, original=condition,
                 facts=(required,))
    assert good.correct and good.supported
    assert bad.supported is False and bad.correct is False


def test_known_numeric_change_in_an_unambiguous_complete_sentence():
    fact = Fact(id=1, source=SOURCE, evidence=(BASE,))
    row = assess(BASE.replace("17:30", "18:30"), facts=(fact,))
    assert row.claims == ("contradicted",) and row.correct is False


def test_negating_an_independent_complete_proposition_changes_the_claim():
    fact = Fact(id=1, source=SOURCE, evidence=(BASE,))
    row = assess(BASE.replace("прибывает", "не прибывает"), facts=(fact,))
    assert row.claims == ("contradicted",) and row.correct is False


def test_supported_answer_can_be_incorrect_against_independent_facts():
    outdated = BASE.replace("17:30", "17:03")
    row = assess(outdated, shown=outdated)
    assert row.supported and row.correct is False


def test_conflicting_effective_values_at_same_scope_are_not_sufficient():
    conflict = BASE + " " + BASE.replace("17:30", "18:30")
    row = assess(BASE, shown=conflict, original=conflict)
    assert row.sufficient is False and row.supported is not True


@pytest.mark.parametrize("wrong", [
    "Поезд прибывает в 17:03 по пятницам.",
    "Поезд не прибывает в 17:30 по пятницам.",
    "По пятницам поезд прибывает в 117:30.",
])
def test_same_relation_but_wrong_value_or_polarity(wrong):
    row = assess(wrong)
    assert row.sufficient and row.relevant
    assert row.correct is False and row.supported is False
    assert row.claims == ("contradicted",)
    assert row.answer_facts == set()


def test_missing_condition_changes_meaning_even_when_verbatim():
    row = assess("Поезд прибывает в 17:30", generated=False)
    assert row.relevant and row.correct is False and row.supported is False
    assert row.claims == ("unsupported",)


def test_omitted_fact_and_incorrect_unit_are_different_failures():
    original = BASE + " " + PRICE.evidence[0]
    row = assess(BASE, facts=(TRAIN, PRICE), shown=original, original=original)
    assert row.sufficient and row.supported and row.relevant
    assert row.correct is False and row.answer_facts == {1}
    wrong = assess(BASE + " Билет стоит 25 евро.", facts=(TRAIN, PRICE),
                   original=original, shown=original)
    assert wrong.claims == ("supported", "contradicted")
    assert wrong.supported is False and wrong.answer_facts == {1}


def test_extra_unparsed_claim_prevents_success_and_known_error_wins():
    row = assess(BASE + " Изменение расписания возможно.")
    assert row.claims == ("supported", "unknown")
    assert row.correct is row.supported is None
    assert row.answer_facts == {1}
    row = assess(BASE.replace("17:30", "17:40") + " Изменение расписания возможно.")
    assert row.claims == ("contradicted", "unknown")
    assert row.correct is row.supported is False


def test_relevance_needs_object_and_relation_in_the_same_claim():
    row = assess("Поезд ремонтируют. Паром прибывает в 17:30 по пятницам.",
                 exhaustive=True)
    assert row.relevant is False and row.correct is not True
    assert row.supported is not True


def test_conflicting_version_is_not_a_sufficient_input():
    alternate = "Зимнее расписание отменяет пятничный рейс."
    winter = Fact.model_validate({**TRAIN.model_dump(), "conflicts": (alternate,)})
    ctx = ((SOURCE, BASE), ("change.md", alternate))
    row = analyze((winter,), ctx, (("", BASE),), dict(ctx), generated=True)
    assert row.sufficient is False and row.supported is not True
    assert row.useful == (True, True)


def test_opposite_values_under_different_conditions_do_not_conflict():
    other = Fact.model_validate({
        **TRAIN.model_dump(), "id": 2, "value": "18:30", "conditions": ("по средам",),
        "evidence": ("Поезд прибывает в 18:30 по средам.",), "variants": (),
    })
    both = BASE + " " + other.evidence[0]
    row = assess(both, original=both, shown=both, facts=(TRAIN, other), generated=False)
    assert row.sufficient and row.correct and row.supported
    assert row.answer_facts == {1, 2}


def test_partial_usefulness_markup_is_not_negative_and_empty_context_is_observable():
    ctx = BASE + " Открыта выставка."
    assert assess(BASE, shown=ctx).useful == (True, None)
    assert assess(BASE, shown=ctx, exhaustive=True).useful == (True, False)
    row = assess("", facts=(), shown="")
    assert row.sufficient is False and row.answer_facts is None
    assert row.relevant is row.correct is row.supported is None
    row = assess(BASE, facts=())
    assert row.sufficient is row.correct is row.supported is None
    assert row.claims == ("unknown",)


def test_table_cells_are_bound_to_row_and_column():
    table = "| Товар | Цена, руб | Остаток |\n|---|---|---|\n| Шар | 25 | 3 |"
    item = Fact(id=1, source=SOURCE, evidence=("| Шар | 25 | 3 |",),
                subject="Шар", relation="Цена", value="25", unit="руб")
    row = assess("Шар, цена 25 руб.", shown=table, original=table, facts=(item,))
    assert row.sufficient and row.supported and row.correct
    swapped = table.replace("25 | 3", "3 | 25")
    wrong = assess("Шар, цена 25 руб.", shown=swapped, original=table, facts=(item,))
    assert wrong.supported is False and wrong.sufficient is False
    assert wrong.correct


def test_unannotated_extra_table_column_prevents_blanket_approval():
    table = "| Товар | Цена, руб | Остаток |\n|---|---|---|\n| Шар | 25 | 3 |"
    item = Fact(id=1, source=SOURCE, evidence=("| Шар | 25 | 3 |",),
                subject="Шар", relation="Цена", value="25", unit="руб")
    wrong = assess(table.replace("3 |", "8 |"), shown=table, original=table,
                   facts=(item,), generated=False)
    assert wrong.answer_facts == {1}
    assert wrong.supported is not True and wrong.correct is not True


def test_invalid_or_ambiguous_labels_do_not_generate_scores():
    with pytest.raises(ValidationError):
        Fact(id=True, source=SOURCE, evidence=(BASE,))
    with pytest.raises(ValidationError):
        Fact(id=1, source=SOURCE, evidence=())
    with pytest.raises(ValueError):
        assess(BASE, facts=(TRAIN, TRAIN))
    with pytest.raises(ValidationError):
        analyze((TRAIN,), (), (), {}, generated="yes")


def test_multi_sentence_evidence_is_not_proof_of_insufficient_context():
    testimony = "Лаборатория принимает заказы. Результат готов через час."
    required = Fact(id=1, source=SOURCE, evidence=(testimony,))
    row = assess(testimony, original=testimony, shown=testimony, facts=(required,))
    assert row.sufficient is None
    assert row.correct is None and row.supported is None
    assert assess(testimony, shown="Отдел временно закрыт.", facts=(required,)).sufficient is False
