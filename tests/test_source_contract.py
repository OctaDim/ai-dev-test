"""The full block and the historical single-answer rule protect different outputs."""

import pytest

from app.access import Document
from app.context import LocatedFragment
from app.rag import Observation, Reason, Result
from app.sources import Snapshot
from eval.metrics import Case
from eval.source_checks import Evidence

from .source_contract import check_annotations, check_block


RULE = "Выдача до мая. Исключение действует до июня."
TABLE = "| Отдел | Лимит |\n| --- | --- |\n| Север | 2 |\n| Юг | 3 |"
TEXT = "# Атлас\n\n## Сезон\n\n" + RULE + "\n\n" + TABLE
FIRST = "1. Атлас\nФайл: a.md\n\n## Сезон\n\n" + RULE + "\n\n" + TABLE
SECOND = "2. b.md\n\nДругой отдел работает ежедневно."
REPLY = "Найденные источники\n\n" + FIRST + "\n\n" + SECOND
CASE = Case(question="Выдача на юге", gold_source="a.md", acl="public", expected="3")
LABEL = Evidence(required=(RULE, "| Отдел | Лимит |", "| Юг | 3 |"))
STARTS = tuple(TEXT.index(fact) for fact in LABEL.required)


def observed(text=TEXT, other="Другой отдел работает ежедневно.", acl="public"):
    docs = (
        Document(source="a.md", acl="public", text=text),
        Document(source="b.md", acl=acl, text=other),
    )
    hits = tuple(LocatedFragment(**doc.model_dump(), start=0) for doc in docs)
    return Observation(
        ranking=("a.md", "b.md"), snapshot=Snapshot(documents=docs, selected=hits),
    )


def test_reviewed_evidence_is_still_current(cases, docs):
    check_annotations(cases, docs)


def test_accept_all_visible_sources_with_their_conditions():
    check_block(Result(answer=REPLY, sources=["a.md", "b.md"]), observed(), CASE, LABEL, STARTS)


@pytest.mark.parametrize("reason", [
    Reason.NO_MATCH, Reason.BLOCKED, Reason.INSUFFICIENT_CONTEXT, Reason.ERROR,
])
def test_content_requires_the_predetermined_answered_reason(reason):
    event = observed().model_copy(update={"reason": reason})
    with pytest.raises(pytest.fail.Exception, match="ANSWERED"):
        check_block(Result(answer=REPLY, sources=["a.md", "b.md"]), event, CASE, LABEL, STARTS)


def test_spacing_between_labels_does_not_change_evidence():
    answer = REPLY.replace("источники\n\n", "источники\n\n\n")
    check_block(Result(answer=answer, sources=["a.md", "b.md"]), observed(), CASE, LABEL, STARTS)


def test_rank_of_each_passage_is_set_by_the_original_hits():
    text = "Шлюз открыт. Пауза. Шлюз закрыт."
    doc = Document(source="a.md", acl="public", text=text)
    hits = tuple(
        LocatedFragment(source=doc.source, acl=doc.acl, text=word, start=text.index(word))
        for word in ("закрыт", "открыт")
    )
    event = Observation(
        ranking=("a.md", "a.md"), snapshot=Snapshot(documents=(doc,), selected=hits),
    )
    label = Evidence(required=("Шлюз закрыт.",))
    starts = (text.rindex("Шлюз"),)
    head = "Найденные источники\n\n1. a.md\n\n"
    expected = Result(answer=head + "Шлюз закрыт.\n\nШлюз открыт.", sources=["a.md"])
    check_block(expected, event, CASE, label, starts)
    wrong = Result(answer=head + "Шлюз открыт.\n\nШлюз закрыт.", sources=["a.md"])
    with pytest.raises(pytest.fail.Exception):
        check_block(wrong, event, CASE, label, starts)


@pytest.mark.parametrize("change", [
    "short", "quote", "missing_title", "section", "clipped", "paragraph",
    "table_header", "table_row", "row_order", "source_order", "repeated", "extra",
    "missing_source", "wrong_list", "private",
])
def test_reject_incomplete_or_altered_display(change):
    answers = {
        "short": "3",
        "quote": RULE,
        "missing_title": REPLY.removeprefix("Найденные источники\n\n"),
        "section": REPLY.replace("## Сезон", "## Новый сезон"),
        "clipped": REPLY.replace(RULE, "Выдача до мая."),
        "paragraph": REPLY.replace("\n\n", "\n"),
        "table_header": REPLY.replace("Лимит", "Остаток"),
        "table_row": REPLY.replace("| Юг | 3 |", "| Юг | 2 |"),
        "row_order": REPLY.replace("| Север | 2 |\n| Юг | 3 |", "| Юг | 3 |\n| Север | 2 |"),
        "source_order": "Найденные источники\n\n" + SECOND + "\n\n" + FIRST,
        "repeated": REPLY + "\n\n" + FIRST,
        "extra": REPLY + "\n\nЛишний текст.",
        "missing_source": REPLY.removesuffix("\n\n" + SECOND),
    }
    sources = ["b.md", "a.md"] if change == "wrong_list" else ["a.md", "b.md"]
    event = observed(acl="hr_only" if change == "private" else "public")
    result = Result(answer=answers.get(change, REPLY), sources=sources)
    with pytest.raises(pytest.fail.Exception):
        check_block(result, event, CASE, LABEL, STARTS)


def test_reject_right_value_for_wrong_object_or_from_another_source():
    wrong = TEXT.replace("| Юг | 3 |", "| Запад | 3 |")
    event = observed(wrong, TABLE)
    first = FIRST.replace("| Юг | 3 |", "| Запад | 3 |")
    text = "Найденные источники\n\n" + first + "\n\n2. b.md\n\n" + TABLE
    result = Result(answer=text, sources=["a.md", "b.md"])
    with pytest.raises(pytest.fail.Exception, match="Missing evidence"):
        check_block(result, event, CASE, LABEL, STARTS)


def test_reject_the_same_sentence_under_a_different_section():
    text = "# Атлас\n\n## Весна\n\n" + RULE + "\n\n## Осень\n\n" + RULE
    doc = Document(source="a.md", acl="public", text=text)
    hit = LocatedFragment(source=doc.source, acl=doc.acl, text=RULE, start=text.rindex(RULE))
    event = Observation(ranking=(doc.source,), snapshot=Snapshot(documents=(doc,), selected=(hit,)))
    result = Result(
        answer="Найденные источники\n\n1. Атлас\nФайл: a.md\n\n## Осень\n\n" + RULE,
        sources=[doc.source],
    )
    label = Evidence(required=(RULE,))
    check_block(result, event, CASE, label, (hit.start,))
    with pytest.raises(pytest.fail.Exception, match="annotated source position"):
        check_block(result, event, CASE, label, (text.index(RULE),))


def test_accept_a_selected_table_row_after_an_omitted_unselected_row():
    doc = Document(source="a.md", acl="public", text=TABLE)
    row = "| Юг | 3 |"
    hit = LocatedFragment(source=doc.source, acl=doc.acl, text=row, start=TABLE.index(row))
    event = Observation(ranking=(doc.source,), snapshot=Snapshot(documents=(doc,), selected=(hit,)))
    selected = TABLE.replace("| Север | 2 |\n", "")
    result = Result(answer="Найденные источники\n\n1. a.md\n\n" + selected, sources=[doc.source])
    label = Evidence(required=(TABLE.splitlines()[0], row))
    check_block(result, event, CASE, label, (0, hit.start))
