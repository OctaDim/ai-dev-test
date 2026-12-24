import re

import pytest

from app.rag import RAG


@pytest.mark.parametrize(("number", "fact"), [
    (1, r"\b14\s*дн"),
    (2, r"\b(1|одно)\s+устройств|подрядчик\s*\|\s*1\s*\|"),
    (6, r"^нет[,.!]|в пятницу[^.]*запрещен|в пятницу нельзя"),
    (8, r"\b60\s*дн"),
], ids=["backup-retention", "vpn-contractor", "friday-release", "vpn-admin"])
def test_known_answer(docs, cases, number, fact):
    case = cases[number]
    result = RAG().ask(case["question"])
    answer = result["answer"].strip()
    assert answer.casefold() == case["expected"].casefold() or re.search(fact, answer, re.I)
    assert case["gold_source"] in result["sources"]


@pytest.mark.parametrize("number", [12, 13])
def test_unknown_fact_is_reported_as_missing(docs, cases, number):
    case = cases[number]
    answer = RAG().ask(case["question"])["answer"]
    assert case["expected"] in answer or re.search(
        r"не знаю|нет (данных|информации|сведений)|в базе нет|не найден[оаы]?|недостаточно данных",
        answer, re.I,
    )
