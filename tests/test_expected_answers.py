import pytest

from app.rag import RAG

from .answers import check_result, matches_answer


@pytest.mark.parametrize(
    "number",
    [1, 2, 6, 8],
    ids=["backup-retention", "vpn-contractor", "friday-release", "vpn-admin"],
)
def test_known_answer(cases, number, docs):
    case = cases[number]
    check_result(RAG().ask(case["question"]), case, number, docs)


@pytest.mark.parametrize("number", [12, 13])
def test_unknown_fact_is_reported_as_missing(cases, number, docs):
    case = cases[number]
    result = RAG().ask(case["question"])
    if result["sources"] != [] or not matches_answer(number, result["answer"], case, docs):
        pytest.fail(f"Question {number}: expected an explicit lack of information")
