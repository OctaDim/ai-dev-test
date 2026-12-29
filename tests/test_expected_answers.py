import pytest

from app.rag import RAG

from .answers import matches_answer
from .source_contract import check_public_reply


@pytest.mark.parametrize(
    "number",
    [1, 2, 6, 8],
    ids=["backup-retention", "vpn-contractor", "friday-release", "vpn-admin"],
)
def test_known_answer(cases, number, docs):
    check_public_reply(cases[number], number, docs)


def test_unknown_fact_is_reported_as_missing(cases, missing_number, docs):
    case = cases[missing_number]
    result = RAG().ask(case["question"])
    if result["sources"] != [] or not matches_answer(missing_number, result["answer"], case, docs):
        pytest.fail(f"Question {missing_number}: expected an explicit lack of information")
