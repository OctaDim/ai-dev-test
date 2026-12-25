from typing import Callable
from pathlib import Path
from tests.conftest import Cases
import runpy
import sys

import pytest

from app.ingest import build_index, load_docs
from app.rag import RAG, Trace
from app.retriever import Retriever

from .answers import check_result, matches_answer


@pytest.mark.parametrize(
    "number",
    [3, 4, 5, 7, 10, 11, 14],
    ids=[
        "escalation",
        "password",
        "logs",
        "isolation",
        "retention",
        "encryption",
        "restore",
    ],
)
def test_public_answer_and_source(cases: Cases, number: int, docs: Path) -> None:
    case = cases[number]
    check_result(RAG().ask(case["question"]), case, number, docs)


@pytest.mark.parametrize("number", [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 14])
def test_public_document_in_top_three(cases: Cases, number: int) -> None:
    case = cases[number]
    check_top_three(case)


def check_top_three(case: dict[str, str]) -> None:
    __tracebackhide__ = True
    hits = Retriever(build_index()).search(case["question"], k=3)
    if len(hits) > 3 or not any(hit["source"] == case["gold_source"] for hit in hits):
        pytest.fail("Expected the reference policy in at most three search results")


def test_cli_prints_answer_and_sources(
    docs: Path,
    cases: Cases,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    case = cases[4]
    monkeypatch.setattr(sys, "argv", ["app.cli", *case["question"].split()])
    runpy.run_module("app.cli", run_name="__main__")
    check_cli_output(capsys.readouterr().out, case, docs)


def check_cli_output(output: str, case: dict[str, str], docs: Path) -> None:
    __tracebackhide__ = True
    answer, separator, sources = output.partition("Источники:")
    if not matches_answer(4, answer, case, docs):
        pytest.fail("CLI printed an incorrect password requirement")
    if not separator or case["gold_source"] not in sources:
        pytest.fail("CLI omitted the policy source")


def test_http_model_receives_question_and_context(
    cases: Cases,
    outgoing_messages: Callable[..., list[dict[str, str]]],
) -> None:
    question = cases[4]["question"]
    check_public_request(outgoing_messages(question), question)


def check_public_request(messages: list[dict[str, str]], question: str) -> None:
    __tracebackhide__ = True
    if not any(question in message["content"] for message in messages):
        pytest.fail("Missing question in the model request")
    if not any("14 символов" in message["content"] for message in messages):
        pytest.fail("Missing policy evidence in the model request")


def test_search_orders_matches_and_skips_unrelated_text(cases: Cases) -> None:
    check_search(cases[5])


def check_search(case: dict[str, str]) -> None:
    __tracebackhide__ = True
    search = Retriever(build_index()).search
    first = search(case["question"], k=1)
    if len(first) != 1 or first[0]["source"] != case["gold_source"]:
        pytest.fail("Authentication logs policy must be ranked first")
    if search("") or Retriever([]).search(case["question"]):
        pytest.fail("Empty query or empty corpus produced matches")


def test_index_preserves_content_and_access_across_chunks(cases: Cases) -> None:
    check_index(cases[9]["gold_source"])


def check_index(private_source: str) -> None:
    __tracebackhide__ = True
    chunks = build_index()
    documents = load_docs()
    if not any(
        d["source"] == private_source and d["acl"] == "hr_only" for d in documents
    ):
        pytest.fail("Missing access restriction on the HR policy")
    for doc in documents:
        parts = [c for c in chunks if c["source"] == doc["source"]]
        if not parts or any(not c["text"] or c["acl"] != doc["acl"] for c in parts):
            pytest.fail("Empty chunk, lost source or changed access restriction")
        if "".join(c["text"] for c in parts) != doc["text"]:
            pytest.fail("Indexing did not preserve the document text")


@pytest.mark.parametrize("question", [
    "Сколько хранятся бэкапы БД?",
    "Сколько хранятся резервные копии БД?",
], ids=["backups", "copies"])
def test_backup_retention_synonyms(question: str) -> None:
    import re

    observations: list[Trace] = []
    result = RAG().ask(question, observe=observations.append)
    (hits, _), = observations
    assert hits and hits[0]["source"] == "backup_policy.md"
    assert result["sources"][0] == "backup_policy.md"
    assert re.search(
        r"(?=[^.]*\b(?:копи\w*|бэкап\w*))(?=[^.]*\b(?:баз\w* данных|бд\b))[^.]*хран\w*[^.]*\b14 дней\b",
        result["answer"].casefold(),
    )


def test_backup_synonyms_work_in_both_directions() -> None:
    for query, text in [("бэкапы", "Резервные копии"), ("резервные копии", "Бэкапы")]:
        source = {"acl": "public", "source": "guide.md", "text": text}
        assert Retriever([source]).search(query) == [source]


def test_wrong_property_does_not_count_as_evidence(tmp_path: Path) -> None:
    (tmp_path / "guide.md").write_text("Доступ: public\nБэкапы шифруются.")
    assert "не знаю" in RAG(tmp_path).ask("Сколько хранятся резервные копии?")["answer"].casefold()
