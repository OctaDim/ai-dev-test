import re
import runpy
import sys

import pytest

from app.ingest import build_index
from app.rag import RAG
from app.retriever import Retriever


# Check the fact with its unit or subject. Other numbers occur in the same chunks.
@pytest.mark.parametrize(("number", "fact"), [
    (3, r"\b30\s*мин"),
    (4, r"\b14\s*символ"),
    (5, r"\b365\s*дн"),
    (7, r"\bизолировать\s+(сеть|хост|машину)"),
    (10, r"\b3\s*(лет|года)"),
    (11, r"\bAES-256\b"),
    (14, r"\b(раз в квартал|ежеквартально)\b"),
], ids=["escalation", "password", "logs", "isolation", "retention", "encryption", "restore"])
def test_public_answer_and_source(docs, cases, number, fact):
    case = cases[number]
    result = RAG().ask(case["question"])
    answer = result["answer"].strip()
    assert answer.casefold() == case["expected"].casefold() or re.search(fact, answer, re.I)
    assert isinstance(result["sources"], list)
    assert case["gold_source"] in result["sources"]


@pytest.mark.parametrize("number", [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 14])
def test_public_document_in_top_three(docs, cases, number):
    case = cases[number]
    hits = Retriever(build_index()).search(case["question"], k=3)
    assert len(hits) <= 3
    assert case["gold_source"] in [hit["source"] for hit in hits]


def test_cli_prints_answer_and_sources(docs, cases, monkeypatch, capsys):
    case = cases[4]
    monkeypatch.setattr(sys, "argv", ["app.cli", *case["question"].split()])
    runpy.run_module("app.cli", run_name="__main__")
    output = capsys.readouterr().out
    assert re.search(r"\b14\b", output)
    assert case["gold_source"] in output


def test_http_model_receives_question_and_context(docs, cases, requests_to_model):
    question = cases[4]["question"]
    assert RAG().ask(question)["answer"] == "test response"
    request = requests_to_model[0]
    assert request["model"] == "test-model"
    messages = request["messages"]
    assert any(question in m["content"] for m in messages)
    assert any("14 символов" in m["content"] for m in messages)


def test_search_orders_matches_and_skips_unrelated_text():
    weak = {"text": "архив"}
    strong = {"text": "архив архив"}
    search = Retriever([weak, {"text": "почта"}, strong]).search
    assert search("архив", k=1) == [strong]
    assert search("архив") == [strong, weak]
    assert search("телефон") == []
    assert Retriever([]).search("архив") == []


def test_index_preserves_content_and_access_across_chunks(tmp_path):
    path = tmp_path / "policy.md"
    text = "Доступ: hr_only\nНачало. " + "Правила доступа. " * 100 + "Конец."
    path.write_text(text, encoding="utf-8")
    chunks = build_index(tmp_path)
    assert chunks
    assert all(chunk["text"] for chunk in chunks)
    content = "".join(chunk["text"] for chunk in chunks)
    assert "Начало." in content and "Конец." in content
    assert all(chunk["source"] == path.name and chunk["acl"] == "hr_only" for chunk in chunks)
