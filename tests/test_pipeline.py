"""Regression checks for behavior that works before any RAG fixes."""

from typing import Never
from urllib.request import Request
from tests.conftest import Cases
import ast
import io
import json
import runpy
import sys
from pathlib import Path
from urllib.error import URLError

import pytest

from app import llm
from app.ingest import CHUNK_SIZE, build_index, chunk, load_docs
from app.rag import RAG
from app.retriever import Retriever


@pytest.mark.parametrize("number", [2, 3, 4, 5, 7, 10, 11, 14])
def test_public_policy_ranked_first(cases: Cases, number: int) -> None:
    case = cases[number]
    # Keep document bodies out of pytest --showlocals.
    if [
        hit["source"] for hit in Retriever(build_index()).search(case["question"], k=1)
    ] != [case["gold_source"]]:
        pytest.fail(f"Question {number}: lost the first-ranked policy")


def test_load_only_markdown_in_requested_folder(tmp_path: Path) -> None:
    assert load_docs(tmp_path) == build_index(tmp_path) == []
    (tmp_path / "notes.txt").write_text("not indexed", encoding="utf-8")
    (tmp_path / "alias.md").symlink_to(tmp_path / "notes.txt")
    expected = []
    for name, acl in [("a.md", "public"), ("b.md", "hr_only")]:
        text = f"Доступ: {acl}\nСодержимое {name}"
        (tmp_path / name).write_text(text, encoding="utf-8")
        expected.append({"source": name, "text": text, "acl": acl})
    assert load_docs(tmp_path) == expected
    assert build_index(tmp_path) == expected


@pytest.mark.parametrize(
    "length, count", [(0, 0), (CHUNK_SIZE - 1, 1), (CHUNK_SIZE, 1), (CHUNK_SIZE + 1, 2)]
)
def test_chunk_boundary_preserves_text_and_permissions(length: int, count: int) -> None:
    metadata = {"source": "example.md", "acl": "hr_only"}
    text = ("Я" * (CHUNK_SIZE - 1) + "ёж")[:length]
    pieces = chunk({**metadata, "text": text})
    assert len(pieces) == count
    assert all(0 < len(piece["text"]) <= CHUNK_SIZE for piece in pieces)
    assert all(piece.items() >= metadata.items() for piece in pieces)
    assert "".join(piece["text"] for piece in pieces) == text


def test_search_respects_relevance_limit_and_unrelated_terms() -> None:
    def policy(name: str, text: str) -> dict[str, str]:
        return {"source": name, "text": text, "acl": "public"}

    weak = policy("a.md", "Архив")
    strong = policy("b.md", "Архив. Архив!")
    other = policy("c.md", "Архивация")
    search = Retriever([weak, other, strong]).search
    assert search("Архив?", k=1) == [strong]
    assert search("Архив", k=5) == [strong, weak]
    assert search("Архив", k=0) == []
    assert search("Ничего общего") == []
    assert search(" ?! ") == []


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "data/docs"
    folder.mkdir(parents=True)
    (folder / "archive.md").write_text(
        "Доступ: public\nАрхив доступен по вторникам.", encoding="utf-8"
    )
    return tmp_path


def test_no_matches_returns_unknown_without_sources(workspace: Path) -> None:
    result = RAG().ask("Погода?")
    assert result["sources"] == []
    assert "не знаю" in result["answer"].casefold()


def test_offline_answer_uses_best_match_and_lists_sources_in_rank_order(
    workspace: Path,
) -> None:
    (workspace / "data/docs/schedule.md").write_text(
        "Доступ: public\nАрхив документов. Архив открыт по средам.", encoding="utf-8"
    )
    result = RAG().ask("Архив документов")
    assert result["sources"] == ["schedule.md", "archive.md"]
    assert "по средам" in result["answer"]
    assert "вторникам" not in result["answer"]


def test_model_reply_reaches_caller_with_source(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(llm, "BASE_URL", "https://example.invalid/v1")
    monkeypatch.setattr(llm, "MODEL", "test-model")
    monkeypatch.setattr(llm, "API_KEY", "test-only")
    requests = []

    def respond(request: Request, **kwargs: object) -> io.BytesIO:
        requests.append(request)
        reply = {"choices": [{"message": {"content": "По вторникам."}}]}
        return io.BytesIO(json.dumps(reply, ensure_ascii=False).encode())

    monkeypatch.setattr(llm.transport, "open", respond)
    result = RAG().ask("Когда доступен Архив?")
    assert result["answer"] == "По вторникам."
    assert result["sources"] == ["archive.md"]
    (request,) = requests
    assert request.get_method() == "POST"
    assert request.full_url == "https://example.invalid/v1/chat/completions"
    assert request.get_header("Content-type") == "application/json"
    if request.get_header("Authorization") != "Bearer test-only":
        pytest.fail("Model request missing the configured authorization")
    assert isinstance(request.data, bytes)
    body = json.loads(request.data)
    assert body["model"] == "test-model"
    content = "\n".join(message["content"] for message in body["messages"])
    assert "Когда доступен Архив?" in content
    assert "Архив доступен по вторникам." in content


def test_model_response_size_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm, "BASE_URL", "https://example.invalid/v1")
    # Both payloads are valid JSON. Only their length differs.
    body = b'{"choices":[{"message":{"content":"OK"}}]}'.ljust(1_048_576)
    monkeypatch.setattr(llm.transport, "open", lambda *args, **kwargs: io.BytesIO(body))
    assert llm.complete("Question", "OK") == "OK"
    body += b" "
    with pytest.raises(ValueError, match="invalid model response"):
        llm.complete("Question", "OK")


def test_unreachable_model_does_not_fabricate_an_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(*args: object, **kwargs: object) -> Never:
        raise URLError("offline")

    monkeypatch.setattr(llm, "BASE_URL", "https://example.invalid/v1")
    monkeypatch.setattr(llm.transport, "open", unavailable)
    with pytest.raises(URLError, match="offline"):
        llm.complete("Test", "Evidence")


def test_importing_cli_has_no_output(
    workspace: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runpy.run_module("app.cli")
    assert capsys.readouterr() == ("", "")


def test_cli_uses_multiple_arguments_and_reports_only_matching_sources(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (workspace / "data/docs/announcements.md").write_text(
        "Доступ: public\nАрхив закрыт.", encoding="utf-8"
    )
    monkeypatch.setattr(sys, "argv", ["app.cli", "доступен", "Архив?"])
    runpy.run_module("app.cli", run_name="__main__")
    answer, label, sources = capsys.readouterr().out.partition("Источники:")
    assert "по вторникам" in answer
    assert label and ast.literal_eval(sources.strip()) == [
        "archive.md",
        "announcements.md",
    ]


def test_eval_entrypoint_writes_each_question_with_its_answer(
    workspace: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = workspace / "eval"
    folder.mkdir()
    rows: list[dict[str, str | None]] = [
        {
            "question": "Когда доступен Архив?",
            "expected": "вторник",
            "gold_source": "archive.md",
            "acl": "public",
        },
        {
            "question": "Погода?",
            "expected": "[НЕТ В БАЗЕ]",
            "gold_source": None,
            "acl": "public",
        },
    ]
    (folder / "questions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    script = Path(__file__).resolve().parents[1] / "eval/run_eval.py"
    monkeypatch.setattr(sys, "argv", [str(script)])
    runpy.run_path(str(script), run_name="__main__")
    assert "Прогнано вопросов: 2" in capsys.readouterr().out
    results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    for row, result in zip(rows, results, strict=True):
        assert row.items() <= result.items()
    assert "по вторникам" in results[0]["answer"]
    assert results[0]["sources"] == ["archive.md"]
    assert "не знаю" in results[1]["answer"].casefold()
    assert results[1]["sources"] == []


@pytest.mark.parametrize("payload", [
    {"choices": [{"message": {"content": "Архив доступен ежедневно."}}]},
    {"choices": [{"message": {"content": ""}}]},
    {"choices": []},
    {"error": "private-marker"},
])
def test_model_cannot_contradict_or_leak_data(
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload: object,
) -> None:
    monkeypatch.setattr(llm, "BASE_URL", "https://example.invalid/v1")
    monkeypatch.setattr(llm.transport, "open", lambda *a, **kw: io.BytesIO(json.dumps(payload).encode()))
    with pytest.raises(ValueError, match="invalid") as error:
        RAG().ask("Когда доступен Архив?")
    assert "private-marker" not in str(error.value)


def test_unsupported_release_claim_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm, "_mock", lambda text: "Релизы разрешены в любой день.")
    with pytest.raises(ValueError, match="invalid"):
        RAG().ask("В какие дни разрешены релизы?")


@pytest.mark.parametrize("url", ["https://example.invalid/v1?token=test-only",
                                 "https://example.invalid/test%2Donly", "http://example.invalid/v1"])
def test_unsafe_destination_never_receives_key(
    monkeypatch: pytest.MonkeyPatch,
    url: str,
) -> None:
    monkeypatch.setattr(llm, "BASE_URL", url)
    monkeypatch.setattr(llm, "API_KEY", "test-only")
    with pytest.raises(ValueError, match="invalid"):
        llm.complete("Test", "Evidence")
