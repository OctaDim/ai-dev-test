"""Regression checks for behavior that works before any RAG fixes."""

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
def test_public_policy_ranked_first(cases, number):
    case = cases[number]
    # Keep document bodies out of pytest --showlocals.
    if [
        hit["source"] for hit in Retriever(build_index()).search(case["question"], k=1)
    ] != [case["gold_source"]]:
        pytest.fail(f"Question {number}: lost the first-ranked policy")


def test_load_only_markdown_in_requested_folder(tmp_path):
    assert load_docs(tmp_path) == build_index(tmp_path) == []
    (tmp_path / "notes.txt").write_text("not indexed", encoding="utf-8")
    expected = []
    for name, acl in [("a.md", "public"), ("b.md", "hr_only")]:
        text = f"Содержимое {name}"
        (tmp_path / name).write_text(f"---\naccess: {acl}\n---\n{text}", encoding="utf-8")
        expected.append({"source": name, "text": text, "acl": acl})
    assert load_docs(tmp_path) == expected
    assert build_index(tmp_path) == expected


@pytest.mark.parametrize(
    "length, count", [(0, 0), (CHUNK_SIZE - 1, 1), (CHUNK_SIZE, 1), (CHUNK_SIZE + 1, 2)]
)
def test_chunk_boundary_preserves_text_and_permissions(length, count):
    metadata = {"source": "example.md", "acl": "hr_only"}
    text = ("Я" * (CHUNK_SIZE - 1) + "ёж")[:length]
    pieces = chunk({**metadata, "text": text})
    assert len(pieces) == count
    assert all(0 < len(piece["text"]) <= CHUNK_SIZE for piece in pieces)
    assert all(piece.items() >= metadata.items() for piece in pieces)
    assert "".join(piece["text"] for piece in pieces) == text


def test_search_respects_relevance_limit_and_unrelated_terms():
    def policy(name, text):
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
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "data/docs"
    folder.mkdir(parents=True)
    (folder / "archive.md").write_text(
        "---\naccess: public\n---\nАрхив доступен по вторникам.", encoding="utf-8"
    )
    return tmp_path


def test_no_matches_returns_unknown_without_sources(workspace):
    result = RAG().ask("Погода?")
    assert result["sources"] == []
    assert result["answer"] == "Недостаточно данных"


def test_offline_answer_uses_best_match_and_lists_sources_in_rank_order(workspace):
    (workspace / "data/docs/schedule.md").write_text(
        "---\naccess: public\n---\nАрхив документов. Архив открыт по средам.", encoding="utf-8"
    )
    result = RAG().ask("Архив документов")
    assert result["sources"] == ["schedule.md", "archive.md"]
    assert "по средам" in result["answer"]
    top, other = result["answer"].split("2. archive.md")
    assert "1. schedule.md" in top and "по средам" in top and "вторникам" not in top
    assert "по вторникам" in other and "средам" not in other


@pytest.mark.usefixtures("simulated_models")
def test_model_reply_reaches_caller_with_source(workspace, monkeypatch):
    monkeypatch.setattr(llm, "BASE_URL", "https://example.invalid/v1")
    monkeypatch.setattr(llm, "MODEL", "test-model")
    monkeypatch.setattr(llm, "API_KEY", "test-only")
    requests = []

    def respond(request, **kwargs):
        requests.append(request)
        reply = {"choices": [{"message": {"content": "По вторникам."}}]}
        return io.BytesIO(json.dumps(reply, ensure_ascii=False).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", respond)
    result = RAG().ask("Когда доступен Архив?")
    assert result["answer"] == (
        "По вторникам.\n\nНайденные источники\n\n1. archive.md\n\nАрхив доступен по вторникам."
    )
    assert result["sources"] == ["archive.md"]
    (request,) = requests
    assert request.get_method() == "POST"
    assert request.full_url == "https://example.invalid/v1/chat/completions"
    assert request.get_header("Content-type") == "application/json"
    if request.get_header("Authorization") != "Bearer test-only":
        pytest.fail("Model request missing the configured authorization")
    body = json.loads(request.data)
    assert body["model"] == "test-model"
    content = "\n".join(message["content"] for message in body["messages"])
    assert "Когда доступен Архив?" in content
    assert "Архив доступен по вторникам." in content


@pytest.mark.usefixtures("simulated_models")
def test_unreachable_model_does_not_fabricate_an_answer(monkeypatch):
    def unavailable(*args, **kwargs):
        raise URLError("offline")

    monkeypatch.setattr(llm, "BASE_URL", "https://example.invalid/v1")
    monkeypatch.setattr(llm.urllib.request, "urlopen", unavailable)
    with pytest.raises(URLError, match="offline"):
        llm.complete(llm.Prompt(question="Test", fragments=("Fixture",)).model_dump_json())


def test_importing_cli_has_no_output(workspace, capsys):
    runpy.run_module("app.cli")
    assert capsys.readouterr() == ("", "")


def test_cli_uses_multiple_arguments_and_reports_only_matching_sources(
    workspace, monkeypatch, capsys
):
    (workspace / "data/docs/announcements.md").write_text(
        "---\naccess: public\n---\nАрхив закрыт.", encoding="utf-8"
    )
    monkeypatch.setattr(sys, "argv", ["app.cli", "доступен", "Архив?"])
    runpy.run_module("app.cli", run_name="__main__")
    assert capsys.readouterr() == (
        "Найденные источники\n\n1. archive.md\n\nАрхив доступен по вторникам."
        "\n\n2. announcements.md\n\nАрхив закрыт.\n", "",
    )


def test_eval_entrypoint_writes_each_question_with_its_answer(workspace, capsys, monkeypatch):
    folder = workspace / "eval"
    folder.mkdir()
    rows = [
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
    observed = {}
    ask = RAG.ask

    def capture(self, question):
        reply = ask(self, question)
        observed.setdefault(question, reply)
        return reply

    monkeypatch.setattr(RAG, "ask", capture)
    script = Path(__file__).resolve().parents[1] / "eval/run_eval.py"
    runpy.run_path(str(script), run_name="__main__")
    assert "Прогнано вопросов: 2" in capsys.readouterr().out
    results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    assert list(observed) == [row["question"] for row in rows]
    first, second = observed.values()
    assert "по вторникам" in first["answer"]
    assert first["sources"] == [rows[0]["gold_source"]]
    assert second == {"answer": "Недостаточно данных", "sources": []}
    for number, (row, result) in enumerate(zip(rows, results, strict=True), 1):
        assert result["number"] == number
        assert result["question"] == row["question"]
        assert result["expected"] == row["expected"]
        assert result["answer"] == observed[row["question"]]["answer"]
        assert result["sources"] == observed[row["question"]]["sources"]
        assert "gold_source" not in result and "acl" not in result
    assert results[0]["group"] == "public" and results[0]["rank"] == 1
    assert results[1]["group"] == "missing" and results[1]["passed"] is True


def test_search_counts_case_variants_and_keeps_original_fragments():
    single = {"source": "a.md", "text": "Клён", "acl": "public"}
    repeated = {"source": "b.md", "text": "КЛЁН, клён.", "acl": "public"}
    other = {"source": "c.md", "text": "клен", "acl": "public"}
    search = Retriever([single, repeated, other]).search

    assert search("кЛёН?") == [repeated, single]
    assert search("КЛЕН") == [other]


def test_offline_answer_preserves_original_case_after_search(tmp_path):
    (tmp_path / "map.md").write_text(
        "---\naccess: public\n---\nМаяк NorthStar открыт.", encoding="utf-8"
    )
    result = RAG(tmp_path).ask("мАяК northSTAR")
    assert result == {
        "answer": "Найденные источники\n\n1. map.md\n\nМаяк NorthStar открыт.",
        "sources": ["map.md"],
    }


def test_search_rewards_distinct_matches_over_term_repetition():
    repeated = {"source": "a.md", "acl": "public", "text": "Цинк " * 4}
    both = {"source": "b.md", "acl": "public", "text": "цинк и медь рядом"}
    assert Retriever([repeated, both]).search("ЦИНК медь") == [both, repeated]


def test_length_normalization_uses_only_visible_fragments(tmp_path):
    for name, access, text in [
        ("a.md", "public", "Рубин рубин стекло дерево бронза"),
        ("b.md", "public", "Рубин"),
        ("c.md", "hr_only", "Рубин " * 30),
    ]:
        (tmp_path / name).write_text(
            f"---\naccess: {access}\n---\n{text}", encoding="utf-8"
        )
    result = RAG(tmp_path).ask("рубин")
    assert result == {
        "answer": "Найденные источники\n\n1. b.md\n\nРубин\n\n2. a.md\n\nРубин рубин стекло дерево бронза",
        "sources": ["b.md", "a.md"],
    }


def test_search_handles_an_index_without_words():
    fragment = {"source": "a.md", "acl": "public", "text": "..."}
    assert Retriever([fragment]).search("Слово") == []


@pytest.mark.parametrize("mode", ["offline", "configured"])
def test_refusal_skips_generation_and_discloses_no_hidden_matches(
    workspace, monkeypatch, mode
):
    from app import rag

    if mode == "configured":
        monkeypatch.setattr(llm, "BASE_URL", "https://example.invalid/v1")
    monkeypatch.setattr(rag, "complete", lambda *_: pytest.fail("empty context"))
    assistant = RAG()
    expected = {"answer": "Недостаточно данных", "sources": []}
    query = "Ледокол"
    assert assistant.ask(query) == expected
    restricted = workspace / "data/docs/ship.md"
    restricted.write_text("---\naccess: hr_only\n---\nЛедокол TEST_PRIVATE")
    assert assistant.ask(query, user_role="hr") == expected
    assert assistant.ask("Архив", user_role="unknown") == expected


@pytest.mark.usefixtures("simulated_models")
def test_generated_refusal_has_no_sources(workspace, monkeypatch):
    from app import rag

    monkeypatch.setattr(llm, "BASE_URL", "https://example.invalid/v1")
    monkeypatch.setattr(rag, "complete", lambda *_: "Недостаточно данных")
    assert RAG().ask("Архив") == {"answer": "Недостаточно данных", "sources": []}


@pytest.mark.usefixtures("simulated_models")
def test_model_failure_remains_a_technical_error(workspace, monkeypatch):
    monkeypatch.setattr(llm, "BASE_URL", "https://example.invalid/v1")

    def fail(*args, **kwargs):
        raise URLError("TEST_PRIVATE")

    monkeypatch.setattr(llm.urllib.request, "urlopen", fail)
    with pytest.raises(ValueError) as failure:
        RAG().ask("Архив")
    assert "TEST_PRIVATE" not in str(failure.value)
    monkeypatch.setattr(sys, "argv", ["app.cli", "Архив"])
    with pytest.raises(SystemExit) as error:
        runpy.run_module("app.cli", run_name="__main__")
    assert error.value.code not in (None, 0)
    assert "TEST_PRIVATE" not in str(error.value)
    assert "Недостаточно данных" not in str(error.value)


def test_malformed_search_output_is_not_insufficient_data(workspace, monkeypatch):
    from app import rag

    monkeypatch.setattr(Retriever, "_search_selected", lambda *a, **kw: [{"text": 1}])
    monkeypatch.setattr(rag, "complete", lambda *_: pytest.fail("unchecked input"))
    with pytest.raises(ValueError):
        RAG().ask("Архив")


def test_cli_refusal_is_exact(workspace, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["app.cli", "Ледокол"])
    runpy.run_module("app.cli", run_name="__main__")
    assert capsys.readouterr() == ("Недостаточно данных\n", "")
