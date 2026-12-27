"""User-facing technical failures are distinct from an empty search."""

import runpy
import sys

import pytest

from app import rag


@pytest.mark.parametrize("stage", ["load", "search", "generator", "invalid_result"])
def test_technical_error_boundary(stage, monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["app.cli", "Маятник"])
    folder = tmp_path / "data" / "docs"
    folder.mkdir(parents=True)
    if stage == "load":
        (folder / "invalid.md").write_bytes(b"---\naccess: public\n---\n\xff")
    else:
        (folder / "entry.md").write_text("---\naccess: public\n---\nМаятник TEST_BODY")

    def fail(*args, **kwargs):
        raise RuntimeError("TEST_PRIVATE")

    if stage == "search":
        monkeypatch.setattr(rag.Retriever, "_search_selected", fail)
    if stage == "generator":
        monkeypatch.setattr(rag.llm, "BASE_URL", "https://example.invalid/v1")
        monkeypatch.setattr(rag, "complete", fail)
    if stage == "invalid_result":
        monkeypatch.setattr(rag.RAG, "ask", lambda *_: {"answer": "TEST_PARTIAL"})
    with pytest.raises(SystemExit) as stop:
        runpy.run_module("app.cli", run_name="__main__")
    assert stop.value.code == "Техническая ошибка обработки запроса."
    assert capsys.readouterr() == ("", "")
