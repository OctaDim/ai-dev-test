from __future__ import annotations
from typing import Callable, Never
from urllib.request import Request
import json
import os
import sys
from pathlib import Path

import pytest

for setting in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
    os.environ.pop(setting, None)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    from app import llm

    def unexpected_request(*args: object, **kwargs: object) -> Never:
        pytest.fail("Unexpected network request during an offline test")

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(llm, "BASE_URL", "")
    monkeypatch.setattr(llm, "API_KEY", "")
    monkeypatch.setattr(llm.transport, "open", unexpected_request)


@pytest.fixture
def outgoing_messages(
    offline: None,
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., list[dict[str, str]]]:
    """Inspect a real serialized request and stop before network I/O."""
    from app import llm
    from app.rag import RAG

    class RequestBlocked(Exception):
        pass

    def capture(request: Request, **kwargs: object) -> Never:
        assert isinstance(request.data, bytes)
        raise RequestBlocked(json.loads(request.data)["messages"])

    def inspect(question: str, *, user_role: str | None = "employee") -> list[dict[str, str]]:
        __tracebackhide__ = True
        try:
            RAG().ask(question, user_role)
        except RequestBlocked as blocked:
            return blocked.args[0]
        return []  # A local refusal can avoid the model entirely.

    monkeypatch.setattr(llm, "BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setattr(llm.transport, "open", capture)
    return inspect


class Cases:
    """Prevent --showlocals from expanding the private reference names."""

    def __init__(self, lines: list[str]) -> None:
        self._rows = {n: json.loads(line) for n, line in enumerate(lines, 1)}

    def __getitem__(self, number: int) -> dict[str, str]:
        return self._rows[number]

    def __len__(self) -> int:
        return len(self._rows)

    def sources(self) -> set[str]:
        return {row["gold_source"] for row in self._rows.values() if row["gold_source"]}


@pytest.fixture(scope="session")
def cases() -> Cases:
    lines = (ROOT / "eval/questions.jsonl").read_text(encoding="utf-8").splitlines()
    return Cases(lines)


@pytest.fixture(scope="session", autouse=True)
def docs(cases: Cases) -> Path:
    folder = ROOT / "data/docs"
    if any(not (folder / source).is_file() for source in cases.sources()):
        pytest.fail("The original local knowledge base is required in data/docs/")
    return folder
