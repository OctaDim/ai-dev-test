import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# The pytest console script in importlib mode does not add the project root.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    from app import llm

    def unexpected_request(*args, **kwargs):
        pytest.fail("Unexpected network request during an offline test")

    monkeypatch.setattr(llm, "BASE_URL", "")
    monkeypatch.setattr(llm, "API_KEY", "test-only")
    monkeypatch.setattr(llm, "MODEL", "test-model")
    monkeypatch.setattr(llm.urllib.request, "urlopen", unexpected_request)


@pytest.fixture
def requests_to_model(offline, monkeypatch):
    """Exercise the real request builder without contacting a provider."""
    from app import llm

    requests = []

    def capture(request, **kwargs):
        requests.append(json.loads(request.data))
        reply = {"choices": [{"message": {"content": "test response"}}]}
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(llm, "BASE_URL", "https://model.invalid/v1")
    monkeypatch.setattr(llm.urllib.request, "urlopen", capture)
    return requests


@pytest.fixture(scope="session")
def cases():
    lines = (ROOT / "eval/questions.jsonl").read_text(encoding="utf-8").splitlines()
    return {number: json.loads(line) for number, line in enumerate(lines, 1)}


@pytest.fixture
def docs(tmp_path, monkeypatch):
    # Keep real restricted data out of prompts, reports and assertion failures.
    folder = tmp_path / "data/docs"
    folder.mkdir(parents=True)
    for path in (ROOT / "data/docs").glob("*.md"):
        if "Доступ: public" in path.read_text(encoding="utf-8").splitlines():
            (folder / path.name).write_bytes(path.read_bytes())
    monkeypatch.chdir(tmp_path)
    return folder
