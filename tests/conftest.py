import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def pytest_generate_tests(metafunc):
    """Use reference labels for test selection only, never to predict a processing stage."""
    groups = {"assignment_number": None, "denied_number": "denied", "missing_number": "missing"}
    for name, group in groups.items():
        if name not in metafunc.fixturenames:
            continue
        path = ROOT / "eval/questions.jsonl"
        if not path.is_file():
            # Collection needs no private data. The cases fixture requires it at execution.
            metafunc.parametrize(name, [pytest.param(None, id="missing-assignment")])
            continue
        from eval.metrics import Case

        numbers = [
            number for number, line in enumerate(path.read_bytes().splitlines(), 1)
            if group is None or Case.model_validate_json(line).group == group
        ]
        if not numbers or (group is not None and len(numbers) != 2):
            raise pytest.UsageError(f"Unexpected assignment size for {name}")
        metafunc.parametrize(name, numbers)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    from app import llm

    def unexpected_request(*args, **kwargs):
        pytest.fail("Unexpected network request during an offline test")

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(llm, "BASE_URL", "")
    monkeypatch.setattr(llm, "API_KEY", "")
    monkeypatch.setattr(llm, "JUDGE_ENABLED", False)
    monkeypatch.setattr(llm.urllib.request, "urlopen", unexpected_request)


@pytest.fixture
def permit_models(monkeypatch):
    """Authorize only the named synthetic endpoints and the working request fields."""
    from app import llm

    def permit(generator, judge=None):
        fields = frozenset({"instructions", "question", "fragments"})
        grants = [llm.Permit(
            role="generator", endpoint=generator + "/chat/completions", fields=fields,
        )]
        if judge:
            grants.append(llm.Permit(
                role="judge", endpoint=judge + "/chat/completions", fields=fields | {"answer"},
            ))
        monkeypatch.setattr(llm, "permits", tuple(grants))

    return permit


@pytest.fixture
def simulated_models(offline, monkeypatch, permit_models):
    """Exercise serialization and output with a local transport and simulated approval."""
    from app import llm

    permit_models("https://example.invalid/v1")

    def send(req, remaining):
        return llm.urllib.request.urlopen(req, timeout=remaining)

    monkeypatch.setattr(llm, "transport", send)
    monkeypatch.setattr(llm, "JUDGE_ENABLED", True)
    monkeypatch.setattr(llm, "confirm", lambda prompt, candidate, remaining: True)


@pytest.fixture
def outgoing_messages(simulated_models, monkeypatch, permit_models):
    """Inspect a real serialized request and stop before network I/O."""
    from app import llm
    from app.rag import RAG

    class RequestBlocked(Exception):
        pass

    def capture(request, **kwargs):
        raise RequestBlocked(json.loads(request.data)["messages"])

    def inspect(question, **kwargs):
        __tracebackhide__ = True
        try:
            RAG().ask(question, **kwargs)
        except RequestBlocked as blocked:
            return blocked.args[0]
        return []  # A local refusal can avoid the model entirely.

    permit_models("http://127.0.0.1:11434/v1")
    monkeypatch.setattr(llm, "BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setattr(llm.urllib.request, "urlopen", capture)
    return inspect


class Cases:
    """Prevent --showlocals from expanding the private reference names."""

    def __init__(self, lines):
        self._rows = {n: json.loads(line) for n, line in enumerate(lines, 1)}

    def __getitem__(self, number):
        return self._rows[number]

    def __len__(self):
        return len(self._rows)

    def sources(self):
        return {row["gold_source"] for row in self._rows.values() if row["gold_source"]}


@pytest.fixture(scope="session")
def cases():
    lines = (ROOT / "eval/questions.jsonl").read_text(encoding="utf-8").splitlines()
    return Cases(lines)


@pytest.fixture(scope="session", autouse=True)
def docs(cases):
    folder = ROOT / "data/docs"
    if any(not (folder / source).is_file() for source in cases.sources()):
        pytest.fail("The original local knowledge base is required in data/docs/")
    return folder
