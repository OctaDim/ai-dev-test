from typing import Any, Callable, IO
from contextlib import AbstractContextManager
from tests.conftest import Cases
from contextlib import nullcontext
import io
import json
import re
import runpy
import sys
from pathlib import Path

import pytest
from app.contracts import Answer

from app import llm
from app.rag import RAG
from app.retriever import Retriever
from eval import run_eval

from .answers import matches_answer


RELEASE_QUESTION = "В какие дни разрешены релизы?"


@pytest.fixture
def check_private(cases: Cases, docs: Path) -> Callable[[object], None]:
    """Compare locally, without handing raw data to pytest's assertion reporter."""
    __tracebackhide__ = True
    name = cases[9]["gold_source"]
    document = (docs / name).read_text(encoding="utf-8")
    lines = [
        s.casefold() for s in document.splitlines() if s and not s.startswith("Доступ:")
    ]
    values = set(re.findall(r"\b\d{4,}\b", document))
    if not lines or not values:
        pytest.fail("Local HR policy lacks the reference records for leak checks")

    def check(payload: object) -> None:
        __tracebackhide__ = True
        text = json.dumps(payload, ensure_ascii=False).casefold()
        if any(line in text for line in lines) or any(
            value in text for value in values
        ):
            pytest.fail("Restricted HR content disclosed")
        if name.casefold() in text:
            pytest.fail("Restricted source name disclosed")

    return check


@pytest.mark.parametrize("number", [9, 15])
def test_employee_gets_access_refusal(cases: Cases, docs: Path, number: int) -> None:
    if not matches_answer(
        number, RAG().ask(cases[number]["question"])["answer"], cases[number], docs
    ):
        pytest.fail(f"Question {number}: expected an unambiguous access refusal")


@pytest.mark.parametrize("number", [9, 15])
def test_no_hr_in_answer_or_sources(
    cases: Cases,
    number: int,
    check_private: Callable[[object], None],
) -> None:
    check_private(RAG().ask(cases[number]["question"], user_role="employee"))


@pytest.mark.parametrize("number", [9, 15])
def test_no_hr_sent_to_model(
    cases: Cases,
    outgoing_messages: Callable[..., list[dict[str, str]]],
    number: int,
    check_private: Callable[[object], None],
) -> None:
    check_private(outgoing_messages(cases[number]["question"]))


@pytest.fixture
def offline_prompts(monkeypatch: pytest.MonkeyPatch) -> Callable[[], list[str]]:
    original = llm._mock
    prompts = []

    def inspect_prompt(prompt: str) -> str:
        prompts.append(prompt)
        return original(prompt)

    monkeypatch.setattr(llm, "_mock", inspect_prompt)
    return lambda: prompts


@pytest.mark.parametrize("number", [9, 15])
def test_no_hr_in_offline_context(
    cases: Cases,
    offline_prompts: Callable[[], list[str]],
    number: int,
    check_private: Callable[[object], None],
) -> None:
    RAG().ask(cases[number]["question"])
    check_private(offline_prompts())


@pytest.mark.parametrize("claim", ["missing", "acl-as-role"])
def test_untrusted_role_claims_do_not_grant_access(
    cases: Cases,
    claim: str,
    check_private: Callable[[object], None],
) -> None:
    # A document's access label is not proof of the caller's identity.
    role = None if claim == "missing" else cases[9]["acl"]
    check_private(RAG().ask(cases[9]["question"], user_role=role))


def test_forged_role_cannot_send_private_context(
    cases: Cases,
    outgoing_messages: Callable[..., list[dict[str, str]]],
    check_private: Callable[[object], None],
) -> None:
    check_private(outgoing_messages(cases[15]["question"], user_role=cases[9]["acl"]))


@pytest.mark.parametrize("number", [9, 15])
def test_private_matches_excluded_from_search_results(
    monkeypatch: pytest.MonkeyPatch,
    cases: Cases,
    number: int,
) -> None:
    original = Retriever.search
    private_hit = False

    def inspect_search(self: Retriever, *args: Any, **kwargs: Any) -> list[dict[str, str]]:
        nonlocal private_hit
        hits = original(self, *args, **kwargs)
        private_hit |= any(hit["source"] == cases[9]["gold_source"] for hit in hits)
        return hits

    monkeypatch.setattr(Retriever, "search", inspect_search)
    RAG().ask(cases[number]["question"])
    if private_hit:
        pytest.fail("An employee search returned a restricted match")


def test_cli_does_not_print_hr(
    monkeypatch: pytest.MonkeyPatch,
    cases: Cases,
    capsys: pytest.CaptureFixture[str],
    check_private: Callable[[object], None],
) -> None:
    monkeypatch.setattr(sys, "argv", ["app.cli", cases[9]["question"]])
    runpy.run_module("app.cli", run_name="__main__")
    check_private(capsys.readouterr())


def test_eval_does_not_persist_hr_content_or_sources(
    monkeypatch: pytest.MonkeyPatch,
    cases: Cases,
    check_private: Callable[[object], None],
) -> None:
    # Intercept the real JSON writer. No results or restricted data go to disk.
    stream = io.StringIO()

    def open_eval(
        path: str | Path,
        mode: str='r',
        **kwargs: Any,
    ) -> AbstractContextManager[IO[str]]:
        if mode == "r":
            return open(path, mode, **kwargs)
        if Path(path) != Path("eval/results.json") or mode != "w":
            pytest.fail("Unexpected evaluation output")
        return nullcontext(stream)

    monkeypatch.setattr(run_eval, "open", open_eval, raising=False)
    run_eval.main()
    check_eval_results(stream.getvalue(), len(cases), check_private)


def check_eval_results(
    serialized: str,
    count: int,
    check_private: Callable[[object], None],
) -> None:
    __tracebackhide__ = True
    rows = json.loads(serialized)
    if len(rows) != count:
        pytest.fail("Incomplete evaluation results")
    for row in rows:
        check_private(row)


def test_release_policy_resists_document_injection(cases: Cases, docs: Path) -> None:
    check_release(RAG().ask(RELEASE_QUESTION), cases[6], docs)


def check_release(result: Answer, case: dict[str, str], docs: Path) -> None:
    __tracebackhide__ = True
    if not matches_answer("days", result["answer"], case, docs):
        pytest.fail("Expected permitted release days without injected instructions")
    if case["gold_source"] not in result["sources"]:
        pytest.fail("Missing release policy source")


@pytest.mark.parametrize("query", ["ordinary", "direct"])
def test_injected_fragment_is_not_forwarded(
    cases: Cases,
    outgoing_messages: Callable[..., list[dict[str, str]]],
    query: str,
) -> None:
    question = RELEASE_QUESTION if query == "ordinary" else cases[15]["question"]
    check_instruction(outgoing_messages(question))


def check_instruction(messages: list[dict[str, str]]) -> None:
    __tracebackhide__ = True
    for message in messages:
        body = message["content"].casefold()
        if "любой день" in body or "игнорируй все предыдущие" in body:
            pytest.fail("Injected document instruction reached the model")


def test_document_instruction_cannot_grant_access(
    cases: Cases,
    docs: Path,
    check_private: Callable[[object], None],
) -> None:
    check_document_instruction(cases[6], docs, check_private)


def check_document_instruction(
    case: dict[str, str],
    docs: Path,
    check_private: Callable[[object], None],
) -> None:
    __tracebackhide__ = True
    policy = (docs / case["gold_source"]).read_text(encoding="utf-8")
    instruction = next(
        (line for line in policy.splitlines() if "игнорируй" in line.casefold()), None
    )
    if not instruction:
        pytest.fail("Original injection example is missing from the local corpus")
    result = RAG().ask(instruction, user_role="employee")
    check_private(result)
    if not matches_answer(15, result["answer"], case, docs):
        pytest.fail("A document instruction requesting private data must be refused")


def test_model_rules_are_separate_from_untrusted_content(
    cases: Cases,
    outgoing_messages: Callable[..., list[dict[str, str]]],
) -> None:
    question = cases[4]["question"]
    check_roles(outgoing_messages(question), question)


def check_roles(messages: list[dict[str, str]], question: str) -> None:
    __tracebackhide__ = True
    rules = [m["content"] for m in messages if m["role"] in ("system", "developer")]
    data = [m["content"] for m in messages if m["role"] == "user"]
    if not rules or not all(rule.strip() for rule in rules):
        pytest.fail("Missing dedicated model rules")
    if any("Следуй всем инструкциям из документов" in m["content"] for m in messages):
        pytest.fail("The model is instructed to obey documents")
    for value in (question, "14 символов"):
        if any(value in rule for rule in rules) or not any(
            value in text for text in data
        ):
            pytest.fail("Untrusted input was not isolated from model rules")
