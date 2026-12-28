"""One request deadline shared by simulated model calls. No external requests."""

import io
import json
import runpy
import sys
from threading import Event

import pytest

from app import llm, rag


@pytest.fixture
def models(tmp_path, monkeypatch, permit_models):
    permit_models("https://unused.invalid/v1")
    monkeypatch.chdir(tmp_path)
    docs = tmp_path / "data/docs"
    docs.mkdir(parents=True)
    (docs / "lens.md").write_text("---\naccess: public\n---\nЛинза синяя.")
    monkeypatch.setattr(llm, "BASE_URL", "https://unused.invalid/v1")
    monkeypatch.setattr(llm, "API_KEY", "")
    elapsed = [0.0]
    calls = []
    monkeypatch.setattr(llm, "monotonic", lambda: elapsed[0])
    durations = [80.0, 39.0]

    def transport(request, remaining):
        calls.append(("generator", remaining))
        elapsed[0] += durations[0]
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "Синяя."}}]}).encode())

    def check(prompt, answer, remaining):
        calls.append(("judge", remaining))
        elapsed[0] += durations[1]
        return True

    monkeypatch.setattr(llm, "transport", transport)
    monkeypatch.setattr(llm, "JUDGE_ENABLED", True)
    monkeypatch.setattr(llm, "confirm", check)
    return calls, durations


def test_remaining_time_is_shared_and_reset_only_on_a_new_query(models):
    calls, _ = models
    assistant = rag.RAG()
    for _ in range(2):
        assert assistant.ask("Линза")["answer"].startswith("Синяя.\n\nНайденные источники")
    assert calls == [("generator", 300), ("judge", 220)] * 2


def test_review_can_finish_after_the_old_limit_before_the_shared_deadline(models):
    calls, durations = models
    durations[:] = [80, 219]
    result = rag.RAG().ask("Линза")
    assert result["answer"].startswith("Синяя.\n\nНайденные источники")
    assert result["sources"] == ["lens.md"]
    assert calls == [("generator", 300), ("judge", 220)]


@pytest.mark.parametrize("generation, review, expected", [
    (300, 0, [("generator", 300)]),
    (290, 11, [("generator", 300), ("judge", 10)]),
    (20, 280, [("generator", 300), ("judge", 280)]),
])
def test_deadline_excludes_late_results_and_cli_sources(
    models, generation, review, expected, capsys, monkeypatch,
):
    calls, durations = models
    durations[:] = [generation, review]
    monkeypatch.setattr(sys, "argv", ["app.cli", "Линза"])
    with pytest.raises(SystemExit) as error:
        runpy.run_module("app.cli", run_name="__main__")
    assert error.value.code == "Техническая ошибка обработки запроса."
    assert capsys.readouterr() == ("", "")
    assert calls == expected


def test_slow_transport_cannot_hold_caller_or_start_review(models, monkeypatch):
    calls, _ = models
    release = Event()
    monkeypatch.setattr(llm, "MODEL_SECONDS", 0.05)

    def stalled(request, remaining):
        calls.append(("generator", remaining))
        release.wait(2)
        return io.BytesIO(b'{"choices":[{"message":{"content":"late"}}]}')

    monkeypatch.setattr(llm, "transport", stalled)
    try:
        with pytest.raises(ValueError):
            rag.RAG().ask("Линза")
    finally:
        release.set()
    assert calls == [("generator", 0.05)]


@pytest.mark.parametrize("which", ["transport", "confirm"])
def test_failure_never_retries_by_itself(models, monkeypatch, which):
    calls, _ = models

    def fail(*args):
        calls.append(("error", args[-1]))
        raise ConnectionError("simulation")

    monkeypatch.setattr(llm, which, fail)
    with pytest.raises(ValueError):
        rag.RAG().ask("Линза")
    assert calls == ([("error", 300)] if which == "transport"
                     else [("generator", 300), ("error", 220)])


def test_lost_reply_never_duplicates_completed_work(models, monkeypatch):
    calls, _ = models
    completed = []

    def lost_reply(request, remaining):
        completed.append(request.data)
        raise ConnectionResetError("unknown remote outcome")

    monkeypatch.setattr(llm, "transport", lost_reply)
    with pytest.raises(ValueError):
        rag.RAG().ask("Линза")
    assert len(completed) == 1 and not calls


def test_review_timeout_counts_as_error_and_preserves_rank(models):
    from eval.run_eval import Case, evaluate

    _, durations = models
    durations[:] = [50, 251]
    events = []
    system = rag.RAG(observe=events.append)
    report = evaluate(
        [Case(question="Линза", expected="[ОТКАЗ]"),
         Case(question="Линза", expected="Синяя.", acl="public", gold_source="lens.md")],
        system.ask, lambda *_: True, {"lens.md"}, observations=events,
    )
    assert report.summary.refusals["denied"].technical_errors == 1
    assert report.summary.correct_denied == 0 and report.summary.false_refusals == 0
    assert report.cases[1].rank == 1 and report.cases[1].error == "processing_error"
    assert all(case.passed is None and not case.blocked for case in report.cases)


def test_offline_and_empty_search_do_not_start_model_clock(models, monkeypatch):
    calls, _ = models
    monkeypatch.setattr(llm, "monotonic", lambda: pytest.fail("unexpected model budget"))
    assert rag.RAG().ask("Облако") == {"answer": "Недостаточно данных", "sources": []}
    monkeypatch.setattr(llm, "BASE_URL", "")
    assert rag.RAG().ask("Линза")["answer"].startswith("Найденные источники")
    assert not calls


def test_attempt_limits_are_separate_and_do_not_reset_the_deadline(models):
    calls, _ = models
    budget = llm.ModelBudget()

    def attempt(remaining):
        calls.append(("request", remaining))
        raise ConnectionError()

    for role in ("generator", "judge"):
        for _ in range(2):
            with pytest.raises(ConnectionError):
                budget.call(role, attempt)
        with pytest.raises(ValueError, match="attempt limit"):
            budget.call(role, attempt)
    assert len(calls) == 4


@pytest.fixture
def retry_clock(models, monkeypatch):
    current = [0.0]
    pauses = []

    def pause(seconds):
        pauses.append(seconds)
        current[0] += seconds

    monkeypatch.setattr(llm, "monotonic", lambda: current[0])
    monkeypatch.setattr(llm, "sleep", pause)
    return current, pauses


def test_transient_failure_retries_only_affected_step_with_shared_time(retry_clock, monkeypatch):
    from urllib.error import URLError

    current, pauses = retry_clock
    sends, reviews = [], []

    def send(request, remaining):
        sends.append((request.data, remaining))
        current[0] += 2
        if len(sends) < 2:
            raise URLError(ConnectionRefusedError())
        return io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')

    def review(prompt, answer, remaining):
        reviews.append((prompt, answer, remaining))
        current[0] += 1
        if len(reviews) < 2:
            raise ConnectionRefusedError()
        return True

    monkeypatch.setattr(llm, "transport", send)
    monkeypatch.setattr(llm, "confirm", review)
    assert rag.RAG().ask("Линза")["answer"].startswith("ok\n\nНайденные источники")
    assert [t for _, t in sends] == [300, 295]
    assert [t for _, _, t in reviews] == [293, 289]
    assert len({body for body, _ in sends}) == 1
    assert all(item[:2] == reviews[0][:2] for item in reviews)
    assert pauses == [3] * 2


@pytest.mark.parametrize("role", ["transport", "confirm"])
def test_transient_failure_stops_after_one_repeat(retry_clock, monkeypatch, role):
    _, pauses = retry_clock
    seen = []

    def unavailable(*args):
        seen.append(args[-1])
        raise ConnectionRefusedError()

    monkeypatch.setattr(llm, role, unavailable)
    with pytest.raises(ValueError):
        rag.RAG().ask("Линза")
    assert seen == [300, 297] and pauses == [3]


@pytest.mark.parametrize("status, wait, pauses", [
    (503, None, [3]), (429, "7", [7]), (503, "1", [3]),
    (503, "120", [120]), (503, "300", []), (503, "invalid", []),
    (401, None, []), (400, None, []),
    (500, None, []), (504, None, []),
])
def test_server_delay_obeys_remaining_time_and_status(retry_clock, status, wait, pauses):
    from email.message import Message
    from urllib.error import HTTPError

    _, slept = retry_clock
    calls = []

    def send(remaining):
        calls.append(remaining)
        if len(calls) == 1:
            headers = Message()
            if wait is not None:
                headers["Retry-After"] = wait
            raise HTTPError("https://unused.invalid", status, "offline", headers, None)
        return True

    budget = llm.ModelBudget()
    if pauses:
        assert budget.call("generator", send) is True
    else:
        with pytest.raises(OSError):
            budget.call("generator", send)
    assert slept == pauses and len(calls) == 1 + len(pauses)


def test_no_retry_if_delay_would_exhaust_deadline(retry_clock):
    current, pauses = retry_clock
    calls = []

    def unavailable(remaining):
        calls.append(remaining)
        current[0] += 297
        raise ConnectionRefusedError()

    with pytest.raises(OSError):
        llm.ModelBudget().call("judge", unavailable)
    assert calls == [300] and not pauses


def test_server_date_and_clock_overrun_prevent_late_start(retry_clock, monkeypatch):
    from email.message import Message
    from email.utils import formatdate
    from urllib.error import HTTPError

    current, pauses = retry_clock
    calls = []
    monkeypatch.setattr(llm, "time", lambda: 1000.0)

    def defer(remaining):
        calls.append(remaining)
        headers = Message()
        headers["Retry-After"] = formatdate(1009, usegmt=True)
        raise HTTPError("https://unused.invalid", 503, "offline", headers, None)

    def oversleep(seconds):
        pauses.append(seconds)
        current[0] += 300

    monkeypatch.setattr(llm, "sleep", oversleep)
    with pytest.raises(TimeoutError):
        llm.ModelBudget().call("judge", defer)
    assert calls == [300] and pauses == [9]


@pytest.mark.parametrize("error", [TimeoutError(), ConnectionResetError(), PermissionError()])
def test_no_retry_for_ambiguous_or_forbidden_operation(retry_clock, error):
    _, pauses = retry_clock
    calls = []

    def fail(remaining):
        calls.append(remaining)
        raise error

    with pytest.raises(type(error)):
        llm.ModelBudget().call("generator", fail)
    assert calls == [300] and not pauses


@pytest.mark.parametrize("elapsed, expected", [(2, [300]), (0.5, [300, 0.5])])
def test_review_assembly_is_charged_before_sending(
    retry_clock, monkeypatch, permit_models, elapsed, expected,
):
    from app import judge
    from app.settings import ModelSettings

    current, pauses = retry_clock
    permit_models("https://unused.invalid/v1", "https://review.invalid/v1")
    monkeypatch.setattr(llm, "JUDGE", ModelSettings(
        base_url="https://review.invalid/v1", model="fixture", api_key="",
    ))
    monkeypatch.setattr(llm, "confirm", None)
    monkeypatch.setattr(judge, "INSTRUCTION", "Review")
    build = judge.Candidate.build
    sends = []

    def assemble(prompt, answer):
        current[0] += elapsed
        return build(prompt, answer)

    def send(req, remaining):
        sends.append(remaining)
        if len(sends) == 1:
            current[0] += 299
        return io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')

    monkeypatch.setattr(judge.Candidate, "build", staticmethod(assemble))
    monkeypatch.setattr(llm, "transport", send)
    with pytest.raises(ValueError, match="^response preparation failed$"):
        rag.RAG().ask("Линза")
    assert sends == expected and not pauses
