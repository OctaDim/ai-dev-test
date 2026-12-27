"""One request deadline shared by simulated model calls. No external requests."""

import json
import runpy
import sys
from threading import Event

import pytest

from app import llm, rag


@pytest.fixture
def models(tmp_path, monkeypatch):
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
        return json.dumps({"choices": [{"message": {"content": "Синяя."}}]}).encode()

    def check(prompt, answer, remaining):
        calls.append(("judge", remaining))
        elapsed[0] += durations[1]
        return True

    monkeypatch.setattr(llm, "transport", transport)
    monkeypatch.setattr(llm, "confirm", check)
    return calls, durations


def test_remaining_time_is_shared_and_reset_only_on_a_new_query(models):
    calls, _ = models
    assistant = rag.RAG()
    for _ in range(2):
        assert assistant.ask("Линза")["answer"].startswith("Синяя.\n\nНайденные источники")
    assert calls == [("generator", 120), ("judge", 40)] * 2


@pytest.mark.parametrize("generation, review, expected", [
    (120, 0, [("generator", 120)]),
    (110, 11, [("generator", 120), ("judge", 10)]),
    (20, 100, [("generator", 120), ("judge", 100)]),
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
        return b'{"choices":[{"message":{"content":"late"}}]}'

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
    assert calls == ([("error", 120)] if which == "transport"
                     else [("generator", 120), ("error", 40)])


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
    durations[:] = [50, 71]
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
        raise ConnectionRefusedError()

    for role in ("generator", "judge"):
        for _ in range(3):
            with pytest.raises(ConnectionRefusedError):
                budget.call(role, attempt)
        with pytest.raises(ValueError, match="attempt limit"):
            budget.call(role, attempt)
    assert len(calls) == 6
