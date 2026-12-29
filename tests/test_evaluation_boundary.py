"""Separation of general measurements and the frozen historical rubric."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from eval.history import Run
from eval.metrics import Case
from eval.source_trial import experiment, summarize_trials

ROOT = Path(__file__).resolve().parents[1]


def cli(folder, *args):
    return subprocess.run(
        [sys.executable, "-B", "-m", "eval.run_eval", *args],
        cwd=folder, capture_output=True, timeout=30,
        env={"PYTHONPATH": str(ROOT), "PATH": os.environ["PATH"],
             "LLM_BASE_URL": "", "LLM_API_KEY": ""},
    )


def corpus(folder, fact):
    docs = folder / "data/docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "atlas.md").write_text("---\naccess: public\n---\n" + fact)
    questions = folder / "eval/questions.jsonl"
    questions.parent.mkdir(exist_ok=True)
    row = Case(question="Витраж", expected=fact, acl="public",
               gold_source="atlas.md", evidence=[fact])
    filler = Case(question="Облако")
    questions.write_text("\n".join(c.model_dump_json() for c in (filler, row)) + "\n")
    return docs, questions


@pytest.mark.parametrize("fact", ["Витраж лазурный.", "Витраж янтарный."])
def test_order_and_changed_facts_do_not_select_a_rubric(tmp_path, monkeypatch, fact):
    monkeypatch.chdir(tmp_path)
    docs, questions = corpus(tmp_path, fact)
    (docs / "atlas.md").write_text("---\naccess: public\n---\n" + fact + " Открыто ежедневно.")
    records = questions.read_text().splitlines()
    for position in (1, 0):
        rows = experiment(docs, questions)
        obs = rows[position]
        assert obs.evidence_rank == 1
        assert obs.variants["both"].first_restored is True
        assert obs.variants["both"].block.whole is True
        records.reverse()
        questions.write_text("\n".join(records) + "\n")


def test_default_run_without_tests_package_and_without_evidence(tmp_path):
    _, questions = corpus(tmp_path, "Витраж зелёный.")
    # An installation without the historical test helpers must still work.
    (tmp_path / "tests.py").write_text("raise AssertionError('test import')")
    case = Case.model_validate_json(questions.read_text().splitlines()[1])
    questions.write_text(case.model_copy(update={"evidence": []}).model_dump_json() + "\n")
    result = cli(tmp_path, "--record")
    assert result.returncode == 0
    report = Run.model_validate_json(result.stdout)
    assert report.conditions.criterion == "reference_or_excerpt"
    assert report.previews and report.previews[0].fragment_rank is None
    assert report.previews[0].checks.whole is None
    assert report.previews[0].checks.integrity is True
    assert report.previews[0].checks.first_restored is True
    assert report.summary.hit_at_1 == 1 and report.summary.faithfulness is None
    assert b"atlas.md" not in result.stdout + result.stderr


def test_original_set_uses_only_explicit_evidence_by_default():
    docs, questions = Path("data/docs"), Path("eval/questions.jsonl")
    rows = experiment(docs, questions)
    assert len(rows) == 15
    assert all(row.evidence_rank is None for row in rows)
    assert summarize_trials(rows).whole.evaluated == 0
    assert summarize_trials(rows).first.evaluated == 11


def test_source_checks_measure_unlabelled_excerpts_without_scoring_answers(tmp_path):
    _, questions = corpus(tmp_path, "Витраж янтарный.")
    with questions.open("a") as stream:
        stream.write(Case(question="Витраж").model_dump_json() + "\n")
    result = cli(tmp_path, "--source-checks")
    assert result.returncode == 0 and not result.stderr
    summary = json.loads(result.stdout)["both"]
    assert summary["unscored"] == 2
    assert summary.get("unscored_integrity") == {"passed": 1, "evaluated": 1}
    assert summary["whole"] == {"passed": 1, "evaluated": 1}
    assert summary["original"] == {"passed": 0, "evaluated": 1}
    report = Run.model_validate_json(cli(tmp_path, "--record").stdout)
    assert report.previews and report.previews[0].checks.integrity is None
    assert report.previews[2].checks.integrity is True
    assert report.previews[2].checks.whole is None
    assert report.cases[2].passed is None and report.cases[2].error == "no_reference"


def test_model_output_without_reference_has_no_formal_answer_match(tmp_path):
    from app.judge import Candidate
    from app.llm import Prompt
    from app.sources import source_block
    from eval.metrics import Answer
    from eval.source_trial import observe_block, retrieve

    fact = "Витраж алый."
    docs, _ = corpus(tmp_path, fact)
    case = Case(question="Витраж", acl="public", gold_source="atlas.md", evidence=[fact])
    snapshot = retrieve(docs, case.question)
    block = source_block(snapshot)
    prompt = Prompt(question=case.question, fragments=block.fragments)
    reply = Answer(answer=fact + "\n\n" + block.text, sources=list(block.names))
    result, rank = observe_block(docs, 1, case, snapshot, reply,
                                 model_inputs=(prompt, Candidate.build(prompt, fact)))
    assert rank is None and result.score.rank == 1
    assert result.generated_match is result.score.passed is None
    assert result.block.integrity and result.block.whole is None


def test_historical_source_checks_require_an_explicit_switch():
    result = cli(ROOT, "--source-checks", "--historical")
    assert result.returncode == 0
    summary = json.loads(result.stdout)["both"]
    assert summary["criterion"] == "historical"
    assert summary["whole"] == {"passed": 11, "evaluated": 11}
    assert summary["first_restored"] == {"passed": 9, "evaluated": 11}


def test_historical_source_checks_reproduce_the_pre_heading_search():
    from eval.retrieval_trial import Variant, experiment as retrieval

    baseline = retrieval(Path("data/docs"), Path("eval/questions.jsonl"), Variant(), historical=True)
    rows = [row.trial for row in baseline.rows if row.trial.score.group == "public"]
    assert len(rows) == 11
    whole = [trial.block.whole for trial in rows]
    first = [trial.first_restored for trial in rows]
    assert None not in whole and whole.count(True) == 10
    assert None not in first and first.count(True) == 9


@pytest.mark.parametrize("flag", ["--source-checks", "--record", "--summary-only"])
def test_historical_rubric_refuses_other_inputs(tmp_path, flag):
    corpus(tmp_path, "Витраж зелёный.")
    result = cli(tmp_path, flag, "--historical")
    assert result.returncode == 2 and b"incomparable" in result.stderr
    assert not result.stdout and not (tmp_path / "eval/runs").exists()
    assert cli(ROOT, flag, "--historical", "--dataset", "development").returncode == 2


@pytest.mark.parametrize("change", ["none", "generator", "judge", "output", "names", "refused"])
def test_model_review_checks_both_inputs_and_actual_output(tmp_path, change):
    from app.judge import Candidate
    from app.llm import Prompt
    from app.sources import source_block
    from eval.metrics import Answer
    from eval.source_trial import observe_block, retrieve

    fact = "Витраж перламутровый."
    docs, questions = corpus(tmp_path, fact)
    case = Case.model_validate_json(questions.read_text().splitlines()[1])
    snapshot = retrieve(docs, case.question)
    block = source_block(snapshot)
    prompt = Prompt(question=case.question, fragments=block.fragments)
    other = Prompt(question=case.question, fragments=("Другой контекст.",))
    candidate = Candidate.build(other if change == "judge" else prompt, fact)
    actual = Answer(
        answer=("Искажение" if change == "output" else fact) + "\n\n" + block.text,
        sources=[] if change == "names" else list(block.names),
    )
    if change == "refused":
        actual = Answer(answer="Недостаточно данных", sources=[])
    trial, rank = observe_block(
        docs, 40, case, snapshot, actual,
        model_inputs=(other if change == "generator" else prompt, candidate),
    )
    assert rank == 1 and trial.first_restored
    assert trial.block.whole == trial.block.integrity == (change == "none")
    assert trial.generated_match is (True if change == "none" else None)
    assert trial.score.false_refusal == (change == "refused")
    assert "перламутровый" not in trial.model_dump_json()


@pytest.mark.parametrize("change", ["none", "generator", "output", "names", "refused"])
def test_generator_only_checks_actual_context_and_output(tmp_path, change):
    from app.llm import Prompt
    from app.sources import source_block
    from eval.metrics import Answer
    from eval.source_trial import observe_block, retrieve

    fact = "Витраж бронзовый."
    docs, questions = corpus(tmp_path, fact)
    case = Case.model_validate_json(questions.read_text().splitlines()[1])
    snapshot = retrieve(docs, case.question)
    block = source_block(snapshot)
    fragments = ("Другой контекст.",) if change == "generator" else block.fragments
    prompt = Prompt(question=case.question, fragments=fragments)
    actual = Answer(
        answer=("Искажение" if change == "output" else fact) + "\n\n" + block.text,
        sources=[] if change == "names" else list(block.names),
    )
    if change == "refused":
        actual = Answer(answer="Недостаточно данных", sources=[])
    trial, rank = observe_block(docs, 1, case, snapshot, actual, model_inputs=(prompt, fact))
    assert rank == 1 and trial.block.integrity == (change == "none")
    assert trial.generated_match is (True if change == "none" else None)
    assert trial.score.false_refusal == (change == "refused")
    assert "бронзовый" not in trial.model_dump_json()


@pytest.mark.parametrize("change", ["replace", "remove", "add_evidence"])
def test_scoring_keeps_the_document_seen_by_the_request(tmp_path, change):
    from app.llm import Prompt
    from app.sources import source_block
    from eval.metrics import Answer
    from eval.source_trial import observe_block, retrieve

    original = "Витраж хранится пять суток."
    other = "Витраж хранится трое суток."
    docs, _ = corpus(tmp_path, original)
    case = Case(question="Витраж", expected="Пять суток.", acl="public",
                gold_source="atlas.md", evidence=["пять суток"])
    snapshot = retrieve(docs, case.question)
    block = source_block(snapshot)
    prompt = Prompt(question=case.question, fragments=block.fragments)
    generated = original + " Зал открыт." if change == "add_evidence" else original
    actual = Answer(answer=generated + "\n\n" + block.text, sources=list(block.names))

    def measure():
        return observe_block(docs, 1, case, snapshot, actual, model_inputs=(prompt, generated))

    baseline, rank = measure()
    assert rank == 1 and baseline.first_unrestored and baseline.first_restored
    assert baseline.generated_match is (change != "add_evidence")
    if change == "remove":
        (docs / "atlas.md").unlink()
    else:
        corpus(tmp_path, generated if change == "add_evidence" else other)
    assert measure() == (baseline, rank)
    current = retrieve(docs, case.question)
    assert current != snapshot
    assert bool(current.selected) == (change != "remove")


@pytest.mark.parametrize("historical", [False, True])
def test_evaluate_uses_observed_evidence_even_if_disk_changes(tmp_path, monkeypatch, historical):
    from app.rag import RAG
    from eval.run_eval import answer_matcher, evaluate

    fact = "Базы данных. Срок хранения согласован."
    excerpt = "Базы данных — хранение 14 дней."
    docs, _ = corpus(tmp_path, excerpt)
    case = Case(question="Базы данных", expected="14 дней", acl="public",
                gold_source="atlas.md", evidence=["хранение 14 дней"])
    events = []
    engine = RAG(docs, observe=events.append)
    monkeypatch.chdir(tmp_path)

    def ask(question):
        result = engine.ask(question)
        assert excerpt in result["answer"]
        corpus(tmp_path, fact)
        return {"answer": excerpt, "sources": result["sources"]}

    report = evaluate([case], ask, answer_matcher(docs, historical=historical),
                      {"atlas.md"}, observations=events)
    assert report.cases[0].error is None and report.cases[0].passed


@pytest.mark.parametrize("historical", [False, True])
def test_missing_snapshot_source_cannot_supply_evidence(tmp_path, monkeypatch, historical):
    from app.sources import Snapshot
    from eval.run_eval import answer_matcher

    excerpt = "Базы данных — хранение 14 дней."
    docs, _ = corpus(tmp_path, excerpt)
    case = Case(question="Базы данных", expected="14 дней", acl="public",
                gold_source="atlas.md", evidence=["хранение 14 дней"])
    monkeypatch.chdir(tmp_path)
    matcher = answer_matcher(docs, historical=historical)
    assert matcher(1, excerpt, case)
    frozen = matcher.for_snapshot(Snapshot(documents=(), selected=()))
    with monkeypatch.context() as locked:
        locked.setattr(Path, "read_text", lambda *_a, **_kw: pytest.fail("Unexpected file read"))
        assert not frozen(1, excerpt, case)


def test_comparison_rejects_different_rubrics_even_for_the_same_data(tmp_path):
    from eval.history import Incomparable, compare

    corpus(tmp_path, "Витраж пурпурный.")
    report = Run.model_validate_json(cli(tmp_path, "--summary-only").stdout)
    other = report.model_copy(update={
        "conditions": report.conditions.model_copy(update={"criterion": "historical"}),
    })
    with pytest.raises(Incomparable):
        compare(report, other)


def test_general_fingerprint_ignores_only_historical_code(tmp_path, monkeypatch):
    from eval import history

    docs, questions = corpus(tmp_path, "Витраж белый.")
    evaluator = questions.parent / "history.py"
    evaluator.write_text("v1")
    monkeypatch.setattr(history, "__file__", str(evaluator))
    initial = history.conditions("regression", questions, docs)
    (questions.parent / "historical.py").write_text("archived")
    assert history.conditions("regression", questions, docs) == initial
    evaluator.write_text("v2")
    assert history.conditions("regression", questions, docs) != initial
