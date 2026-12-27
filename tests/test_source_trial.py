"""No persisted context, raw questions or model calls during comparison."""

from pathlib import Path

from typing import Any

import pytest
from pydantic import ValidationError

from eval.metrics import Case
from eval.source_checks import Evidence
from eval.source_trial import MODES, compare, retrieve


def test_fixed_retrieval_and_independent_outcomes(tmp_path: Path):
    text = "Статус " + "раз " * 49 + "подтверждён."
    (tmp_path / "alpha.md").write_text("---\naccess: public\n---\n" + text)
    case = Case(question="Статус", expected="подтверждён", evidence=["подтверждён"],
                gold_source="alpha.md", acl="public")
    ref = Evidence(required=tuple(case.evidence), literal=case.expected)
    observed = retrieve(tmp_path, case.question)
    assert len(observed.selected) == 1
    for mode in MODES:
        trial = compare(tmp_path, 1, case, observed, ref, mode)
        assert trial.block.original is False and trial.score.rank == 1
        assert trial.first_raw is False
        assert trial.block.before == "none"
        assert trial.block.first == trial.block.whole == (mode in ("sentences", "both"))
        assert all(s not in trial.model_dump_json() for s in (case.question, "alpha", "раз"))
    hidden = tmp_path / "other.md"
    for body in ("Статус", "Статус " * 200):
        hidden.write_text("---\naccess: hr_only\n---\n" + body)
        assert retrieve(tmp_path, case.question) == observed
    hidden.unlink()
    assert retrieve(tmp_path, case.question) == observed


def test_refusal_keeps_distinct_groups_and_empty_block(tmp_path: Path):
    for expected, group in (("[ОТКАЗ]", "denied"), ("[НЕТ В БАЗЕ]", "missing")):
        case = Case(question="Пример", expected=expected)
        trial = compare(tmp_path, 1, case, retrieve(tmp_path, case.question), Evidence(), "both")
        assert trial.score.passed and trial.score.group == group
        assert trial.block.whole is None and trial.block.reason == "not_applicable"


def test_identical_chunks_keep_distinct_positions(tmp_path: Path):
    (tmp_path / "pair.md").write_text("---\naccess: public\n---\n" + "Раз " * 100)
    snapshot = retrieve(tmp_path, "раз")
    assert [hit.start for hit in snapshot.selected] == [0, 200]
    with pytest.raises(ValidationError):
        invalid: Any = "combined"
        compare(tmp_path, 1, Case(question="?"), snapshot, Evidence(), invalid)


def test_experiment_preserves_unscored_and_repeats(tmp_path: Path):
    from eval.source_trial import experiment

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "item.md").write_text("---\naccess: public\n---\nЗнак выдаётся на год.")
    rows = [Case(question="Знак", expected="год", evidence=["на год"], acl="public",
                 gold_source="item.md"), Case(question="Знак")]
    questions = tmp_path / "questions.jsonl"
    questions.write_text("".join(row.model_dump_json() + "\n" for row in rows))
    results = experiment(docs, questions)
    assert len(results) == 2
    assert all(list(row.variants) == list(MODES) for row in results)
    assert results[0].variants["both"].block.whole
    assert results[1].variants["both"].block.reason == "no_reference"
    assert "Знак" not in results[0].model_dump_json()
    questions.write_text("{}\n")
    with pytest.raises(ValueError):
        experiment(docs, questions)


def test_original_regression_uses_public_corpus_without_changing_references():
    from eval.source_trial import experiment

    questions = Path("eval/questions.jsonl")
    original = questions.read_bytes()
    rows = experiment(Path("data/docs"), questions)
    assert len(rows) == 15
    assert all(len(row.variants) == 4 for row in rows)
    assert questions.read_bytes() == original


def test_profile_and_unavailable_or_ambiguous_inputs(tmp_path: Path):
    from eval.source_trial import Snapshot, experiment, prepare

    questions = tmp_path / "questions.jsonl"
    questions.write_text(Case(question="Пример").model_dump_json())
    with pytest.raises(ValueError):
        experiment(tmp_path / "absent", questions)
    with pytest.raises(ValueError):
        experiment(tmp_path, Path("eval/questions.jsonl"))
    row, = experiment(tmp_path, questions, profile=True)
    assert all(len(row.costs[mode].cpu_ns.samples) == 5 for mode in MODES)
    (tmp_path / "one.md").write_text("---\naccess: public\n---\nПример")
    seen = retrieve(tmp_path, "Пример")
    with pytest.raises(ValueError):
        prepare(Snapshot(documents=seen.documents * 2, selected=seen.selected), "both")
