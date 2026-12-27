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


def _trial_case(tmp_path: Path, body: str, hits: tuple[str, ...], gold: str = "item.md"):
    from app.access import Document
    from app.context import LocatedFragment
    from eval.source_trial import Snapshot

    (tmp_path / "item.md").write_text("---\naccess: public\n---\n" + body)
    if gold != "item.md":
        (tmp_path / gold).write_text(body)
    doc = Document(source="item.md", acl="public", text=body)
    selected = tuple(LocatedFragment(source=doc.source, acl=doc.acl, text=part,
                                     start=body.index(part)) for part in hits)
    case = Case(question="Срок?", expected="пять суток", evidence=["пять суток"],
                gold_source=gold, acl="public")
    snap = Snapshot(documents=(doc,), selected=selected)
    ref = Evidence(required=tuple(case.evidence), literal=case.expected)
    return compare(tmp_path, 1, case, snap, ref, "both")


def test_restored_hit_includes_later_sentence_without_display_labels(tmp_path):
    trial = _trial_case(tmp_path, "Заявка принята. Ожидание пять суток.", ("принята. Ожидание",))
    assert trial.block.original is False and trial.block.first is False
    assert trial.first_raw is False and trial.block.whole
    assert trial.first_unrestored is False and trial.first_restored is True


def test_first_hit_does_not_borrow_from_lower_rank_after_merge(tmp_path):
    trial = _trial_case(tmp_path, "Срок пять суток. Заявка принята. Нужен номер.",
                        ("принята. Нужен", "Срок пять суток. Заявка"))
    assert trial.block.first and trial.block.whole
    assert trial.first_restored is False


def test_first_hit_checks_all_table_rows_but_only_from_first_selection(tmp_path):
    body = "| Класс | Срок |\n| --- | --- |\n| Старт | час |\n| Плюс | пять суток |"
    both = _trial_case(tmp_path, body, ("Старт | час |\n| Плюс",))
    assert not both.block.first and both.first_restored
    later = _trial_case(tmp_path, body, ("Старт", "Плюс"))
    assert later.block.whole and later.first_restored is False


def test_first_hit_requires_source_and_correct_rubric(tmp_path):
    text = "Ожидание пять суток."
    wrong = _trial_case(tmp_path, text, (text,), "different.md")
    assert wrong.first_unrestored is False and wrong.first_restored is False
    empty = _trial_case(tmp_path, text, ())
    assert empty.first_unrestored is False and empty.first_restored is False


def test_summary_distinguishes_excluded_cases_and_first_hit_gains(tmp_path):
    from eval.source_trial import experiment, summarize_trials

    docs = tmp_path / "docs"
    docs.mkdir()
    body = "Подготовка " + "шаг " * 46 + "занимает пять суток."
    (docs / "a.md").write_text("---\naccess: public\n---\n" + body)
    cases = [
        Case(question="Подготовка", expected="пять суток", evidence=["пять суток"],
             gold_source="a.md", acl="public"),
        Case(question="Подготовка"),
        Case(question="Архив", expected="[ОТКАЗ]"),
        Case(question="Иное", expected="[НЕТ В БАЗЕ]"),
    ]
    questions = tmp_path / "questions.jsonl"
    questions.write_text("".join(c.model_dump_json() + "\n" for c in cases))
    rows = experiment(docs, questions)
    assert all(row.variants["both"].first_restored is None for row in rows[1:])
    summary = summarize_trials(rows)
    assert (summary.refusals, summary.unscored) == (2, 1)
    assert summary.first_restored.evaluated == 1 and summary.first_restored.passed == 1
    assert summary.first_unrestored.passed == 0
    assert (summary.gained, summary.lost) == (1, 0)
    assert summarize_trials(rows, "raw").first_restored.passed == 0
    assert "пять" not in summary.model_dump_json()


def test_summary_keeps_older_three_check_observations(tmp_path):
    from eval.source_trial import Observation, Trial, summarize_trials

    text = "Ожидание пять суток."
    trial = _trial_case(tmp_path, text, (text,))
    old = Trial.model_validate(trial.model_dump(exclude={"first_unrestored", "first_restored"}))
    summary = summarize_trials([Observation(variants={"both": old}, costs={}, evidence_rank=1)])
    assert summary.whole.passed == summary.first.passed == 1
    assert summary.first_restored.evaluated == 0
    assert summary.unscored == 0
