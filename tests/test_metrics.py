from pathlib import Path
import json

import pytest

from eval import run_eval


def test_public_row_with_extra_field_is_rejected(
    workspace_cases: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = workspace_cases
    path = folder / "questions.jsonl"
    row = json.loads(path.read_text())
    row["extra"] = "secret-marker"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="invalid case"):
        run_eval.main()
    assert not (folder / "results.json").exists()


@pytest.fixture
def workspace_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "eval"
    folder.mkdir()
    (tmp_path / "data/docs").mkdir(parents=True)
    (tmp_path / "data/docs/a.md").write_text("Доступ: public\nАрхив открыт.")
    row = dict(question="Архив?", expected="открыт", gold_source="a.md", acl="public")
    (folder / "questions.jsonl").write_text(json.dumps(row))
    return folder


def test_public_case_with_private_reference_exports_only_answer_and_sources(
    workspace_cases: Path,
) -> None:
    (workspace_cases.parent / "data/docs/internal.md").write_text("Доступ: hr_only\nTEST_RECORD")
    path = workspace_cases / "questions.jsonl"
    row = json.loads(path.read_text())
    row["gold_source"] = "internal.md"
    path.write_text(json.dumps(row))
    run_eval.main()
    results = json.loads((workspace_cases / "results.json").read_text())
    assert results == [{"answer": "Архив открыт.", "sources": ["a.md"]}]


def test_metric_denominators_and_snapshot_validation() -> None:
    from eval.metrics import Scores, summary
    from app.contracts import validated

    rows = [Scores(number=i, rank=1, kind="answer") for i in range(1, 16)]
    rows[0].rank = 11
    rows[1].kind = "missing"
    rows[1].rank = None
    rows[8].kind = "denied"
    rows[11].kind = "missing"
    result = summary(rows)
    assert result["hit1"] == result["mrr10"] == 9 / 11
    assert result["false_refusal"] == 1 / 11
    assert result["denied"] == result["missing"] == 0.5
    with pytest.raises(ValueError):
        summary(rows[:-1] + rows[:1])
    with pytest.raises(ValueError, match="invalid scores"):
        validated(Scores, dict(number=1, rank="1", kind="answer"))


def test_two_snapshots_do_not_overwrite_or_mix(tmp_path: Path) -> None:
    from eval.metrics import Scores
    from eval.snapshots import BASE, QUESTIONS, Snapshot, compare, save

    rows = [Scores(number=i, rank=1, kind="answer") for i in range(1, 16)]
    before = Snapshot(label="before", application=BASE, evaluator="rev", corpus="db",
                      questions=QUESTIONS, mode="offline/employee/k10/v1", rows=rows)
    save(tmp_path, before)
    with pytest.raises(FileExistsError):
        save(tmp_path, before)
    with pytest.raises(FileNotFoundError):
        compare(tmp_path)
    after = before.model_copy(deep=True)
    after.label = "after"
    after.rows[11].kind = "missing"
    after.rows[2].kind = "denied"
    after.rows[0].rank = 2
    save(tmp_path, after)
    result = compare(tmp_path)
    assert result["missing"]["delta"] == 0.5
    assert result["false_refusal"]["effect"] == "worse"
    assert result["mrr10"]["delta"] == pytest.approx(-0.5 / 11)
    assert result["hit3"]["effect"] == "unchanged"
    after.corpus = "other"
    (tmp_path / "after.json").write_text(after.model_dump_json())
    with pytest.raises(ValueError, match="incompatible"):
        compare(tmp_path)
