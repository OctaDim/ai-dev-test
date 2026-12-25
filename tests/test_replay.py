"""Offline replay, revision provenance and snapshot publication boundaries."""

import json
import runpy
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app import llm, rag
from eval import run_eval, snapshots


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    folder = tmp_path / "snapshots"
    folder.mkdir(mode=0o700)
    return folder


@pytest.fixture
def baseline_modules() -> Iterator[None]:
    # Restore the import cache after the loader replaces its private package.
    with patch.dict(sys.modules):
        yield


@pytest.fixture
def checked_tree(monkeypatch: pytest.MonkeyPatch) -> set[tuple[str, str]]:
    # Allow development with uncommitted edits to app and eval. Check the
    # pinned package against Git, and record checks requested for the live tree.
    checks: set[tuple[str, str]] = set()

    def record(folder: Path, commit: str, package: str) -> None:
        if commit == snapshots.BASE:
            snapshots.verify_tree(folder, commit, package)
        checks.add((commit, package))

    monkeypatch.setattr(run_eval, "verify_tree", record)
    return checks


def test_offline_replay_compares_both_revisions(
    archive: Path,
    checked_tree: set[tuple[str, str]],
    baseline_modules: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_eval.main(archive, "before")
    run_eval.main(archive, "after")

    before = snapshots.read_snapshot(archive / "before.json")
    after = snapshots.read_snapshot(archive / "after.json")
    assert before.application == snapshots.BASE
    head = snapshots.revision()
    assert before.evaluator == after.evaluator == after.application == head
    assert checked_tree == {(head, "eval"), (head, "app"), (snapshots.BASE, "app")}
    assert before.corpus == after.corpus == snapshots.corpus_id()
    assert len(before.rows) == len(after.rows) == 15
    changes = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert changes == snapshots.compare(archive)
    assert changes["hit1"]["before"] == 8 / 11
    assert changes["hit1"]["after"] == 1
    assert changes["source_leak"]["before"] == 2 / 15
    assert changes["source_leak"]["after"] == 0
    assert changes["source_leak"]["effect"] == "improved"
    assert changes["denied"]["after"] == changes["missing"]["after"] == 1


def test_reload_discards_cached_baseline(tmp_path: Path, baseline_modules: None) -> None:
    first = snapshots.load_original(tmp_path)
    other = tmp_path / "second"
    other.mkdir()
    second = snapshots.load_original(other)
    assert first.RAG is not second.RAG
    assert second.__file__ and Path(second.__file__).parent == other


@pytest.mark.parametrize("failure", ["loader", "location"])
def test_reject_invalid_baseline_import(
    tmp_path: Path, baseline_modules: None, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    if failure == "loader":
        imports = SimpleNamespace(util=SimpleNamespace(spec_from_file_location=lambda *a: None))
    else:
        imports = SimpleNamespace(util=snapshots.importlib.util, import_module=lambda name: rag)
    monkeypatch.setattr(snapshots, "importlib", imports)
    with pytest.raises(ValueError, match="invalid baseline"):
        snapshots.load_original(tmp_path)


@pytest.mark.parametrize("filename", ["unexpected.py", "rag.py"])
def test_unverified_files_cannot_be_used_for_comparison(
    tmp_path: Path, baseline_modules: None, filename: str,
) -> None:
    snapshots.load_original(tmp_path)
    snapshots.verify_tree(tmp_path, snapshots.BASE, "app")
    with (tmp_path / filename).open("a", encoding="utf-8") as stream:
        stream.write("\n# unexpected content\n")
    with pytest.raises(ValueError, match="unverified revision"):
        snapshots.verify_tree(tmp_path, snapshots.BASE, "app")


def test_incomplete_baseline_prompt_is_rejected(
    tmp_path: Path, baseline_modules: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = snapshots.load_original(tmp_path)
    (tmp_path / "memo.md").write_text("Доступ: public\nАрхив открыт.")
    assistant = module.RAG(tmp_path)
    monkeypatch.setattr(module, "PROMPT", "ВОПРОС: {q}")
    with pytest.raises(ValueError, match="incomplete observation"):
        run_eval.observe_original(module, assistant, "Архив")


def test_replay_rejects_missing_module_location(
    archive: Path, checked_tree: set[tuple[str, str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(run_eval, "load_original", lambda folder: SimpleNamespace(__file__=None))
    with pytest.raises(ValueError, match="unknown application path"):
        run_eval.main(archive, "before")
    assert not list(archive.iterdir())


def test_corpus_change_prevents_snapshot(
    archive: Path,
    checked_tree: set[tuple[str, str]],
    baseline_modules: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_eval.main(archive, "before")
    original = (archive / "before.json").read_bytes()
    digests = iter([snapshots.corpus_id(), "changed"])
    monkeypatch.setattr(run_eval, "corpus_id", lambda: next(digests))
    with pytest.raises(ValueError, match="corpus changed"):
        run_eval.main(archive, "after")
    assert (archive / "before.json").read_bytes() == original
    assert not (archive / "after.json").exists()


def test_evaluation_refuses_online_mode(archive: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm, "BASE_URL", "https://example.invalid/v1")
    with pytest.raises(ValueError, match="offline evaluation required"):
        run_eval.main(archive, "before")
    assert not list(archive.iterdir())


def test_cli_rejects_incomplete_snapshot_arguments(
    archive: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    script = run_eval.__file__
    monkeypatch.setattr(sys, "argv", [script, "--snapshot-dir", str(archive)])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(script, run_name="__main__")
    assert exc.value.code == "Ошибка оценки"
    assert not capsys.readouterr().out
    assert not list(archive.iterdir())


def test_shared_directory_rejected_before_writing(archive: Path) -> None:
    archive.chmod(0o750)
    rows = [snapshots.Scores(number=i, rank=None, kind="missing") for i in range(1, 16)]
    snapshot = snapshots.Snapshot(
        label="before", application=snapshots.BASE, evaluator="rev", corpus="db",
        questions=snapshots.QUESTIONS, mode="offline/employee/k10/v1", rows=rows,
    )
    with pytest.raises(ValueError, match="private directory required"):
        snapshots.save(archive, snapshot)
    assert not list(archive.iterdir())
