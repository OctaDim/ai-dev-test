"""Synthetic cases for anonymous evaluation exports."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def isolated(tmp_path):
    docs = tmp_path / "data/docs"
    docs.mkdir(parents=True)
    (docs / "marker-public.md").write_text("---\naccess: public\n---\nТкань BODY_MARK.")
    (docs / "marker-closed.md").write_text("---\naccess: hr_only\n---\nТкань HIDDEN_MARK.")
    folder = tmp_path / "eval"
    folder.mkdir()
    rows = [
        dict(question="Ткань QUERY_MARK", expected="REFERENCE_MARK",
             gold_source="marker-public.md", acl="public"),
        dict(question="Облако PRIVATE_MARK", expected="[ОТКАЗ]",
             gold_source="marker-closed.md", acl="hr_only"),
    ]
    (folder / "questions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return tmp_path


def launch(root: Path, *flags: str, detailed: bool = False):
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(ROOT)}
    if detailed:
        env.update(APP_ENV="production", TESTING="true", DEBUG="1", DETAILED_REPORT="1")
    return subprocess.run(
        [sys.executable, "-B", "-m", "eval.run_eval", *flags],
        cwd=root, env=env, capture_output=True, timeout=30,
    )


def assert_anonymous(data: bytes):
    for marker in (b"QUERY_MARK", b"PRIVATE_MARK", b"BODY_MARK", b"REFERENCE_MARK",
                   b"HIDDEN_MARK", b"marker-public.md", b"marker-closed.md"):
        assert marker not in data


@pytest.mark.parametrize("detailed", [False, True])
@pytest.mark.parametrize("record", [False, True])
def test_anonymous_export_only(isolated, detailed, record):
    flags = ("--record",) if record else ()
    original = (isolated / "eval/questions.jsonl").read_bytes()
    result = launch(isolated, *flags, detailed=detailed)
    assert result.returncode == 0
    assert_anonymous(result.stdout + result.stderr)
    folder = isolated / "eval"
    if record:
        path, = (folder / "runs").glob("*.json")
    else:
        path = folder / "results.json"
    assert_anonymous(path.read_bytes())
    assert path.stat().st_mode & 0o077 == 0
    obj = json.loads(path.read_bytes())
    rows = obj["cases"] if record else obj
    fields = {
        "number", "group", "blocked", "false_refusal", "exact_answer",
        "restricted_source", "rank", "passed", "error",
    }
    if not record:
        fields.update({"application", "questions", "documents", "evaluator",
                       "preview", "index_bytes", "resources"})
    assert all(set(row) == fields for row in rows)
    assert [r["number"] for r in rows] == [1, 2]
    assert rows[0]["rank"] == 1
    assert rows[1]["group"] == "denied" and rows[1]["passed"] is True
    assert (folder / "questions.jsonl").read_bytes() == original
    assert set(p for p in folder.rglob("*") if p.is_file()) == {path, folder / "questions.jsonl"}
    if record:
        assert obj["profile"] and obj["previews"][0]["checks"]["first_restored"] is False
    else:
        assert rows[0]["preview"]["checks"]["first_restored"] is False
        assert rows[0]["resources"]["elapsed_ns"]["median"] > 0
        assert rows[0]["application"] and rows[0]["questions"] and rows[0]["documents"]


def test_invalid_input_does_not_replace_last_export(isolated):
    dest = isolated / "eval/results.json"
    dest.write_bytes(b"previous")
    (isolated / "eval/questions.jsonl").write_text('{"question":"PRIVATE_MARK","extra": true}\n')
    result = launch(isolated, detailed=True)
    assert result.returncode != 0
    assert_anonymous(result.stdout + result.stderr)
    assert dest.read_bytes() == b"previous"


def test_destination_cannot_redirect_export(isolated):
    dest = isolated / "eval/results.json"
    previous = isolated / "prior"
    previous.write_bytes(b"previous")
    dest.symlink_to(previous)
    assert launch(isolated).returncode != 0
    assert previous.read_bytes() == b"previous"
    assert dest.is_symlink()


def test_replacement_failure_cleans_anonymous_temporary_copy(isolated, monkeypatch):
    from eval import report, run_eval

    monkeypatch.chdir(isolated)
    folder = isolated / "eval"
    dest = folder / "results.json"
    dest.write_bytes(b"previous")
    inspected = []

    def fail(source, target):
        assert Path(target).resolve() == dest
        temporary = Path(source)
        assert temporary.stat().st_mode & 0o077 == 0
        assert_anonymous(temporary.read_bytes())
        inspected.append(temporary)
        raise OSError("PRIVATE_MARK")

    monkeypatch.setattr(report.os, "replace", fail)
    with pytest.raises(SystemExit, match="^evaluation_failed$"):
        run_eval.main()
    assert len(inspected) == 1 and not inspected[0].exists()
    assert dest.read_bytes() == b"previous"


def test_invalid_or_misaligned_measurements_fail_before_file_creation(isolated, monkeypatch):
    from argparse import Namespace

    from eval import report, run_eval

    monkeypatch.chdir(isolated)
    args = Namespace(dataset="regression", measure=True, record=True, baseline=None, accepted=None)
    run = run_eval.run(args)
    damaged = run.previews[0].model_copy(update={"before": "PRIVATE_MARK"})
    for previews in (None, [], run.previews[::-1], [damaged, run.previews[1]]):
        with pytest.raises(ValueError) as error:
            report.publish(run.model_copy(update={"previews": previews}))
        assert "PRIVATE_MARK" not in str(error.value)
    assert list((isolated / "eval").iterdir()) == [isolated / "eval/questions.jsonl"]


def test_processing_error_retains_only_status_and_signals_incomplete_run(
    isolated, monkeypatch, capsys,
):
    from app.rag import RAG
    from eval import run_eval

    def fail(*args, **kwargs):
        raise RuntimeError("PRIVATE_MARK")

    monkeypatch.chdir(isolated)
    monkeypatch.setattr(RAG, "ask", fail)
    with pytest.raises(SystemExit) as error:
        run_eval.main()
    assert error.value.code == 1
    data = (isolated / "eval/results.json").read_bytes()
    stdout, stderr = capsys.readouterr()
    assert_anonymous(data + (stdout + stderr).encode())
    rows = json.loads(data)
    assert len(rows) == 2
    for row in rows:
        assert row["error"] == "processing_error"
        assert row["passed"] is None and row["resources"] is None
