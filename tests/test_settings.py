"""Isolated startup and precedence checks. Use synthetic values only."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from app import settings


def test_absent_file_keeps_both_defaults(tmp_path):
    config = settings.load_settings(tmp_path / ".env", {})
    assert config.generator.model == config.judge.model == "qwen2.5:7b"
    assert not config.generator.base_url and not config.judge.base_url
    assert not config.generator.api_key and not config.judge.api_key


@pytest.mark.parametrize("value, expected", [
    ("true", True), ("TRUE", True), ("1", True),
    ("false", False), ("False", False), ("0", False), ("", False),
])
def test_judge_enabled_is_independent_of_model_addresses(tmp_path, value, expected):
    path = tmp_path / ".env"
    path.write_text("JUDGE_BASE_URL=https://judge.invalid/v1\n")
    assert not settings.load_settings(path, {}).judge_enabled
    path.write_text(f"JUDGE_ENABLED={value}\nCHUNK_SIZE=125\n")
    config = settings.load_settings(path, {})
    assert config.judge_enabled is expected and config.chunk_size == 125
    assert settings.load_settings(path, {"JUDGE_ENABLED": "true"}).judge_enabled
    assert not settings.load_settings(path, {"JUDGE_ENABLED": ""}).judge_enabled


def test_invalid_judge_switch_stops_startup_without_disclosing_input(tmp_path):
    path = tmp_path / ".env"
    path.write_text("JUDGE_ENABLED=synthetic-private-marker\n")
    for env in ({}, {"JUDGE_ENABLED": "2"}):
        with pytest.raises(ValueError, match="^invalid JUDGE_ENABLED") as error:
            settings.load_settings(path, env)
        assert "synthetic" not in str(error.value)
    assert not settings.load_settings(path, {"JUDGE_ENABLED": "false"}).judge_enabled


def test_judge_switch_selects_real_pipeline_at_startup(tmp_path):
    root = tmp_path / "project"
    shutil.copytree(settings.ROOT_ENV.parent / "app", root / "app",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (root / "config").mkdir()
    shutil.copy(settings.ROOT_ENV.parent / "config/prompt_injection.toml", root / "config")
    (root / "prompts").mkdir()
    (root / "prompts/generator.md").write_text("Synthetic writer")
    (root / "prompts/judge.md").write_text("Synthetic review")
    docs = tmp_path / "data/docs"
    docs.mkdir(parents=True)
    (docs / "lab.md").write_text("---\naccess: public\n---\nЛинза синяя.")
    local = root / ".env"
    addresses = "LLM_BASE_URL=https://writer.invalid\nJUDGE_BASE_URL=https://judge.invalid\n"
    (tmp_path / ".env").write_text("JUDGE_ENABLED=true\n")

    def start(**overrides):
        process = subprocess.run(
            [sys.executable, "-B", "-c", """
import json
from app import llm, rag
calls = []
def respond(role, messages, remaining):
    calls.append(role)
    if role == "generator":
        return "Синяя."
    return json.dumps(dict(context="insufficient", reason="Нет сведений"))
llm.request_model = respond
events = []
result = rag.RAG(observe=events.append).ask("Линза")
print(*calls, bool(result["sources"]), events[0].review is not None)
"""],
            env=dict(PATH=os.environ["PATH"], PYTHONPATH=str(root), **overrides),
            cwd=tmp_path, capture_output=True, timeout=10,
        )
        assert process.returncode == 0 and not process.stderr
        return process.stdout

    local.write_text(addresses)
    assert start() == b"generator True False\n"
    local.write_text(addresses + "JUDGE_ENABLED=true\n")
    assert start() == b"generator judge False True\n"
    assert start(JUDGE_ENABLED="false") == b"generator True False\n"
    assert start(LLM_BASE_URL="") == b"True False\n"
    local.write_text(addresses + "JUDGE_ENABLED=false\n")
    assert start() == b"generator True False\n"
    assert start(JUDGE_ENABLED="1") == b"generator judge False True\n"


@pytest.mark.parametrize("mode", ["offline", "writer", "missing", "empty", "invalid", "review"])
def test_local_instructions_are_required_only_for_active_models(tmp_path, mode):
    root = tmp_path / "project"
    shutil.copytree(settings.ROOT_ENV.parent / "app", root / "app",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (root / "config").mkdir()
    shutil.copy(settings.ROOT_ENV.parent / "config/prompt_injection.toml", root / "config")
    prompts = root / "prompts"
    prompts.mkdir()
    for role in ("generator", "judge"):
        (prompts / f"{role}.example.md").write_text("Example only")
    if mode in ("writer", "review"):
        (prompts / "generator.md").write_bytes(b"Local writer\n")
    elif mode in ("invalid", "empty"):
        (prompts / "generator.md").write_bytes(b"\xff" if mode == "invalid" else b"  ")
    docs = tmp_path / "data/docs"
    docs.mkdir(parents=True)
    (docs / "lab.md").write_text("---\naccess: public\n---\nЛинза синяя.")
    process = subprocess.run(
        [sys.executable, "-B", "-c", """
import runpy, sys
from app import llm
def respond(role, messages, remaining):
    if (role, messages[0].content) != ("generator", "Local writer\\n"):
        raise SystemExit("Unexpected instruction")
    print("generator")
    return "Синяя."
llm.request_model = respond
sys.argv = ["app.cli", "Линза"]
runpy.run_module("app.cli", run_name="__main__")
"""],
        env=dict(PATH=os.environ["PATH"], PYTHONPATH=str(root),
                 LLM_BASE_URL="" if mode == "offline" else "https://writer.invalid",
                 JUDGE_ENABLED=str(mode == "review").lower()),
        cwd=tmp_path, capture_output=True, timeout=10, text=True,
    )
    if mode in ("writer", "offline"):
        assert process.returncode == 0 and not process.stderr
        prefix = "generator\nСиняя.\n\n" if mode == "writer" else ""
        assert process.stdout == prefix + "Найденные источники\n\n1. lab.md\n\nЛинза синяя.\n"
    else:
        assert process.returncode == 1 and not process.stdout
        assert process.stderr == "Техническая ошибка обработки запроса.\n"


def test_role_values_override_individually_without_exporting(tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        "# fixture\nLLM_BASE_URL=http://localhost:9001/v1/\nLLM_MODEL=a\n"
        "JUDGE_BASE_URL='https://judge.invalid/v1'\nJUDGE_MODEL=b\n"
        'LLM_API_KEY="synthetic-1"\nJUDGE_API_KEY=synthetic-2\n'
    )
    local = settings.load_settings(path, {})
    assert local.generator.base_url == "http://localhost:9001/v1"
    assert local.judge.base_url == "https://judge.invalid/v1"
    assert local.generator.model == "a" and local.judge.model == "b"
    assert local.generator.api_key.get_secret_value() == "synthetic-1"
    assert local.judge.api_key.get_secret_value() == "synthetic-2"
    assert "synthetic-" not in repr(local) + local.model_dump_json()
    overrides = {
        "LLM_BASE_URL": "", "LLM_API_KEY": "", "LLM_MODEL": "c",
        "JUDGE_BASE_URL": "https://review.invalid/v1",
        "JUDGE_API_KEY": "synthetic-3", "JUDGE_MODEL": "d",
    }
    config = settings.load_settings(path, overrides)
    assert not config.generator.base_url and not config.generator.api_key
    assert config.generator.model == "c"
    assert config.judge.base_url == "https://review.invalid/v1"
    assert config.judge.model == "d" and config.judge.api_key.get_secret_value() == "synthetic-3"
    assert settings.load_settings(path, {}) == local


@pytest.mark.parametrize("line", [
    "LLM_BASE_URL=ftp://synthetic.invalid", "JUDGE_BASE_URL=https://invalid.test/?key=synthetic",
    "JUDGE_API_KEY=synthetic\nJUDGE_API_KEY=duplicate",
    "LLM_API_KEY='synthetic", "LLM_MODEL=synthetic\nLLM_BASE_URL=bad",
    "JUDGE_BASE_URL=https://synthetic.invalid\nJUDGE_MODEL=",
])
def test_invalid_settings_hide_input(tmp_path, line):
    path = tmp_path / ".env"
    path.write_text(line)
    with pytest.raises(ValueError) as failure:
        settings.load_settings(path, {})
    assert "synthetic" not in str(failure.value)


def test_restart_uses_project_root_and_respects_explicit_empty_values(tmp_path):
    root = tmp_path / "project"
    shutil.copytree(Path(__file__).resolve().parents[1] / "app", root / "app",
                    ignore=shutil.ignore_patterns("__pycache__"))
    local = root / ".env"
    local.write_text("LLM_BASE_URL=http://localhost:9123/v1\nJUDGE_MODEL=separate\n")
    (tmp_path / ".env").write_text("LLM_MODEL=wrong-directory\n")

    def startup(**values):
        env = dict(PATH=os.environ["PATH"], PYTHONPATH=str(root), **values)
        return subprocess.run(
            [sys.executable, "-B", "-c", (
                "from app import llm; "
                "print(llm.configured(), llm.MODEL, llm.JUDGE.model)"
            )],
            env=env, cwd=tmp_path, capture_output=True, timeout=10,
        )

    assert startup().stdout == b"True qwen2.5:7b separate\n"
    assert startup(LLM_BASE_URL="", JUDGE_MODEL="changed").stdout == b"False qwen2.5:7b changed\n"
    assert startup().stdout == b"True qwen2.5:7b separate\n"
    local.write_text("JUDGE_MODEL=after-restart\n")
    assert startup().stdout == b"False qwen2.5:7b after-restart\n"
    local.write_text("LLM_BASE_URL=synthetic-invalid\n")
    result = startup()
    assert result.returncode and not result.stdout and b"synthetic" not in result.stderr

    cli = subprocess.run(
        [sys.executable, "-B", "-m", "app.cli", "Пример"],
        env=dict(PATH=os.environ["PATH"], PYTHONPATH=str(root)), cwd=tmp_path,
        capture_output=True, timeout=10,
    )
    assert cli.returncode and not cli.stdout
    assert cli.stderr.decode().strip() == "Техническая ошибка обработки запроса."


@pytest.mark.parametrize("value", ["", "0", "-1", "2.5", "1e3", "bad-setting", "1_000"])
def test_invalid_chunk_size_stops_startup_without_disclosing_input(tmp_path, value):
    path = tmp_path / ".env"
    path.write_text("CHUNK_SIZE=" + value)
    with pytest.raises(ValueError, match="^invalid CHUNK_SIZE"):
        settings.load_settings(path, {})
    assert settings.load_settings(path, {"CHUNK_SIZE": "200"}).chunk_size == 200
    with pytest.raises(ValueError, match="^invalid CHUNK_SIZE"):
        settings.load_settings(path, {"CHUNK_SIZE": value})


def test_chunk_size_at_startup_and_exact_document_reconstruction(tmp_path):
    root = tmp_path / "project"
    shutil.copytree(Path(__file__).resolve().parents[1] / "app", root / "app",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (root / "config").mkdir()
    shutil.copy(Path(__file__).resolve().parents[1] / "config/prompt_injection.toml", root / "config")
    local = root / ".env"
    (tmp_path / ".env").write_text("CHUNK_SIZE=97\n")

    def lengths(**overrides):
        process = subprocess.run(
            [sys.executable, "-B", "-c", (
                "from app.ingest import chunk, CHUNK_SIZE\n"
                "text = 'я' * 401\n"
                "rows = chunk(dict(source='a.md', text=text, acl='public'))\n"
                "assert ''.join(row['text'] for row in rows) == text\n"
                "assert all(row['acl']=='public' and row['source']=='a.md' for row in rows)\n"
                "print(CHUNK_SIZE, len(rows), len(rows[-1]['text']))"
            )], env=dict(PATH=os.environ["PATH"], PYTHONPATH=str(root), **overrides),
            cwd=tmp_path, capture_output=True, timeout=10,
        )
        assert process.returncode == 0 and not process.stderr
        return process.stdout

    assert lengths() == b"200 3 1\n"
    local.write_text("CHUNK_SIZE=150\n")
    assert lengths() == b"150 3 101\n"
    assert lengths(CHUNK_SIZE="100") == b"100 5 1\n"
    assert lengths() == b"150 3 101\n"
    local.write_text("CHUNK_SIZE=0\n")
    process = subprocess.run(
        [sys.executable, "-B", "-m", "app.cli", "Пример"],
        env=dict(PATH=os.environ["PATH"], PYTHONPATH=str(root)), cwd=tmp_path,
        capture_output=True, timeout=10,
    )
    assert process.returncode and not process.stdout
    assert process.stderr.decode().strip() == "Техническая ошибка обработки запроса."
