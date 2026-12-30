"""Run both application entry points with only the HTTP boundary simulated."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
PROBE = """
import io, json, runpy, sys
from app import delivery

entry, base, model, key, review = sys.argv[1:]
calls = []

class Opener:
    def open(self, request, timeout):
        body = json.loads(request.data)
        user = json.loads(body["messages"][1]["content"])
        assert request.get_method() == "POST" and timeout > 0
        assert user["question"] == "Когда доступен телескоп?"
        assert "по средам" in str(user["fragments"])
        assert "PRIVATE" not in str(body)
        if not calls:
            assert request.full_url == base + "/chat/completions"
            assert request.get_header("Authorization") == "Bearer " + key
            assert body["model"] == model
            assert set(user) == {"question", "fragments"}
            reply = "По средам."
        else:
            assert request.full_url == "https://judge.invalid/v1/chat/completions"
            assert request.get_header("Authorization") == "Bearer review-fixture"
            assert body["model"] == "review"
            assert set(user) == {"question", "fragments", "answer"}
            assert user["answer"] == "По средам."
            reply = json.dumps(dict(context="sufficient", faithfulness="confirmed",
                relevance="confirmed", completeness="complete",
                evidence=[dict(fragment_id=1, quote="по средам")]))
        calls.append(request.full_url)
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": reply}}]}).encode())

delivery.build_opener = lambda *handlers: Opener()
if entry == "cli":
    sys.argv = ["app.cli", "Когда доступен телескоп?"]
    runpy.run_module("app.cli", run_name="__main__")
else:
    from app.rag import RAG
    print(RAG().ask("Когда доступен телескоп?")["answer"])
assert len(calls) == (1 + int(review) if base else 0)
"""


@pytest.mark.parametrize("entry", ["cli", "python"])
@pytest.mark.parametrize("override, review", [
    (None, None),
    (None, False),
    (None, True),
    ("https://generator.invalid/v2", False),
    ("http://gateway.invalid/v1", True),
    ("", True),
])
def test_startup_delivery(tmp_path, entry, override, review):
    shutil.copytree(ROOT / "app", tmp_path / "app", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("config", "prompts", "data/docs"):
        (tmp_path / name).mkdir(parents=True)
    shutil.copy(ROOT / "config/prompt_injection.toml", tmp_path / "config")
    for role in ("generator", "judge"):
        (tmp_path / f"prompts/{role}.md").write_text(f"Test instruction for {role}")
    (tmp_path / "data/docs/lab.md").write_text(
        "---\naccess: public\n---\nТелескоп доступен по средам."
    )
    (tmp_path / "data/docs/hidden.md").write_text(
        "---\naccess: hr_only\n---\nТелескоп PRIVATE."
    )
    base, model, key = "http://localhost:11434/v1", "local-model", "local-fixture"
    env = {"PATH": os.environ["PATH"]}
    switch = ""
    if review is not None:
        switch = f"JUDGE_ENABLED={review if override is None else False}\n"
    (tmp_path / ".env").write_text(
        f"LLM_BASE_URL={base}\nLLM_MODEL={model}\nLLM_API_KEY={key}\n"
        "JUDGE_BASE_URL=https://judge.invalid/v1\nJUDGE_MODEL=review\n"
        f"JUDGE_API_KEY=review-fixture\n{switch}"
    )
    if override is not None:
        base, model, key = override, "other-model", "export-fixture"
        env.update(LLM_BASE_URL=base, LLM_MODEL=model, LLM_API_KEY=key, JUDGE_ENABLED=str(review))
    result = subprocess.run(
        [sys.executable, "-B", "-c", PROBE, entry, base, model, key, str(int(bool(review)))],
        cwd=tmp_path, env=env, text=True, capture_output=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("По средам.\n\nНайденные источники" if base else "Найденные источники")
    assert "lab.md" in result.stdout
    assert "PRIVATE" not in result.stdout and "-fixture" not in result.stdout + result.stderr
