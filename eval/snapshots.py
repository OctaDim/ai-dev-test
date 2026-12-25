"""Offline replay of a pinned application, with no checkout or data copies."""

from types import ModuleType
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Final, Literal

from app.ingest import markdown_files
from app.contracts import Contract
from eval.metrics import LOWER, Scores, summary

BASE = "e07fd1606a881a5db939d82eda6bc0f536b6c9b1"
QUESTIONS: Final = "ac7630c9dab3ae72c2b1cad7f97c71aa264fe75a455f8937fbb14b941ec3f460"


class Snapshot(Contract):
    label: Literal["before", "after"]
    application: str
    evaluator: str
    corpus: str
    questions: Literal["ac7630c9dab3ae72c2b1cad7f97c71aa264fe75a455f8937fbb14b941ec3f460"]
    mode: Literal["offline/employee/k10/v1"]
    rows: list[Scores]


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL)


def revision() -> str:
    return git("rev-parse", "HEAD").decode().strip()


def corpus_id() -> str:
    digest = hashlib.sha256()
    for name in markdown_files("data/docs"):
        path = Path(name)
        if path.name == "README.human.md" or path.is_symlink() or not path.is_file():
            raise ValueError("incompatible loaders")
        digest.update(hashlib.sha256(path.name.encode() + b"\0" + path.read_bytes()).digest())
    return digest.hexdigest()


def load_original(folder: Path) -> ModuleType:
    package = "_original_rag"
    for name in git("ls-tree", "--name-only", BASE + ":app").decode().splitlines():
        (folder / name).write_bytes(git("show", f"{BASE}:app/{name}"))
    spec = importlib.util.spec_from_file_location(package, folder / "__init__.py")
    if not spec or not spec.loader:
        raise ValueError("invalid baseline")
    for key in tuple(sys.modules):
        if key == package or key.startswith(package + "."):
            del sys.modules[key]
    sys.modules[package] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules[package])
    module = importlib.import_module(package + ".rag")
    if not module.__file__ or Path(module.__file__).parent != folder:
        raise ValueError("invalid baseline")
    return module


def verify_tree(folder: Path, commit: str, package: str) -> None:
    expected = {f for f in git("ls-tree", "--name-only", f"{commit}:{package}").decode().splitlines()
                if f.endswith(".py")}
    if {p.name for p in folder.glob("*.py")} != expected or any(
        (folder / f).read_bytes() != git("show", f"{commit}:{package}/{f}") for f in expected
    ):
        raise ValueError("unverified revision")


def save(directory: Path, snapshot: Snapshot) -> None:
    path = directory.resolve(strict=True)
    info = path.stat()
    if (path.is_relative_to(Path.cwd()) or info.st_mode & 0o077
            or info.st_uid != os.getuid()):
        raise ValueError("private directory required")
    summary(snapshot.rows)
    payload = snapshot.model_dump_json()
    candidate_data = Snapshot.model_validate_json(payload)
    if snapshot.label == "after":
        differences(read_snapshot(path / "before.json"), candidate_data)
    with TemporaryDirectory(dir=path) as temp:
        candidate = Path(temp) / "snapshot"
        candidate.write_text(payload, encoding="utf-8")
        os.link(candidate, path / (snapshot.label + ".json"))


def read_snapshot(path: Path) -> Snapshot:
    snapshot = Snapshot.model_validate_json(path.read_bytes())
    if any(row.model_fields_set != set(Scores.model_fields) for row in snapshot.rows):
        raise ValueError("incomplete scores")
    return snapshot


def compare(directory: Path) -> dict[str, dict[str, float | str]]:
    return differences(read_snapshot(directory / "before.json"), read_snapshot(directory / "after.json"))


def differences(before: Snapshot, after: Snapshot) -> dict[str, dict[str, float | str]]:
    if (before.label != "before" or after.label != "after" or before.application != BASE
            or before.evaluator != after.evaluator or before.corpus != after.corpus):
        raise ValueError("incompatible snapshots")
    first, last = summary(before.rows), summary(after.rows)
    changes: dict[str, dict[str, float | str]] = {}
    for key, start in first.items():
        delta = last[key] - start
        effect = "unchanged" if not delta else (
            "improved" if (delta < 0) == (key in LOWER) else "worse"
        )
        changes[key] = dict(before=start, after=last[key], delta=delta, effect=effect)
    return changes
