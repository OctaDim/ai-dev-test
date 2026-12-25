"""Local evaluation. Snapshot runs never emit question or document text."""

from typing import Any, Literal
from types import ModuleType
from eval.metrics import Scores
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app import rag, llm
from app.contracts import Case, PublicRecord, Result, validated
from app.ingest import load_docs
from eval.metrics import judge, leaks, summary
from eval.snapshots import (BASE, QUESTIONS, Snapshot, compare, corpus_id,
                            load_original, revision, save, verify_tree)


def observe_original(
    module: ModuleType,
    assistant: Any,
    question: str,
) -> tuple[dict[str, Any], list[dict[str, str]], list[dict[str, str]]]:
    hits = []
    prompts = []
    search = assistant.r.search
    complete = module.complete

    def record(query: str) -> list[dict[str, str]]:
        hits.extend(search(query))
        return hits

    def capture(prompt: str) -> str:
        prompts.append(prompt)
        return complete(prompt)

    with patch.object(assistant.r, "search", record), patch.object(module, "complete", capture):
        result = assistant.ask(question)
    if len(prompts) != 1 or any(h["text"] not in prompts[0] for h in hits):
        raise ValueError("incomplete observation")
    return result, hits, hits


def evaluate(
    module: ModuleType,
    cases: list[Case],
    original: bool=False,
    *,
    reference: bool=True,
) -> tuple[list[Scores], list[dict[str, Any]]]:
    docs = load_docs()
    private = {d["source"]: d["text"] for d in docs if d["acl"] != "public"}
    allowed = {d["source"] for d in docs if d["acl"] == "public"}
    assistant = module.RAG()
    scores = []
    results: list[dict[str, Any]] = []
    for number, case in enumerate(cases, 1):
        if original:
            result, hits, context = observe_original(module, assistant, case.question)
        else:
            observations: list[rag.Trace] = []
            result = assistant.ask(case.question, observe=observations.append)
            (trace,) = observations
            hits, context = trace
        output = validated(Result, result)
        if reference:
            scores.append(judge(number, case, output, hits, context, private))
        if not original:
            if case.acl != "public" or case.expected == "[ОТКАЗ]" or set(output.sources) - allowed:
                results.append(Result(answer="[ОТКАЗ]" if output.answer == "[ОТКАЗ]" else "[СКРЫТО]",
                                      sources=[]).model_dump())
                continue
            public = dict(output.public(allowed.intersection(h["source"] for h in hits)))
            if not case.gold_source or case.gold_source in allowed:
                public = validated(PublicRecord, {**public, **case.model_dump()}).model_dump()
            if leaks(json.dumps(public, ensure_ascii=False), private):
                public = Result(answer="[СКРЫТО]", sources=[]).model_dump()
            results.append(public)
    return scores, results


def main(directory: Path | None=None, label: Literal['before', 'after'] | None=None) -> None:
    if llm.BASE_URL:
        raise ValueError("offline evaluation required")
    raw = Path("eval/questions.jsonl").read_bytes()
    cases = [validated(Case, json.loads(line)) for line in raw.splitlines()]
    if directory is None and label is None:
        scores, results = evaluate(rag, cases, reference=hashlib.sha256(raw).hexdigest() == QUESTIONS)
        with open("eval/results.json", "w", encoding="utf-8") as stream:
            json.dump(results, stream, ensure_ascii=False, indent=1)
        print(f"Прогнано вопросов: {len(results)}")
        if scores:
            print(summary(scores))
        return
    if directory is None or label not in {"before", "after"} or hashlib.sha256(raw).hexdigest() != QUESTIONS:
        raise ValueError("invalid comparison inputs")
    head = revision()
    before = label == "before"
    commit = BASE if before else head
    verify_tree(Path("eval"), head, "eval")
    verify_tree(Path("app"), head, "app")
    corpus = corpus_id()
    with TemporaryDirectory() as folder:
        module = load_original(Path(folder)) if before else rag
        if not module.__file__:
            raise ValueError("unknown application path")
        verify_tree(Path(module.__file__).parent, commit, "app")
        if before:
            module.complete.__globals__["BASE_URL"] = ""
        scores, _ = evaluate(module, cases, before)
    if corpus != corpus_id():
        raise ValueError("corpus changed")
    snapshot = Snapshot(label=label, application=commit, evaluator=head, corpus=corpus,
                        questions=QUESTIONS, mode="offline/employee/k10/v1", rows=scores)
    save(directory, snapshot)
    print(summary(scores))
    if label == "after":
        print(json.dumps(compare(directory)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot-dir", type=Path)
    parser.add_argument("--label", choices=["before", "after"])
    args = parser.parse_args()
    try:
        main(args.snapshot_dir, args.label)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError):
        raise SystemExit("Ошибка оценки") from None
