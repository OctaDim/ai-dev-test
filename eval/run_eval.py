"""Offline metrics via --summary-only (no writes) or --record (local measurements).

The original no-argument entry point copies raw rows to eval/results.json.
Use it only with isolated, non-sensitive fixtures until safe export is available.
"""

import argparse
from functools import partial
from collections.abc import Sequence
import json
import os
from pathlib import Path
import sys

from pydantic import ValidationError

from eval import history
from eval.history import Report
from eval.measure import profile
from eval.metrics import Answer, Case, Matcher, Score, score, summarize


class MissingDocument(Exception):
    pass


def load_cases(path: Path, docs: Path) -> list[Case | None]:
    rows: list[Case | None] = []
    with path.open("rb") as stream:
        for line in stream:
            try:
                case = Case.model_validate_json(line)
            except ValidationError:
                rows.append(None)
                continue
            if case.gold_source:
                source = docs / case.gold_source
                if source.is_symlink() or not source.is_file():
                    raise MissingDocument
            rows.append(case)
    if not rows:
        raise ValueError("empty dataset")
    return rows


def regression_match(number: int, answer: str, case: Case) -> bool:
    # The original regression rubric covers only the immutable reference set.
    from tests.answers import matches_answer

    return bool(matches_answer(number, answer, case.model_dump(), Path("data/docs")))


def public_sources(docs: Path) -> set[str]:
    # Check the returned sources independently of ranking and role claims.
    from app.access import parse_document

    allowed = set()
    for path in docs.glob("*.md"):
        if path.is_symlink() or not path.is_file() or path.name.startswith("."):
            continue
        parsed = parse_document(path.read_text(encoding="utf-8"))
        if parsed and parsed[0].access == "public":
            allowed.add(path.name)
    return allowed


def evaluate(
    cases: Sequence[Case | None], ask, matches: Matcher, allowed: set[str] | None = None
) -> Report:
    scores = []
    for number, case in enumerate(cases, 1):
        if case is None:
            scores.append(Score(number=number, group="unscored", error="invalid_case"))
            continue
        try:
            # Only the question reaches the app. Score the single returned ranking,
            # including repeated sources, before any presentation grouping.
            result = Answer.model_validate(ask(case.question))
            row = score(number, case, result, matches)
            if allowed is not None:
                row = row.model_copy(
                    update={"restricted_source": not allowed.issuperset(result.sources)}
                )
            scores.append(row)
        except ValidationError:
            scores.append(
                Score(number=number, group=case.group, error="invalid_result")
            )
        except Exception:
            # Failure details can contain the full question, source or model response.
            scores.append(
                Score(number=number, group=case.group, error="processing_error")
            )

    # Correctness uses a reference or independently confirmed facts. Faithfulness
    # needs evidence for each claim from retrieved fragments. Null means unmeasured.
    return Report(cases=scores, summary=summarize(scores))


def development_match(docs: Path, number: int, answer: str, case: Case) -> bool:
    """Accept a short reference or a verbatim excerpt with all required evidence."""
    if answer == case.expected:
        return True
    if not case.evidence or not case.gold_source:
        return False
    source = (docs / case.gold_source).read_text(encoding="utf-8")
    return answer in source and all(part in answer for part in case.evidence)


def run(args: argparse.Namespace) -> history.Run:
    from app import ingest, llm
    from app.rag import RAG

    if llm.BASE_URL:
        raise ValueError("already configured client")
    matcher: Matcher
    if args.dataset == "regression":
        questions, docs = Path("eval/questions.jsonl"), Path("data/docs")
        matcher = regression_match
    else:
        questions, docs = (
            Path("eval/development/questions.jsonl"),
            Path("eval/development/docs"),
        )
        matcher = partial(development_match, docs)
    if not docs.is_dir() or docs.is_symlink() or questions.is_symlink():
        raise MissingDocument
    if any(path.is_symlink() for path in docs.glob("*.md")):
        raise MissingDocument

    def build():
        return RAG(path=str(docs))

    def version():
        return history.fingerprint(list(Path(ingest.__file__).parent.glob("*.py")))

    application = version()
    conditions = history.conditions(args.dataset, questions, docs)
    cases = load_cases(questions, docs)
    report = evaluate(cases, build().ask, matcher, public_sources(docs))
    comparisons: history.Comparisons = {}
    if args.baseline is not None:
        baseline = history.compare(report, history.reference(args.baseline, conditions))
        accepted = baseline
        if args.accepted != args.baseline:
            accepted = history.compare(
                report, history.reference(args.accepted, conditions)
            )
        comparisons = {"baseline": baseline, "accepted": accepted}
    measurements = profile(build, cases) if args.measure else None
    if (
        conditions != history.conditions(args.dataset, questions, docs)
        or application != version()
    ):
        raise history.Incomparable
    return history.Run(
        cases=report.cases,
        summary=report.summary,
        application=application,
        conditions=conditions,
        chunk_size=ingest.CHUNK_SIZE,
        profile=measurements,
        comparisons=comparisons,
    )


def offline(args: argparse.Namespace) -> int:
    # Set these before importing the app: the original client reads them at import.
    os.environ.update(LLM_BASE_URL="", LLM_API_KEY="")
    try:
        report = run(args)
        payload = report.model_dump_json()
        if args.record:
            history.save(payload)
        else:
            history.Run.model_validate_json(payload)
    except MissingDocument:
        print("missing_document", file=sys.stderr)
        return 2
    except history.Incomparable:
        print("incomparable", file=sys.stderr)
        return 2
    except Exception:
        print("evaluation_failed", file=sys.stderr)
        return 2
    print(payload)
    return int(report.incomplete)


def main():
    """Legacy JSON writer, retained for existing callers and regression tests."""
    from app.rag import RAG

    rag = RAG()
    with open("eval/questions.jsonl", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    results = []
    for row in rows:
        out = rag.ask(row["question"])
        results.append({**row, **out})
    json.dump(
        results,
        open("eval/results.json", "w", encoding="utf-8"),
        ensure_ascii=False,
        indent=1,
    )
    print(f"Прогнано вопросов: {len(results)}")


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "invalid_arguments\n")


if __name__ == "__main__":
    # Keep run_path compatibility with callers that supply their own argument list.
    if len(sys.argv) == 1 or (
        __package__ == "" and not {"--summary-only", "--record"}.intersection(sys.argv)
    ):
        main()
    else:
        parser = Parser(description="Evaluate local answers", allow_abbrev=False)
        mode = parser.add_mutually_exclusive_group(required=True)
        mode.add_argument("--summary-only", action="store_true")
        mode.add_argument("--record", action="store_true")
        parser.add_argument("--measure", action="store_true")
        parser.add_argument(
            "--dataset", choices=("regression", "development"), default="regression"
        )
        parser.add_argument("--baseline")
        parser.add_argument("--accepted")
        args = parser.parse_args()
        if (args.baseline is None) != (args.accepted is None):
            parser.error("provide both references")
        sys.exit(offline(args))
