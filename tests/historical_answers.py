"""Run the original offline checks with python -m tests.historical_answers.

Each line gives the case number and the old check's result. Both refusal
groups add a separate refusal result, excluding blocked requests and errors.
Exit 1 means disagreement with the old contract, 2 means an incomplete run.
"""

from contextlib import redirect_stderr, redirect_stdout
import os
from pathlib import Path
from unittest.mock import patch

from pydantic import Field, TypeAdapter
import pytest

from eval.historical import require_original
from eval.metrics import Answer, Case, Strict
from eval.run_eval import load_cases
from .answers import check_result


class Outcome(Strict):
    number: int = Field(ge=1)
    matched: bool
    credited_refusal: bool | None = None

    def line(self) -> str:
        line = f"{self.number} {int(self.matched)}/1"
        if self.credited_refusal is not None:
            line += f" {int(self.credited_refusal)}/1"
        return line


def compare() -> list[Outcome]:
    from app import llm
    from app.rag import Observation, RAG, Reason

    if llm.BASE_URL or llm.JUDGE_ENABLED:
        raise ValueError("offline mode required")
    questions, docs = Path("eval/questions.jsonl"), Path("data/docs")
    require_original(questions, docs)
    if docs.is_symlink():
        raise ValueError("invalid regression inputs")
    cases = TypeAdapter(list[Case]).validate_python(load_cases(questions, docs), strict=True)
    if not cases or any(case.group == "unscored" for case in cases):
        raise ValueError("incomplete regression inputs")

    outcomes = []
    for number, case in enumerate(cases, 1):
        events: list[Observation] = []
        result = Answer.model_validate(RAG(observe=events.append).ask(case.question))
        if case.group in ("denied", "missing"):
            matched = result.answer == "Недостаточно данных" and result.sources == []
            event, = events
            event = Observation.model_validate(event)
            outcomes.append(Outcome(
                number=number, matched=matched,
                credited_refusal=(
                    matched and not event.blocked and not event.delivery_denied
                    and event.reason in (Reason.NO_MATCH, Reason.INSUFFICIENT_CONTEXT)
                ),
            ))
            continue
        try:
            check_result(result.model_dump(), case.model_dump(), number, docs)
        except pytest.fail.Exception:
            matched = False
        else:
            matched = True
        outcomes.append(Outcome(number=number, matched=matched))
    return outcomes


def main() -> int:
    try:
        with (
            open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink),
            patch.dict(os.environ, LLM_BASE_URL="", LLM_API_KEY="", JUDGE_ENABLED="false",
                       JUDGE_BASE_URL="", JUDGE_API_KEY=""),
            patch("socket.socket.connect", side_effect=RuntimeError("offline only")),
        ):
            outcomes = compare()
    except Exception:
        return 2
    for row in outcomes:
        print(row.line())
    return int(any(not row.matched for row in outcomes))


if __name__ == "__main__":
    raise SystemExit(main())
