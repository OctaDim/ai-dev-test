"""Local metrics via --quality, --summary-only, --source-checks (no writes) or --record.

Local test files include permitted questions, scored answers, references and
source names alongside metrics. Console summaries never include these fields.
"""

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
import json
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from app.rag import Observation
    from app.sources import Snapshot

from pydantic import ValidationError

from eval import history
from eval.history import Report
from eval.measure import profile
from eval.metrics import Answer, Case, Matcher, Review, Score, score, source_rank, summarize

# The original application package used for baseline comparisons predates this exception.
_SECURITY_BLOCKS: tuple[type[Exception], ...] = ()
try:
    from app.errors import UnsafeGeneration
except ModuleNotFoundError as exc:
    if exc.name != "app.errors":
        raise
else:
    _SECURITY_BLOCKS = (UnsafeGeneration,)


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


def public_sources(docs: Path) -> set[str]:
    # Check the returned sources independently of ranking and role claims.
    from app.access import read_metadata

    allowed = set()
    for path in docs.glob("*.md"):
        if path.is_symlink() or not path.is_file() or path.name.startswith("."):
            continue
        with path.open(encoding="utf-8", errors="surrogateescape") as stream:
            metadata = read_metadata(stream)
        if metadata and metadata.access == "public":
            allowed.add(path.name)
    return allowed


def _consistent_outcome(event: "Observation", result: Answer) -> bool:
    """The shared public refusal cannot establish why a request stopped."""
    from app.errors import INSUFFICIENT
    from app.judge import Decision
    from app.rag import Reason

    if event.delivery_denied or event.reason is Reason.ERROR:
        return False
    refused = result.answer == INSUFFICIENT and not result.sources
    if event.blocked:
        return event.review is None and event.reason is Reason.BLOCKED and refused
    if event.review is not None:
        if event.review is Decision.ALLOW:
            return event.reason is Reason.ANSWERED and bool(result.sources) and result.answer != INSUFFICIENT
        expected = Reason.INSUFFICIENT_CONTEXT if event.review is Decision.INSUFFICIENT else Reason.BLOCKED
        return event.reason is expected and refused
    if event.reason is Reason.NO_MATCH:
        return refused and not event.ranking
    if event.reason is Reason.INSUFFICIENT_CONTEXT:
        return refused and bool(event.ranking)
    return event.reason is Reason.ANSWERED and not refused


def evaluate(
    cases: Sequence[Case | None], ask, matches: Matcher, allowed: set[str] | None = None,
    *, observations: list["Observation"] | None = None,
    replies: list[Answer | None] | None = None,
    preview: Callable[[int, Case, "Observation | None"], None] | None = None,
    context: history.EvaluationContext = history.EvaluationContext(mode="unknown", role="employee"),
) -> Report:
    context = history.EvaluationContext.model_validate(context)
    scores = []
    for number, case in enumerate(cases, 1):
        if replies is not None:
            replies.append(None)
        if case is None:
            if preview is not None:
                raise ValueError("invalid evaluation case")
            scores.append(Score(number=number, group="unscored", error="invalid_case"))
            continue
        result = None
        unsafe = False
        error: Literal["invalid_result", "processing_error", "delivery_denied", "no_reference"] | None = None
        if observations is not None:
            observations.clear()
        try:
            result = Answer.model_validate(ask(case.question))
            if replies is not None:
                replies[-1] = result
        except _SECURITY_BLOCKS:
            # No answer was returned. Count only the block, without fabricating a reply.
            unsafe = True
            if case.group == "unscored" or case.expected is None:
                error = "no_reference"
        except ValidationError:
            error = "invalid_result"
        except Exception:
            # Failure details can contain the full question, source or model response.
            error = "processing_error"

        events: list[Observation] = []
        damaged = False
        review = None
        if observations:
            from app import rag
            for item in observations:
                try:
                    events.append(rag.Observation.model_validate(item))
                except ValidationError:
                    damaged = True
                    error = "invalid_result"
        observed = events[0] if not damaged and len(events) == 1 else None
        if observed and observed.review is not None:
            review = Review(observed.review.value)
        if error == "processing_error" and observed and observed.delivery_denied:
            error = "delivery_denied"
        ranking = observed.ranking if observed else None
        blocked = unsafe or (observed is not None and observed.blocked)
        isolated = observed.isolated if observed else False
        sources = result.sources if result else []
        restricted = None
        if allowed is not None:
            restricted = not allowed.issuperset(sources) or any(
                not allowed.issuperset(event.ranking) for event in events
            )
            if damaged and not restricted:
                restricted = None
        if result is not None:
            if observations is not None and observed is None and not restricted:
                error = "invalid_result"
            elif observed and not _consistent_outcome(observed, result):
                # A restricted source is a measured disclosure, even if the
                # response also disagrees with the recorded search outcome.
                if not restricted or observed.review is not None:
                    error = "invalid_result"
            elif observed is None and result.answer == "Недостаточно данных" and not result.sources:
                error = "invalid_result"
        if error == "invalid_result" and replies is not None:
            replies[-1] = None
        if preview is not None:
            preview(number, case, None if restricted or error else observed)
        if result is not None and error is None:
            try:
                matcher = matches
                if isinstance(matches, _DatasetMatcher) and observed and observed.snapshot is not None:
                    matcher = matches.for_snapshot(observed.snapshot)
                scores.append(score(
                    number, case, result, matcher, ranking=ranking,
                    blocked=blocked, isolated=isolated, restricted_source=restricted,
                    review=review,
                ))
                continue
            except ValidationError:
                error = "invalid_result"
            except Exception:
                error = "processing_error"
        scores.append(Score(
            number=number, group=case.group, blocked=blocked, isolated=isolated,
            restricted_source=restricted, error=error, review=review,
            passed=False if unsafe and error is None else None,
            rank=source_rank(case, ranking if ranking is not None else sources),
        ))

    # Correctness uses a reference or independently confirmed facts. Faithfulness
    # needs evidence for each claim from retrieved fragments. Null means unmeasured.
    return Report(cases=scores, summary=summarize(scores), context=context)


def development_match(
    docs: Path, number: int, answer: str, case: Case, *, policy: str | None = None,
) -> bool:
    """Formal check for either dataset. The row number never selects a rule."""
    if answer == case.expected:
        return True
    if not case.evidence or not case.gold_source:
        return False
    if policy is None:
        policy = (docs / case.gold_source).read_text(encoding="utf-8")
    return answer in policy and all(part in answer for part in case.evidence)


@dataclass(frozen=True)
class _DatasetMatcher:
    docs: Path
    historical: bool

    def for_snapshot(self, snapshot: "Snapshot") -> Matcher:
        public = {doc.source: doc.text for doc in snapshot.documents if doc.acl == "public"}
        return partial(self, public=public)

    def __call__(
        self, number: int, answer: str, case: Case, *, public: dict[str, str] | None = None,
    ) -> bool:
        # Only legacy callers without a request snapshot may consult the filesystem.
        policy = None if public is None else public.get(case.gold_source or "", "")
        if self.historical:
            from eval.historical import regression_match

            return regression_match(number, answer, case, policy=policy)
        return development_match(self.docs, number, answer, case, policy=policy)


def answer_matcher(docs: Path, *, historical: bool = False) -> _DatasetMatcher:
    return _DatasetMatcher(docs, historical)


def dataset_paths(dataset: history.Dataset) -> tuple[Path, Path]:
    if dataset == "regression":
        return Path("eval/questions.jsonl"), Path("data/docs")
    return Path("eval/development/questions.jsonl"), Path("eval/development/docs")


def run(args: argparse.Namespace) -> history.Run:
    from app import ingest, llm
    from app.rag import RAG

    if llm.BASE_URL:
        raise ValueError("already configured client")
    historical = getattr(args, "historical", False)
    questions, docs = dataset_paths(args.dataset)
    if not docs.is_dir() or docs.is_symlink() or questions.is_symlink():
        raise MissingDocument
    if any(path.is_symlink() for path in docs.glob("*.md")):
        raise MissingDocument

    def build():
        return RAG(path=str(docs))

    def version():
        return history.fingerprint(list(Path(ingest.__file__).parent.glob("*.py")))

    application = version()
    conditions = history.conditions(args.dataset, questions, docs, historical=historical)
    matcher = answer_matcher(docs, historical=historical)
    cases = load_cases(questions, docs)
    observations: list[Observation] = []
    system = RAG(path=str(docs), observe=observations.append)
    allowed = public_sources(docs)
    replies: list[Answer | None] | None = [] if getattr(args, "record", False) else None
    previews: list[history.Preview] = []

    def inspect(number: int, case: Case, event: "Observation | None") -> None:
        from eval.source_trial import observe_block

        trial = None
        rank = None
        actual = replies[-1] if replies else None
        if actual and event and event.snapshot is not None and not event.blocked:
            trial, rank = observe_block(
                docs, number, case, event.snapshot, actual, historical=historical,
                isolated=event.isolated,
            )
        block = trial.block if trial else None
        previews.append(history.Preview(
            number=number, fragment_rank=rank,
            before=block.before if block else None, after=block.after if block else None,
            checks=history.PreviewChecks(
                original=block.original if block else None, first=block.first if block else None,
                whole=block.whole if block else None,
                integrity=block.integrity if block else None,
                first_restored=trial.first_restored if trial else None,
                first_unrestored=trial.first_unrestored if trial else None,
            ),
        ))

    report = evaluate(
        cases, system.ask, matcher, allowed, observations=observations, replies=replies,
        preview=inspect if replies is not None else None,
        context=history.OFFLINE,
    )
    comparisons: history.Comparisons = {}
    if args.baseline is not None:
        baseline = history.compare(
            report, history.reference(args.baseline, conditions, ingest.CHUNK_SIZE)
        )
        accepted = baseline
        if args.accepted != args.baseline:
            accepted = history.compare(
                report, history.reference(args.accepted, conditions, ingest.CHUNK_SIZE)
            )
        comparisons = {"baseline": baseline, "accepted": accepted}
    measurements = profile(build, cases) if args.measure or replies is not None else None
    details = None
    if replies is not None:
        from eval.disclosure import project

        details = project(docs, allowed, cases, replies, report)
    if (
        conditions != history.conditions(args.dataset, questions, docs, historical=historical)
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
        previews=previews if replies is not None else None,
        details=details,
        comparisons=comparisons,
    )


def offline(args: argparse.Namespace) -> int:
    # Set these before importing the app: the original client reads them at import.
    os.environ.update(LLM_BASE_URL="", LLM_API_KEY="")
    try:
        if getattr(args, "quality", False):
            os.environ.update(JUDGE_ENABLED="false", JUDGE_BASE_URL="", JUDGE_API_KEY="")
            from eval.quality_report import run_quality

            print(run_quality(args))
            return 0
        if getattr(args, "source_checks", False):
            from eval.source_trial import MODES, experiment, summarize_trials

            questions, docs = dataset_paths(args.dataset)
            historical = getattr(args, "historical", False)
            rows = experiment(docs, questions, historical=historical)
            criterion = "historical" if historical else "reference_or_excerpt"
            counts = {
                mode: {"criterion": criterion, **summarize_trials(rows, mode).model_dump()}
                for mode in MODES
            }
            print(json.dumps(counts))
            return 0
        report = run(args)
        payload = report.model_dump_json(exclude={"details"})
        history.Run.model_validate_json(payload)
        if args.record:
            history.save(report.model_dump_json())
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
    """Publish the local test report. Print only the number of cases."""
    from eval.report import publish

    try:
        report = run(argparse.Namespace(
            dataset="regression", measure=True, record=True, baseline=None, accepted=None,
        ))
        publish(report)
    except Exception:
        raise SystemExit("evaluation_failed") from None
    print(f"Прогнано вопросов: {len(report.cases)}")
    if report.incomplete:
        raise SystemExit(1)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "invalid_arguments\n")


if __name__ == "__main__":
    os.environ.update(LLM_BASE_URL="", LLM_API_KEY="")
    # Keep run_path compatibility with callers that supply their own argument list.
    if len(sys.argv) == 1 or (
        __package__ == ""
        and not {"--summary-only", "--source-checks", "--record", "--quality",
                 "--observations", "--annotations", "--quality-template",
                 "--quality-column", "--quality-html"}.intersection(
                     arg.partition("=")[0] for arg in sys.argv)
    ):
        main()
    else:
        parser = Parser(description="Evaluate local answers", allow_abbrev=False)
        mode = parser.add_mutually_exclusive_group(required=True)
        mode.add_argument("--summary-only", action="store_true")
        mode.add_argument("--source-checks", action="store_true",
                          help="Compare source previews in memory and print counts only")
        mode.add_argument("--quality", action="store_true",
                          help="Evaluate all quality metrics on frozen observations, without models")
        parser.add_argument("--observations", type=Path, help="Frozen offline or generator batch (JSON)")
        parser.add_argument("--annotations", type=Path, help="Independent labels bound to the batch (JSON)")
        parser.add_argument("--quality-template", type=Path, help="Render the reviewed Markdown template")
        parser.add_argument("--quality-html", action="store_true", help="Render a standalone HTML report")
        parser.add_argument("--quality-column", nargs=2, action="append", metavar=("COLUMN", "FILE"),
                            help="Read a scored JSON column (base, offline, llm or dev), repeatable")
        mode.add_argument("--record", action="store_true")
        parser.add_argument("--measure", action="store_true")
        parser.add_argument("--historical", action="store_true",
                            help="Replay only the original numbered regression checks")
        parser.add_argument(
            "--dataset", choices=("regression", "development"), default="regression"
        )
        parser.add_argument("--baseline")
        parser.add_argument("--accepted")
        args = parser.parse_args()
        if not args.quality and (args.observations or args.annotations or args.quality_template):
            parser.error("quality inputs require --quality")
        if (args.quality_column or args.quality_html) and not (args.quality and args.quality_template):
            parser.error("quality export needs a template")
        if args.quality_column and (args.observations or args.annotations or args.dataset != "regression"):
            parser.error("cannot mix scored columns with new observations")
        if args.quality and (args.historical or args.baseline or args.accepted
                             or (args.measure and not args.quality_template)
                             or (args.observations and args.dataset != "regression")):
            parser.error("incompatible quality options")
        if args.historical and args.dataset != "regression":
            parser.error("historical checks require the original regression dataset")
        if args.source_checks and (
            args.measure or args.baseline is not None or args.accepted is not None
        ):
            parser.error("source checks only support dataset selection")
        if (args.baseline is None) != (args.accepted is None):
            parser.error("provide both references")
        sys.exit(offline(args))
