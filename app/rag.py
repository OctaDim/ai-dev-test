from collections.abc import Callable
from enum import Enum
from http.client import HTTPException
from pathlib import Path
from typing import Annotated

from pydantic import Field, TypeAdapter, ValidationError

from . import access, judge, llm
from .delivery import DeliveryDenied
from .errors import INSUFFICIENT as INSUFFICIENT
from .access import AccessContext, Contract, Document, Fragment
from .safety import MASKED, UnsafeGeneration, blocks_query, check_candidate
from .sources import Snapshot, checked_block, source_block
from .ingest import iter_fragments, load_docs
from .retriever import DEFAULT_TOP_K, Retriever, Search
from .llm import Prompt, complete

Text = Annotated[str, Field(strict=True, pattern=r"\S")]
search_hits = TypeAdapter(list[Fragment])


class Result(Contract):
    answer: Text
    sources: list[Text]


class Reason(Enum):
    """Outcome of processing, independent of the question's evaluation label."""

    ANSWERED = "ANSWERED"
    BLOCKED = "BLOCKED"
    NO_MATCH = "NO_MATCH"
    INSUFFICIENT_CONTEXT = "INSUFFICIENT_CONTEXT"
    ERROR = "ERROR"


class Observation(Contract):
    """Request-local outcome for trusted instrumentation, never part of the reply."""

    ranking: tuple[str, ...] = ()
    review: judge.Decision | None = None
    blocked: bool = False
    isolated: bool = False
    delivery_denied: bool = False
    snapshot: Snapshot | None = Field(default=None, repr=False, exclude=True)
    reason: Reason = Field(
        default_factory=lambda data: Reason.BLOCKED if data.get("blocked") else Reason.ANSWERED
    )


class RAG:
    def __init__(
        self, path: str | Path = "data/docs", *,
        observe: Callable[[Observation], None] | None = None,
    ) -> None:
        self._observe = observe
        self._path = Path(path).absolute()

    def _index(
        self, context: AccessContext, on_isolation: Callable[[], None] | None = None,
    ) -> tuple[Retriever, tuple[Document, ...]]:
        documents = load_docs(self._path, context=context, on_isolation=on_isolation)
        index = Retriever(iter_fragments(documents))
        return index, tuple(Document.model_validate(raw) for raw in documents)

    @property
    def r(self) -> Retriever:
        """Build the employee index on demand for standalone measurements."""
        context = access.resolve("employee")
        return self._index(context)[0] if context else Retriever([])

    def _reply(
        self, observation: Observation, result: Result | None = None, *,
        error: Exception | None = None, access_denied: bool = False,
    ):
        """Publish one internal event and expose only the existing public contract."""
        if self._observe:
            self._observe(observation)
        if error is not None:
            raise error from None
        if observation.reason is Reason.BLOCKED and not access_denied:
            return Result(answer=MASKED, sources=[]).model_dump()
        if access_denied or observation.reason in (Reason.NO_MATCH, Reason.INSUFFICIENT_CONTEXT):
            return Result(answer=INSUFFICIENT, sources=[]).model_dump()
        if observation.reason is not Reason.ANSWERED or result is None:
            raise ValueError("missing response")
        return result.model_dump()

    def ask(self, question, user_role=None):
        """Show ranked excerpts from permitted documents when running offline.

        With generation enabled, the answer precedes the same excerpts after
        programmatic checks and, when enabled, post-generation review.
        Refusals and blocked requests have no sources.
        """
        context = access.resolve(user_role)
        if context is None:
            return self._reply(Observation(blocked=True), access_denied=True)
        try:
            request = Search(query=question, k=DEFAULT_TOP_K)
        except ValidationError:
            raise ValueError("invalid question") from None

        if blocks_query(request.query):
            return self._reply(Observation(blocked=True))

        isolated = False

        def mark_isolation() -> None:
            nonlocal isolated
            isolated = True

        failure: Exception | None = None
        try:
            index, documents = self._index(context, mark_isolation)
            raw = index._search_selected(request)
            try:
                hits = search_hits.validate_python(raw, strict=True)
            except ValidationError:
                raise ValueError("invalid search result") from None
            try:
                selected = index.locate(tuple(hits))
            except ValueError:
                selected = None
            snapshot = Snapshot(documents=documents, selected=selected) if selected is not None else None
        except Exception as exc:
            failure = exc
        if failure is not None:
            return self._reply(Observation(reason=Reason.ERROR, isolated=isolated), error=failure)
        if snapshot is None:
            return self._reply(Observation(blocked=True, isolated=isolated), access_denied=True)
        ranking = tuple(h.source for h in snapshot.selected)

        # Keep callbacks and sanitized Python errors outside exception handlers.
        # Otherwise the original provider diagnostics remain in the active context.
        denied = False
        unsafe = False
        decision = None
        result = None
        reason = Reason.ERROR
        try:
            reason, result, decision = self._prepare(request, snapshot)
        except DeliveryDenied:
            denied = True
            failure = ValueError("model delivery denied")
        except UnsafeGeneration as exc:
            reason, unsafe, failure = Reason.BLOCKED, True, exc
        except (OSError, HTTPException, LookupError, ValueError, TypeError):
            failure = ValueError("response preparation failed")
        except Exception as exc:
            failure = exc

        event = Observation(
            reason=reason, ranking=ranking, isolated=isolated, review=decision,
            blocked=unsafe, delivery_denied=denied, snapshot=None if unsafe else snapshot,
        )
        return self._reply(event, result, error=failure)

    @staticmethod
    def _prepare(
        request: Search, snapshot: Snapshot,
    ) -> tuple[Reason, Result | None, judge.Decision | None]:
        if not snapshot.selected:
            return Reason.NO_MATCH, None, None
        block = checked_block(snapshot, source_block(snapshot))
        if not llm.configured():
            return Reason.ANSWERED, Result(answer=block.text, sources=list(block.names)), None

        if not llm.RULES or (llm.JUDGE_ENABLED and not judge.INSTRUCTION):
            raise ValueError("missing model instruction")
        prompt = Prompt(question=request.query, fragments=block.fragments)
        budget = llm.ModelBudget()
        generated = Result(answer=complete(prompt.model_dump_json(), budget), sources=[])
        check_candidate(generated.answer, block.names, llm.RULES)
        decision = None
        if llm.JUDGE_ENABLED:
            review = llm.confirm or judge.review
            verdict = budget.call("judge", lambda seconds: review(prompt, generated.answer, seconds))
            if isinstance(verdict, judge.Decision):
                decision = verdict
                if decision is judge.Decision.INSUFFICIENT:
                    return Reason.INSUFFICIENT_CONTEXT, None, decision
                if decision is not judge.Decision.ALLOW:
                    return Reason.BLOCKED, None, decision
            elif verdict is not True:
                raise ValueError("unconfirmed answer")

        if generated.answer.strip() == INSUFFICIENT:
            return Reason.INSUFFICIENT_CONTEXT, None, decision
        result = Result(answer=generated.answer + "\n\n" + block.text, sources=list(block.names))
        return Reason.ANSWERED, result, decision
