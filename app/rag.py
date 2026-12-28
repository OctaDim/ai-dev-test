from collections.abc import Callable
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


class Observation(Contract):
    """Request-local outcome for trusted instrumentation, never part of the reply."""

    ranking: tuple[str, ...] = ()
    review: judge.Decision | None = None
    blocked: bool = False
    isolated: bool = False
    delivery_denied: bool = False
    snapshot: Snapshot | None = Field(default=None, repr=False, exclude=True)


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

    def _reply(self, observation: Observation, result: Result | None = None):
        if self._observe:
            self._observe(observation)
        if result is None or result.answer.strip() == INSUFFICIENT:
            return Result(answer=INSUFFICIENT, sources=[]).model_dump()
        return result.model_dump()

    def ask(self, question, user_role=None):
        """Show ranked excerpts from permitted documents when running offline.

        With generation enabled, the answer precedes the same excerpts after
        programmatic checks and, when enabled, post-generation review.
        Refusals and blocked requests have no sources.
        """
        context = access.resolve(user_role)
        if context is None:
            return self._reply(Observation(blocked=True))
        try:
            request = Search(query=question, k=DEFAULT_TOP_K)
        except ValidationError:
            raise ValueError("invalid question") from None

        if blocks_query(request.query):
            return self._reply(Observation(blocked=True), Result(answer=MASKED, sources=[]))

        isolated = False

        def mark_isolation() -> None:
            nonlocal isolated
            isolated = True

        index, documents = self._index(context, mark_isolation)
        raw = index._search_selected(request)
        try:
            hits = search_hits.validate_python(raw, strict=True)
        except ValidationError:
            raise ValueError("invalid search result") from None
        try:
            selected = index.locate(tuple(hits))
        except ValueError:
            return self._reply(Observation(blocked=True, isolated=isolated))
        ranking = tuple(h.source for h in selected)
        snapshot = Snapshot(documents=documents, selected=selected)
        outcome = Observation(
            ranking=ranking, isolated=isolated,
            snapshot=snapshot,
        )
        if not selected:
            return self._reply(outcome)
        try:
            block = checked_block(snapshot, source_block(snapshot))
            answer = block.text
            if llm.configured():
                if not llm.RULES or (llm.JUDGE_ENABLED and not judge.INSTRUCTION):
                    raise ValueError("missing model instruction")
                prompt = Prompt(question=request.query, fragments=block.fragments)
                budget = llm.ModelBudget()
                generated = Result(answer=complete(prompt.model_dump_json(), budget), sources=[])
                check_candidate(generated.answer, block.names, llm.RULES)
                if llm.JUDGE_ENABLED:
                    review = llm.confirm or judge.review
                    decision = budget.call(
                        "judge", lambda seconds: review(prompt, generated.answer, seconds)
                    )
                    if isinstance(decision, judge.Decision):
                        outcome = outcome.model_copy(update={"review": decision})
                        if decision is judge.Decision.INSUFFICIENT:
                            return self._reply(outcome)
                        if decision is not judge.Decision.ALLOW:
                            return self._reply(outcome, Result(answer=MASKED, sources=[]))
                    elif decision is not True:
                        raise ValueError("unconfirmed answer")
                if generated.answer.strip() == INSUFFICIENT:
                    answer = INSUFFICIENT
                else:
                    answer = generated.answer + "\n\n" + block.text
            result = Result(answer=answer, sources=list(block.names))
        except DeliveryDenied:
            if self._observe:
                self._observe(outcome.model_copy(update={"delivery_denied": True}))
            raise ValueError("model delivery denied") from None
        except UnsafeGeneration:
            if self._observe:
                self._observe(Observation(ranking=ranking, blocked=True, isolated=isolated))
            raise
        except (OSError, HTTPException, LookupError, ValueError, TypeError):
            result = None
        if result is None:
            if self._observe:
                self._observe(outcome)
            raise ValueError("response preparation failed")
        return self._reply(outcome, result)
