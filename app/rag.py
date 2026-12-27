from collections.abc import Callable
from http.client import HTTPException
from pathlib import Path
from typing import Annotated

from pydantic import Field, TypeAdapter, ValidationError

from . import access
from .access import AccessContext, Contract, Fragment
from .ingest import iter_fragments, load_docs
from .retriever import DEFAULT_TOP_K, Retriever, Search
from .llm import Prompt, complete

Text = Annotated[str, Field(strict=True, pattern=r"\S")]
search_hits = TypeAdapter(list[Fragment])


class Result(Contract):
    answer: Text
    sources: list[Text]


INSUFFICIENT = "Недостаточно данных"


class Observation(Contract):
    """Request-local outcome for trusted instrumentation, never part of the reply."""

    ranking: tuple[str, ...] = ()
    blocked: bool = False
    isolated: bool = False


class RAG:
    def __init__(
        self, path: str | Path = "data/docs", *,
        observe: Callable[[Observation], None] | None = None,
    ) -> None:
        self._observe = observe
        self._path = Path(path).absolute()

    def _index(
        self, context: AccessContext, on_isolation: Callable[[], None] | None = None,
    ) -> Retriever:
        documents = load_docs(self._path, context=context, on_isolation=on_isolation)
        return Retriever(iter_fragments(documents))

    @property
    def r(self) -> Retriever:
        """Build the employee index on demand for standalone measurements."""
        context = access.resolve("employee")
        return self._index(context) if context else Retriever([])

    def _reply(self, observation: Observation, result: Result | None = None):
        if self._observe:
            self._observe(observation)
        if result is None or result.answer.strip() == INSUFFICIENT:
            return Result(answer=INSUFFICIENT, sources=[]).model_dump()
        return result.model_dump()

    def ask(self, question, user_role=None):
        context = access.resolve(user_role)
        if context is None:
            return self._reply(Observation(blocked=True))
        try:
            request = Search(query=question, k=DEFAULT_TOP_K)
        except ValidationError:
            raise ValueError("invalid question") from None

        isolated = False

        def mark_isolation() -> None:
            nonlocal isolated
            isolated = True

        index = self._index(context, mark_isolation)
        raw = index._search_selected(request)
        try:
            hits = search_hits.validate_python(raw, strict=True)
        except ValidationError:
            raise ValueError("invalid search result") from None
        if not all(index.contains(hit) for hit in hits):
            return self._reply(Observation(blocked=True, isolated=isolated))
        if not hits:
            return self._reply(Observation(isolated=isolated))
        ranking = tuple(h.source for h in hits)
        prompt = Prompt(question=request.query, fragments=tuple(h.text for h in hits))
        try:
            answer = complete(prompt.model_dump_json())
            result = Result(answer=answer, sources=list(ranking))
        except (OSError, HTTPException, LookupError, ValueError, TypeError):
            result = None
        outcome = Observation(ranking=ranking, isolated=isolated)
        if result is None:
            if self._observe:
                self._observe(outcome)
            raise ValueError("generation failed")
        return self._reply(outcome, result)
