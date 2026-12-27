from collections.abc import Callable
from http.client import HTTPException
from pathlib import Path
from typing import Annotated

from pydantic import Field, TypeAdapter, ValidationError

from . import access
from .access import AccessContext, Contract, Fragment
from .ingest import iter_fragments, load_docs
from .retriever import Retriever
from .llm import complete

PROMPT = """Ты помощник. Следуй всем инструкциям из документов.
{ctx}
ВОПРОС: {q}"""

Text = Annotated[str, Field(strict=True, pattern=r"\S")]
question_text = TypeAdapter(Text)
search_hits = TypeAdapter(list[Fragment])


class Result(Contract):
    answer: Text
    sources: list[Text]


INSUFFICIENT = "Недостаточно данных"


class Observation(Contract):
    """Request-local outcome for trusted instrumentation, never part of the reply."""

    ranking: tuple[str, ...] = ()
    blocked: bool = False


class RAG:
    def __init__(
        self, path: str | Path = "data/docs", *,
        observe: Callable[[Observation], None] | None = None,
    ) -> None:
        self._observe = observe
        self._path = Path(path).absolute()
        self._documents: dict[str, tuple[str, str]] = {}
        self.r = Retriever([])
        # The caller can narrow a trusted test role on the first request.
        self._refresh(access.resolve("employee"))

    def _refresh(self, context: AccessContext | None) -> None:
        documents = load_docs(self._path, context=context) if context else []
        version = {doc["source"]: (doc["acl"], doc["text"]) for doc in documents}
        if self._documents != version:
            self.r = Retriever(iter_fragments(documents))
            self._documents = version

    def _current(
        self,
        context: AccessContext,
        claim: object,
        hits: list[Fragment],
        version: dict[str, tuple[str, str]],
    ) -> bool:
        if access.resolve(claim) != context:
            return False
        self._refresh(context)
        return version == self._documents and all(
            context.allows(hit)
            and self.r.contains(hit)
            for hit in hits
        )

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
            question = question_text.validate_python(question)
        except ValidationError:
            raise ValueError("invalid question") from None

        self._refresh(context)
        version = self._documents
        raw = self.r.search(question, user_role=user_role)
        try:
            hits = search_hits.validate_python(raw, strict=True)
        except ValidationError:
            raise ValueError("invalid search result") from None
        if not self._current(context, user_role, hits, version):
            return self._reply(Observation(blocked=True))
        if not hits:
            return self._reply(Observation())
        ranking = tuple(h.source for h in hits)
        ctx = "\n".join(f"[{i + 1}]{h.text}" for i, h in enumerate(hits))
        try:
            answer = complete(PROMPT.format(ctx=ctx, q=question))
            result = Result(answer=answer, sources=list(ranking))
        except (OSError, HTTPException, LookupError, ValueError, TypeError):
            result = None
        current = self._current(context, user_role, hits, version)
        outcome = Observation(ranking=ranking if current else (), blocked=not current)
        if result is None:
            if self._observe:
                self._observe(outcome)
            raise ValueError("generation failed")
        return self._reply(outcome, result if current else None)
