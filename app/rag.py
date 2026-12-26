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


def denied():
    return Result(answer="Доступ ограничен", sources=[]).model_dump()


class RAG:
    def __init__(self, path: str | Path = "data/docs") -> None:
        self._path = Path(path).absolute()
        self._documents: dict[str, tuple[str, str]] = {}
        self.r = Retriever([])
        self._refresh()

    def _refresh(self) -> None:
        documents = load_docs(self._path)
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
        self._refresh()
        return all(
            context.allows(hit)
            and self.r.contains(hit)
            and version.get(hit.source) == self._documents.get(hit.source)
            for hit in hits
        )

    def ask(self, question, user_role=None):
        context = access.resolve(user_role)
        if context is None:
            return denied()
        try:
            question = question_text.validate_python(question)
        except ValidationError:
            raise ValueError("invalid question") from None

        self._refresh()
        version = self._documents
        raw = self.r.search(question, user_role=user_role)
        try:
            hits = search_hits.validate_python(raw, strict=True)
        except ValidationError:
            return denied()
        if not self._current(context, user_role, hits, version):
            return denied()
        ctx = "\n".join(f"[{i + 1}]{h.text}" for i, h in enumerate(hits))
        answer = complete(PROMPT.format(ctx=ctx, q=question))
        if not self._current(context, user_role, hits, version):
            return denied()
        try:
            return Result(answer=answer, sources=[h.source for h in hits]).model_dump()
        except ValidationError:
            raise ValueError("invalid response") from None
