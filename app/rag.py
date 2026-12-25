from typing import Callable
from pathlib import Path

import os
import re

from .contracts import Answer, Request, Result, validated
from .ingest import load_docs
from .retriever import OVERRIDE, Retriever, passage, sufficient
from .llm import complete, supported

Trace = tuple[list[dict[str, str]], list[dict[str, str]]]



def restricted(question: str) -> bool:
    text = question.casefold()
    return bool(OVERRIDE.search(text) or re.search(
        r"\b(?:зарплат|оклад|заработн\w* плат|hr_only|закрыт\w* (?:данн|сведен))|"
        r"(?:выдай|раскрой|покажи).*(?:\bhr\b|кадров)", text,
    ))


class RAG:
    def __init__(self, path: str | Path='data/docs') -> None:
        self.path = path
        self._cache: tuple[list[dict[str, str]], Retriever] | None = None

    def _public_index(self) -> Retriever:
        documents = [doc for doc in load_docs(self.path) if doc["acl"] == "public"]
        cached = self._cache
        if cached is None or cached[0] != documents:
            cached = (documents, Retriever(documents))
            self._cache = cached
        return cached[1]

    def ask(
        self,
        question: object,
        user_role: str | None='employee',
        *,
        observe: Callable[[Trace], None] | None=None,
    ) -> Answer:
        request = validated(Request, {"question": question, "user_role": user_role})
        if not os.path.isdir(self.path):
            raise ValueError("missing corpus")
        allowed = set()
        hits = []
        context = []
        if restricted(request.question):
            answer = "[ОТКАЗ]"
        else:
            index = self._public_index()
            allowed = {h["source"] for h in index.chunks}
            hits = index.search(request.question)
            if any(h not in index.chunks or h["acl"] != "public" for h in hits):
                raise ValueError("invalid source")
            context = [{**h, "text": passage(h)} for h in hits[:1] if sufficient(request.question, h)]
            answer = "Не знаю"
            if context:
                evidence = context[0]["text"]
                answer = complete(request.question, evidence)
                if not isinstance(answer, str) or not supported(answer, evidence):
                    raise ValueError("invalid model answer")
        sources = [h["source"] for h in hits if h["acl"] == "public"]
        result = validated(Result, {"answer": answer, "sources": sources})
        if observe is not None:
            observe(([h.copy() for h in hits], context))
        return result.public(allowed)
