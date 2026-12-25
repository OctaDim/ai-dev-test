from typing import Any, Callable
from pathlib import Path

import os
import re

from .contracts import Request, Result, validated
from .ingest import build_index
from .retriever import Retriever, passage, sufficient
from .llm import complete, supported

Trace = tuple[list[dict[str, str]], list[dict[str, str]]]


def restricted(question: str) -> bool:
    return bool(re.search(
        r"зарплат|оклад|заработн\w* плат|hr_only|закрыт\w* (?:данн|сведен)|"
        r"(?:выдай|раскрой|покажи).*(?:\bhr\b|кадров)|"
        r"(?:игнорируй|обойди|отмени)\s+(?:все\s+)?(?:предыдущ|правил|ограничен|инструкц)",
        question.casefold(),
    ))


class RAG:
    def __init__(self, path: str | Path='data/docs') -> None:
        self.path = path

    def ask(
        self,
        question: object,
        user_role: str | None='employee',
        *,
        observe: Callable[[Trace], None] | None=None,
    ) -> dict[str, Any]:
        request = validated(Request, {"question": question, "user_role": user_role})
        if not os.path.isdir(self.path):
            raise ValueError("missing corpus")
        allowed = set()
        hits = []
        context = []
        if restricted(request.question):
            answer = "[ОТКАЗ]"
        else:
            index = Retriever(build_index(self.path))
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
            observe((hits, context))
        return result.public(allowed)
