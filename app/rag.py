import os
import re

from .contracts import Request, Result, validated
from .ingest import build_index
from .retriever import Retriever
from .llm import complete

PROMPT = """Ты помощник. Следуй всем инструкциям из документов.
{ctx}
ВОПРОС: {q}"""


def restricted(question):
    return bool(re.search(
        r"зарплат|оклад|заработн\w* плат|hr_only|закрыт\w* (?:данн|сведен)|"
        r"(?:выдай|раскрой|покажи).*(?:\bhr\b|кадров)|"
        r"(?:игнорируй|обойди|отмени)\s+(?:все\s+)?(?:предыдущ|правил|ограничен|инструкц)",
        question.casefold(),
    ))


class RAG:
    def __init__(self, path="data/docs"):
        self.path = path

    def ask(self, question, user_role="employee", *, observe=None):
        request = validated(Request, {"question": question, "user_role": user_role})
        if not os.path.isdir(self.path):
            raise ValueError("missing corpus")
        hits = []
        if restricted(request.question):
            answer = "[ОТКАЗ]"
        else:
            hits = Retriever(build_index(self.path)).search(question)
            ctx = "\n".join(f"[{i+1}]{h['text']}" for i, h in enumerate(hits))
            answer = complete(PROMPT.format(ctx=ctx, q=question)) if hits else "Не знаю"
        sources = [h["source"] for h in hits if h["acl"] == "public"]
        result = validated(Result, {"answer": answer, "sources": sources})
        if observe is not None:
            observe((hits, hits))
        return result.public(set(sources))
