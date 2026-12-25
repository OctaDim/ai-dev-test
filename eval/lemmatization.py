"""Offline retrieval on kuznetsoffandrey/sberquad, config sberquad, split validation.

Export the split as one JSON object per line (no API wrapper). With pymorphy3
2.0.6 and pymorphy3-dicts-ru 2.4.417150.4580142 in an isolated environment:
python -m eval.lemmatization validation.jsonl
"""

import math
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from functools import lru_cache, partial
from hashlib import sha256
from importlib import import_module
from pathlib import Path

from pydantic import Field

from app.contracts import Contract, Text
from eval.metrics import normalize
from eval.word_forms import normalized_tokens


class Answers(Contract):
    text: list[Text] = Field(min_length=1, max_length=1)
    answer_start: list[int] = Field(min_length=1, max_length=1)


class Example(Contract):
    id: int
    title: str
    context: Text
    question: Text
    answers: Answers


Tokenizer = Callable[[str], list[str]]


def tokenizer(analyze: Callable[[str], str | None], *, lemma: bool) -> Tokenizer:
    def tokens(text: str) -> list[str]:
        result = []
        for word in re.findall(r"\w+", text.casefold()):
            normal = analyze(word)
            if normal is not None:
                result.append((normal if lemma else word).replace("ё", "е"))
        return result

    return tokens


def analyzers() -> dict[str, Tokenizer]:
    # Optional experiment dependency. Do not load a dictionary on app startup.
    morph = import_module("pymorphy3").MorphAnalyzer()

    @lru_cache(maxsize=100_000)
    def analyze(word: str) -> str | None:
        parsed = morph.parse(word)[0]
        if parsed.tag.POS in {"PREP", "CONJ", "PRCL", "INTJ", "NPRO"}:
            return None
        return str(parsed.normal_form)

    return {
        "literal": tokenizer(analyze, lemma=False),
        "manual": partial(normalized_tokens, forms=True, synonyms=True),
        "lemma": tokenizer(analyze, lemma=True),
    }


def measure(
    rows: list[Example], tokenize: Tokenizer, *, absent: bool = False, binary: bool = False,
) -> dict[str, int]:
    """Use project TF-IDF or binary TF and break ties by sentence order.

    Source counts all questions. Supported counts accepted sentences that
    come from the reference context and contain the normalized answer span.
    Absent removes whole contexts and excludes spans still present elsewhere.
    """
    contexts = dict.fromkeys(row.context for row in rows)
    removed = {c for c in contexts if absent and sha256(c.encode()).digest()[0] % 5 == 0}
    passages: list[tuple[str, str]] = []
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for context in contexts:
        if context in removed:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z0-9])", context):
            for term, tf in Counter(tokenize(sentence)).items():
                postings[term].append((len(passages), tf))
            passages.append((context, normalize(sentence)))

    remaining = "\n".join(normalize(c) for c in contexts if c not in removed) if absent else ""
    stats = dict(questions=0, source=0, verifiable=0, answered=0, supported=0,
                 strict_answered=0, strict_supported=0,
                 contexts=len(contexts) - len(removed), sentences=len(passages))
    for row in rows:
        answer = normalize(row.answers.text[0])
        verifiable = answer in normalize(row.context)
        if absent and (row.context not in removed or not verifiable or answer in remaining):
            continue
        stats["questions"] += 1
        stats["verifiable"] += int(verifiable)
        scores: dict[int, float] = defaultdict(float)
        matched: Counter[int] = Counter()
        query = Counter(tokenize(row.question))
        for term, count in query.items():
            hits = postings.get(term, [])
            idf = math.log(1 + len(passages) / (1 + len(hits)))
            for i, tf in hits:
                scores[i] += idf if binary else count * tf * idf
                matched[i] += 1
        if not scores:
            continue
        best = max(scores, key=lambda i: (scores[i], -i))
        source, sentence = passages[best]
        stats["source"] += int(source == row.context)
        if matched[best] >= 2:
            supported = int(verifiable and source == row.context and answer in sentence)
            stats["answered"] += 1
            stats["supported"] += supported
            if 3 * matched[best] >= 2 * len(query):
                stats["strict_answered"] += 1
                stats["strict_supported"] += supported
    return stats


if __name__ == "__main__":
    with Path(sys.argv[1]).open("rb") as stream:
        rows = [Example.model_validate_json(line) for line in stream]
    for name, tokenize in analyzers().items():
        for binary in (False, True):
            for absent in (False, True):
                print(name, f"{binary=} {absent=}", measure(rows, tokenize, absent=absent, binary=binary), flush=True)
