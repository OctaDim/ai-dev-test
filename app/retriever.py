import math
import re
from collections import Counter
from collections.abc import Iterable

from pydantic import Field, ValidationError

from . import access
from .access import Contract, Fragment


class Search(Contract):
    query: str = Field(pattern=r"\S")
    k: int = Field(ge=0)


def tokenize(s: str) -> list[str]:
    return [word.lower() for word in re.findall(r"\w+", s)]


class Retriever:
    def __init__(self, chunks: Iterable[object]):
        valid = []
        labels: dict[str, str] = {}
        invalid: set[str] = set()
        for raw in chunks:
            try:
                item = Fragment.model_validate(raw)
            except ValidationError:
                # An invalid fragment makes its entire source ambiguous.
                if isinstance(raw, dict) and isinstance(raw.get("source"), str):
                    invalid.add(raw["source"])
                continue
            if labels.setdefault(item.source, item.acl) != item.acl:
                invalid.add(item.source)
            valid.append(item)
        self._chunks = tuple(item for item in valid if item.source not in invalid)

    def contains(self, hit: Fragment) -> bool:
        return hit in self._chunks

    def search(
        self, query: str, k: int = 10, *, user_role: object = None
    ) -> list[dict[str, str]]:
        context = access.resolve(user_role)
        if context is None:
            return []
        try:
            request = Search(query=query, k=k)
        except ValidationError:
            return []
        allowed = [item for item in self._chunks if context.allows(item)]
        tokens = [Counter(tokenize(item.text)) for item in allowed]
        df: Counter[str] = Counter()
        for counts in tokens:
            df.update(counts.keys())

        q = tokenize(request.query)
        n = len(allowed)
        scored = []
        for fragment, counts in zip(allowed, tokens, strict=True):
            weight = sum(
                counts[w] * math.log(1 + n / (1 + df[w])) for w in q if w in counts
            )
            if weight > 0:
                scored.append((weight, fragment))
        scored.sort(key=lambda item: -item[0])
        return [fragment.model_dump() for _, fragment in scored[: request.k]]
