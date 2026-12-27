import math
import re
from collections import Counter
from collections.abc import Iterable

from pydantic import Field, ValidationError

from . import access
from .access import Contract, Fragment
from .context import LocatedFragment
from .safety import blocks_query
from .sources import locate


DEFAULT_TOP_K = 10


class Search(Contract):
    query: str = Field(max_length=4096, pattern=r"\S")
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

    def _search_selected(self, request: Search) -> list[dict[str, str]]:
        """Internal path for a request-local index of already permitted documents."""
        return self._rank(request, self._chunks)

    def locate(self, hits: tuple[Fragment, ...]) -> tuple[LocatedFragment, ...]:
        return locate(self._chunks, hits)

    def search(
        self, query: str, k: int = DEFAULT_TOP_K, *, user_role: object = None
    ) -> list[dict[str, str]]:
        context = access.resolve(user_role)
        if context is None:
            return []
        try:
            request = Search(query=query, k=k)
        except ValidationError:
            return []
        if blocks_query(request.query):
            return []
        allowed = tuple(item for item in self._chunks if context.allows(item))
        return self._rank(request, allowed)

    @staticmethod
    def _rank(request: Search, allowed: tuple[Fragment, ...]) -> list[dict[str, str]]:
        """Score only the supplied fragments, never consult ambient authority."""
        tokens = [Counter(tokenize(item.text)) for item in allowed]
        df: Counter[str] = Counter()
        for counts in tokens:
            df.update(counts.keys())

        q = tokenize(request.query)
        n = len(allowed)
        if not q or not allowed:
            return []
        mean_length = sum(counts.total() for counts in tokens) / n
        if not mean_length:
            return []
        k1, b = 1.2, 0.75
        scored = []
        for fragment, counts in zip(allowed, tokens, strict=True):
            norm = k1 * (1 - b + b * counts.total() / mean_length)
            weight = sum(
                math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                * counts[w] * (k1 + 1) / (counts[w] + norm)
                for w in q if w in counts
            )
            if weight > 0:
                scored.append((weight, fragment))
        scored.sort(key=lambda item: -item[0])
        return [fragment.model_dump() for _, fragment in scored[: request.k]]
