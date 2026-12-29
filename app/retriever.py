import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable

from pydantic import Field, ValidationError

from . import access
from .access import Contract, Fragment
from .context import LocatedFragment
from .safety import blocks_query
from .sources import positioned, with_headings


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
        self._selection: tuple[LocatedFragment, ...] = ()

    def _search_selected(self, request: Search) -> list[dict[str, str]]:
        """Internal path for a request-local index of already permitted documents."""
        return self._select(request, self._chunks)

    def _select(self, request: Search, allowed: tuple[Fragment, ...]) -> list[dict[str, str]]:
        pieces = tuple(positioned(allowed))
        order = self._rank(request, self._search_texts(pieces))
        # Identical bodies can have different headings and therefore different ranks.
        self._selection = tuple(pieces[i] for i in order)
        return [allowed[i].model_dump() for i in order]

    def locate(self, hits: tuple[Fragment, ...]) -> tuple[LocatedFragment, ...]:
        """Bind the last search on this index to its original positions."""
        if [h.model_dump() for h in hits] != [
            part.model_dump(exclude={"start"}) for part in self._selection
        ]:
            raise ValueError("unbound selection")
        return self._selection

    def search(
        self, query: str, k: int = DEFAULT_TOP_K, *, user_role: object = None
    ) -> list[dict[str, str]]:
        self._selection = ()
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
        return self._select(request, allowed)

    @staticmethod
    def _search_texts(allowed: tuple[LocatedFragment, ...]) -> list[str]:
        """Reassemble only permitted text, keeping the original tie order across files."""
        groups: dict[str, list[int]] = defaultdict(list)
        texts = [part.text for part in allowed]
        for i, part in enumerate(allowed):
            groups[part.source].append(i)
        for indices in groups.values():
            pieces = tuple(allowed[i] for i in indices)
            body = "".join(part.text for part in pieces)
            for i, (_, searchable) in zip(indices, with_headings(body, pieces), strict=True):
                texts[i] = searchable
        return texts

    @staticmethod
    def _rank(request: Search, texts: list[str]) -> list[int]:
        """Return positions in the supplied, authorized sequence."""
        tokens = [Counter(tokenize(text)) for text in texts]
        df: Counter[str] = Counter()
        for counts in tokens:
            df.update(counts.keys())

        q = tokenize(request.query)
        n = len(texts)
        if not q or not texts:
            return []
        mean_length = sum(counts.total() for counts in tokens) / n
        if not mean_length:
            return []
        k1, b = 1.2, 0.75
        scored = []
        for index, counts in enumerate(tokens):
            norm = k1 * (1 - b + b * counts.total() / mean_length)
            weight = sum(
                math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                * counts[w] * (k1 + 1) / (counts[w] + norm)
                for w in q if w in counts
            )
            if weight > 0:
                scored.append((weight, index))
        scored.sort(key=lambda item: -item[0])
        return [index for _, index in scored[: request.k]]
