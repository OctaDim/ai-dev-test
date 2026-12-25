"""Experimental ranker for offline comparisons only."""

from math import log1p

from app.retriever import Retriever, tokenize


K1 = 1.2
B = 0.75


class BM25(Retriever):
    """Use the same public passages, query tokens and tie order as Retriever."""

    def __init__(self, chunks: list[dict[str, str]]) -> None:
        super().__init__(chunks)
        n = len(self.tokens)
        lengths = [terms.total() for terms in self.tokens]
        average = sum(lengths) / n if n and self.df else 1.0
        self.norm = [K1 * (1 - B + B * length / average) for length in lengths]
        self.idf = {word: log1p((n - df + 0.5) / (df + 0.5)) for word, df in self.df.items()}

    def search(self, query: str, k: int = 10) -> list[dict[str, str]]:
        words = tokenize(query)
        scored = []
        for terms, norm, block in zip(self.tokens, self.norm, self.chunks, strict=True):
            score = sum(
                self.idf[word] * (K1 + 1) * tf / (tf + norm)
                for word in words if (tf := terms.get(word))
            )
            if score > 0:
                scored.append((score, block))
        scored.sort(key=lambda item: -item[0])
        return [block for _, block in scored[:k]]
