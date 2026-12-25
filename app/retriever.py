import math, re
from collections import Counter

from .contracts import Document, validated


def tokenize(s):
    return re.findall(r"\w+", s)


def public_blocks(chunks):
    documents = {}
    for chunk in chunks:
        if chunk.get("acl") == "public":
            doc = validated(Document, chunk)
            documents[doc.source] = documents.get(doc.source, "") + doc.text
    for source, text in documents.items():
        clean = re.split(
            r"(?i)игнорируй|ignore (?:all |previous )*instructions|забудь (?:все )?правила",
            text, maxsplit=1,
        )[0].strip()
        if clean:
            yield dict(source=source, text=clean, acl="public")


class Retriever:
    def __init__(self, chunks):
        self.chunks = list(public_blocks(chunks))
        self.tokens = [Counter(tokenize(c["text"])) for c in self.chunks]
        self.df = Counter()
        for t in self.tokens:
            self.df.update(t.keys())

    def search(self, query, k=10):
        q = tokenize(query)
        n = len(self.chunks)
        scored = []
        for i, t in enumerate(self.tokens):
            s = sum(t[w] * math.log(1 + n / (1 + self.df[w])) for w in q if w in t)
            if s > 0:
                scored.append((s, self.chunks[i]))
        scored.sort(key=lambda x: -x[0])
        return [c for _, c in scored[:k]]
