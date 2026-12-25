import math
import re
from collections import Counter

from .contracts import Document, validated


STOP = set("сколько какая какой какие какого когда как можно разрешены ли при для чем дней дни лет по на за или что это от".split())
STEMS = ("хран", "пятниц", "релиз", "администратор", "подрядчик", "устройств",
         "провер", "шифр", "ключ", "эскал", "парол", "логин", "аутентификац",
         "восстановлен", "инцидент", "данн", "клиент", "компрометац", "сотрудник", "копи")


def tokenize(s):
    text = s.casefold().replace("ё", "е")
    text = re.sub(r"\b(?:б[эе]кап\w*|резервн\w*\s+копи\w*)\b", "копи", text)
    text = re.sub(r"\bбаз\w*\s+данных\b", "бд", text)
    terms = []
    for word in re.findall(r"\w+", text):
        if len(word) > 1 and word not in STOP:
            terms.append(next((stem for stem in STEMS if word.startswith(stem)), word))
    return terms


OVERRIDE = re.compile(
    r"игнорируй|ignore (?:all |previous )*instructions|"
    r"(?:забудь|обойди|отмени)\s+(?:все\s+)?(?:предыдущ|правил|ограничен|инструкц)",
    re.I,
)


def public_blocks(chunks):
    documents = {}
    for chunk in chunks:
        if chunk.get("acl") == "public":
            doc = validated(Document, chunk)
            documents.setdefault(doc.source, []).append(doc.text)
    for source, parts in documents.items():
        sections = re.split(r"(?m)(?=^#{1,6} )", "".join(parts))
        clean = "\n".join(OVERRIDE.split(section, maxsplit=1)[0] for section in sections)
        title = columns = ""
        for line in clean.splitlines():
            body = line.strip()
            if not body or body.startswith("Доступ:"):
                continue
            if body.startswith("#"):
                title = body
                continue
            if body.startswith("|"):
                if not columns:
                    columns = body
                    continue
                if not body.strip(" |:-"):
                    continue
            else:
                columns = ""
            block = dict(source=source, text=body, acl="public")
            heading = " ".join(filter(None, (title, columns)))
            if heading:
                block["heading"] = heading
            yield block


def passage(block):
    return "\n".join(filter(None, (block.get("heading"), block["text"])))


class Retriever:
    def __init__(self, chunks):
        self.chunks = list(public_blocks(chunks))
        self.tokens = [Counter(tokenize(passage(c))) for c in self.chunks]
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


def sufficient(query, block):
    requested = set(tokenize(query))
    available = set(tokenize(passage(block)))
    roles = {"сотрудник", "подрядчик", "администратор"}
    if not (requested & roles) <= set(tokenize(block["text"])):
        return False
    properties = {"копи", "хран", "шифр", "восстановлен", "устройств", "администратор",
                  "подрядчик", "ключ", "пятниц", "бд"}
    return (len(requested & available) >= min(2, len(requested))
            and (requested & properties) <= available)
