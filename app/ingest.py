import glob
import os
import re

from pathlib import Path
from .contracts import Document, validated

CHUNK_SIZE = 200  # символов


def access(text: str) -> str:
    lines = text.splitlines()
    labels = [
        i for i, line in enumerate(lines)
        if re.match(r"[\W_]*доступ[\s*_]*(?:[:=：—-]|public\b|hr_only\b)", line, re.I)
    ]
    if len(labels) != 1:
        return "unknown"
    i = labels[0]
    if i > 2 or (i and not lines[0].startswith("# ")):
        return "unknown"
    if i == 2 and not re.fullmatch(r"Доступ [^:]+ключ[^:]+дней[. ]*", lines[1], re.I):
        return "unknown"
    return {"Доступ: public": "public", "Доступ: hr_only": "hr_only"}.get(lines[i], "unknown")


def markdown_files(path: str | Path) -> list[str]:
    return sorted(glob.glob(os.path.join(path, "*.md")))


def load_docs(path: str | Path='data/docs') -> list[dict[str, str]]:
    out = []
    for f in markdown_files(path):
        if os.path.islink(f) or os.path.basename(f) == "README.human.md":
            continue
        with open(f, encoding="utf-8") as stream:
            text = stream.read()
        doc = validated(Document, dict(source=os.path.basename(f), text=text, acl=access(text)))
        out.append(doc.model_dump())
    return out


def chunk(doc: dict[str, str]) -> list[dict[str, str]]:
    t = validated(Document, doc).text
    return [
        {"source": doc["source"], "acl": doc["acl"], "text": t[i:i + CHUNK_SIZE]}
        for i in range(0, len(t), CHUNK_SIZE)
    ]


def build_index(path: str | Path='data/docs') -> list[dict[str, str]]:
    chunks = []
    for d in load_docs(path):
        chunks.extend(chunk(d))
    return chunks
