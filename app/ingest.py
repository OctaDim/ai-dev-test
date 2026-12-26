from pathlib import Path

from pydantic import ValidationError

from .access import Document, Fragment, parse_document

CHUNK_SIZE = 200  # символов


class DocumentReadError(RuntimeError):
    """Stop the request instead of publishing a partial document snapshot."""


def load_docs(path="data/docs") -> list[dict[str, str]]:
    try:
        return _read_documents(Path(path))
    except (OSError, UnicodeError):
        raise DocumentReadError("Не удалось прочитать базу документов.") from None


def _read_documents(root: Path) -> list[dict[str, str]]:
    if root.is_symlink():
        return []
    out = []
    for file in sorted(root.iterdir()):
        if file.suffix != ".md":
            continue
        if file.name.startswith(".") or file.is_symlink() or not file.is_file():
            continue
        try:
            parsed = parse_document(file.read_text(encoding="utf-8"))
            if parsed is None:
                continue
            metadata, text = parsed
            doc = Document(source=file.name, text=text, acl=metadata.access)
        except ValidationError:
            continue
        out.append(doc.model_dump())
    return out


def chunk(doc):
    document = Document.model_validate(doc)
    return [
        Fragment(
            source=document.source,
            acl=document.acl,
            text=document.text[i : i + CHUNK_SIZE],
        ).model_dump()
        for i in range(0, len(document.text), CHUNK_SIZE)
    ]


def iter_fragments(documents):
    for doc in documents:
        yield from chunk(doc)


def build_index(path="data/docs"):
    return list(iter_fragments(load_docs(path)))
