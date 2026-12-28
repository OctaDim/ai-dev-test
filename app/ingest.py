from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from .access import AccessContext, Document, Fragment, read_metadata
from .safety import checked_text
from .settings import startup_settings

CHUNK_SIZE = startup_settings().chunk_size


class DocumentReadError(RuntimeError):
    """Stop the request instead of publishing a partial document snapshot."""


def load_docs(
    path="data/docs", *, context: AccessContext | None = None,
    on_isolation: Callable[[], None] | None = None,
) -> list[dict[str, str]]:
    try:
        return _read_documents(Path(path), context, on_isolation)
    except (OSError, UnicodeError):
        raise DocumentReadError("Не удалось прочитать базу документов.") from None


def _read_documents(
    root: Path, context: AccessContext | None, on_isolation: Callable[[], None] | None,
) -> list[dict[str, str]]:
    if root.is_symlink():
        return []
    out = []
    for file in sorted(root.iterdir()):
        if file.suffix != ".md":
            continue
        if file.name.startswith(".") or file.is_symlink() or not file.is_file():
            continue
        try:
            # Text buffers may read ahead into an inaccessible body. Defer UTF-8
            # errors until the header has established that the body is in scope.
            with file.open(encoding="utf-8", errors="surrogateescape") as stream:
                metadata = read_metadata(stream)
                if metadata is None or (context and not context.permits(metadata.access)):
                    continue
                text = stream.read()
                text.encode("utf-8", errors="strict")
            doc = Document(source=file.name, text=text, acl=metadata.access)
        except ValidationError:
            continue
        checked = checked_text(doc.text)
        unsafe_name = checked_text(doc.source) != doc.source
        if unsafe_name or checked != doc.text:
            if on_isolation:
                on_isolation()
            if unsafe_name or not checked.strip():
                continue
            doc = Document(source=doc.source, acl=doc.acl, text=checked)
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
