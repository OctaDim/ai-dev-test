"""Build one ordered block from the authorized, checked request snapshot."""

from collections import defaultdict, deque
from itertools import groupby
import re

from pydantic import ConfigDict, validate_call

from .access import Contract, Document, Fragment
from .context import Excerpt, LocatedFragment, check_excerpt, restore

_STRICT = ConfigDict(strict=True, hide_input_in_errors=True)
_HEADING = re.compile(r"(?m)^[ \t]{0,3}(#{1,6})[ \t]+(.+?)\s*$")
_CAPTION = re.compile(r"(?i)^(?:таблица|table)\b")


class Snapshot(Contract):
    documents: tuple[Document, ...]
    selected: tuple[LocatedFragment, ...]
    blocked: bool = False


class SourceBlock(Contract):
    names: tuple[str, ...]
    text: str
    excerpts: tuple[Excerpt, ...]


@validate_call(config=_STRICT, validate_return=True)
def locate(chunks: tuple[Fragment, ...], ranked: tuple[Fragment, ...]) -> tuple[LocatedFragment, ...]:
    # Equal fragments tie in stable index order. Each occurrence is consumed once.
    positions: dict[Fragment, deque[int]] = defaultdict(deque)
    offsets: dict[str, int] = defaultdict(int)
    for item in chunks:
        positions[item].append(offsets[item.source])
        offsets[item.source] += len(item.text)
    hits = []
    for hit in ranked:
        if not positions[hit]:
            raise ValueError("unbound search result")
        hits.append(LocatedFragment(**hit.model_dump(), start=positions[hit].popleft()))
    return tuple(hits)


def _heading_path(text: str, start: int) -> list[str]:
    path: list[tuple[int, str]] = []
    for match in _HEADING.finditer(text, 0, start):
        depth = len(match[1])
        while path and path[-1][0] >= depth:
            path.pop()
        path.append((depth, match[0].strip()))
    return [line for _, line in path]


def _render_document(number: int, doc: Document, parts: list[Excerpt]) -> str:
    title = _HEADING.match(doc.text.lstrip())
    heading = title[0].strip() if title and title[1] == "#" else None
    label = f"{number}. {doc.source}"
    if heading and title and title[2].strip() != doc.source:
        label = f"{number}. {title[2].strip()}\nФайл: {doc.source}"
    lines = [label]
    last_path: list[str] = []
    first = len(doc.text) - len(doc.text.lstrip())
    for part in parts:
        path = _heading_path(doc.text, part.start)
        if heading and path[:1] == [heading]:
            path = path[1:]
        # A higher-ranked exception may have put the reader in a subsection.
        # Reopen the parent before showing its general rule.
        if path and len(path) < len(last_path) and path == last_path[:len(path)]:
            lines.append(path[-1])
        for i, line in enumerate(path):
            if last_path[:i + 1] != path[:i + 1]:
                lines.append(line)
        last_path = path
        body = part.text
        if heading and part.start == first and body.startswith(heading):
            body = body.removeprefix(heading).lstrip()
        if part.table:
            prefix = doc.text[:part.start].rstrip()
            caption = prefix.rsplit("\n", 1)[-1].strip()
            if _CAPTION.match(caption) and lines[-1].splitlines()[-1].strip() != caption:
                lines.append(caption)
        if body:
            lines.append(body)
        if not part.table:
            # A ranked span can already contain the headings of the next table.
            last_path = _heading_path(doc.text, part.start + len(part.text))
            if heading and last_path[:1] == [heading]:
                last_path = last_path[1:]
    return "\n\n".join(lines)


def _selection(
    snapshot: Snapshot,
) -> tuple[dict[str, Document], dict[str, list[LocatedFragment]]]:
    docs = {doc.source: doc for doc in snapshot.documents}
    if len(docs) != len(snapshot.documents):
        raise ValueError("ambiguous document")
    groups: dict[str, list[LocatedFragment]] = defaultdict(list)
    for hit in snapshot.selected:
        if hit.source not in docs:
            raise ValueError("unknown document")
        groups[hit.source].append(hit)
    return docs, groups


@validate_call(config=_STRICT, validate_return=True)
def source_block(
    snapshot: Snapshot, *, sentences: bool = True, tables: bool = True,
) -> SourceBlock:
    docs, groups = _selection(snapshot)
    excerpts = tuple(
        part for name, hits in groups.items()
        for part in restore(docs[name], tuple(hits), sentences=sentences, tables=tables)
    )
    return _render(docs, excerpts)


def _render(docs: dict[str, Document], excerpts: tuple[Excerpt, ...]) -> SourceBlock:
    names = []
    lines = []
    for name, group in groupby(excerpts, key=lambda item: item.source):
        names.append(name)
        lines.append(_render_document(len(names), docs[name], list(group)))
    if lines:
        lines.insert(0, "Найденные источники")
    return SourceBlock(names=tuple(names), text="\n\n".join(lines), excerpts=excerpts)


def checked_block(snapshot: Snapshot, block: SourceBlock) -> SourceBlock:
    """Bind the final display and model input to the same permitted, in-memory selection."""
    block = SourceBlock.model_validate(block)
    docs, groups = _selection(snapshot)
    if snapshot.blocked or not block.text or block.names != tuple(groups):
        raise ValueError("unbound source list")
    for part in block.excerpts:
        if part.source not in groups:
            raise ValueError("unbound excerpt")
        check_excerpt(docs[part.source].text, part, tuple(groups[part.source]))
    # Re-rendering the supplied excerpts would also accept a clipped condition
    # or a reordered list. Bind the entire block to the original ranked hits.
    if block != source_block(snapshot):
        raise ValueError("altered source block")
    return block
