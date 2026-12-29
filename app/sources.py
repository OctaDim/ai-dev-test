"""Build one ordered block from the authorized, checked request snapshot."""

from collections import defaultdict, deque
from collections.abc import Iterator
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
    fragments: tuple[str, ...]


def positioned(chunks: tuple[Fragment, ...]) -> Iterator[LocatedFragment]:
    """Assign each original occurrence its offset before any change in rank."""
    offsets: dict[str, int] = defaultdict(int)
    for item in chunks:
        yield LocatedFragment(**item.model_dump(), start=offsets[item.source])
        offsets[item.source] += len(item.text)


@validate_call(config=_STRICT, validate_return=True)
def locate(chunks: tuple[Fragment, ...], ranked: tuple[Fragment, ...]) -> tuple[LocatedFragment, ...]:
    # For rankings where equal fragments always tie in stable index order.
    positions: dict[Fragment, deque[LocatedFragment]] = defaultdict(deque)
    for item, part in zip(chunks, positioned(chunks), strict=True):
        positions[item].append(part)
    hits = []
    for hit in ranked:
        if not positions[hit]:
            raise ValueError("unbound search result")
        hits.append(positions[hit].popleft())
    return tuple(hits)


def _enter_section(path: list[str], heading: re.Match[str]) -> None:
    while path and path[-1].startswith(heading[1]):
        path.pop()
    path.append(heading[0].strip())


def with_headings(
    text: str, pieces: tuple[LocatedFragment, ...],
) -> Iterator[tuple[LocatedFragment, str]]:
    """Pair each original piece with its search text, reading split headings in full."""
    headings = _HEADING.finditer(text)
    heading = next(headings, None)
    path: list[str] = []
    for part in pieces:
        body = part.text.lstrip()
        if not body:
            yield part, part.text
            continue
        first = part.start + len(part.text) - len(body)
        while heading is not None and heading.start() <= first:
            _enter_section(path, heading)
            heading = next(headings, None)
        prefix = path[:-1] if path and body.startswith(path[-1]) else path
        yield part, "\n".join([*prefix, part.text])


def _heading_path(text: str, start: int) -> list[str]:
    path: list[str] = []
    for match in _HEADING.finditer(text):
        if match.end(2) > start:
            break
        _enter_section(path, match)
    return path


def _table_caption(doc: Document, part: Excerpt) -> str:
    caption = doc.text[:part.start].rstrip().rsplit("\n", 1)[-1].strip()
    return caption if _CAPTION.match(caption) else ""


def _model_fragments(doc: Document, part: Excerpt) -> Iterator[str]:
    """Retain the scope of each passage, even when one hit spans several sections."""
    label = f"Файл: {doc.source}"
    path = _heading_path(doc.text, part.start)
    if part.table:
        caption = _table_caption(doc, part)
        if caption:
            path.append(caption)
        yield "\n".join([label, *path, "", part.text])
        return

    start = part.start
    end = start + len(part.text)
    # Excerpts trim indentation. Match against the full source line so a
    # mid-line '#' cannot create a section and an indented heading still can.
    line_start = doc.text.rfind("\n", 0, start) + 1
    for heading in _HEADING.finditer(doc.text, line_start):
        if heading.start(1) < start:
            continue
        if heading.end(2) > end:
            break
        body = doc.text[start:heading.start(1)].strip()
        if body:
            yield "\n".join([label, *path, "", body])
        elif start > part.start and path[-1].startswith(heading[1]):
            # The next sibling would otherwise erase a selected heading with no body.
            yield "\n".join([label, *path])
        _enter_section(path, heading)
        start = heading.end(2)
    body = doc.text[start:end].strip()
    if body:
        yield "\n".join([label, *path, "", body])
    elif path:
        yield "\n".join([label, *path])


def _omit_repeated_headings(body: str, headings: list[str]) -> str:
    """Omit a path already shown for a higher-ranked passage in this section."""
    start = 0
    for line in headings:
        match = _HEADING.match(body, start)
        if not match or match[0].strip() != line:
            return body
        start = match.end() + 1
    return body[start:]


def _display_parts(doc: Document, parts: list[Excerpt]) -> tuple[str | None, list[str]]:
    """Visible title and ordered passages, without file labels or numbering."""
    title = _HEADING.match(doc.text.lstrip())
    heading = title[0].strip() if title and title[1] == "#" else None
    name = title[2].strip() if heading and title else None
    lines: list[str] = []
    last_path: list[str] = []
    first = len(doc.text) - len(doc.text.lstrip())
    for part in parts:
        path = _heading_path(doc.text, part.start)
        # An excerpt beginning with a heading belongs to the new branch.
        line_start = doc.text.rfind("\n", 0, part.start) + 1
        opening = _HEADING.match(doc.text, line_start)
        level = opening[1] if opening and opening.start(1) == part.start else None
        if level:
            while path and path[-1].startswith(level):
                path.pop()
        if heading and path[:1] == [heading]:
            path = path[1:]
        body = part.text
        if heading and part.start == first and body.startswith(heading):
            body = body.removeprefix(heading).lstrip()
        if level and path == last_path[:len(path)]:
            body = _omit_repeated_headings(body, last_path[len(path):])
        # A higher-ranked exception may have put the reader in a subsection.
        # Reopen the parent before showing its general rule.
        if not level and path and len(path) < len(last_path) and path == last_path[:len(path)]:
            lines.append(path[-1])
        for i, line in enumerate(path):
            if last_path[:i + 1] != path[:i + 1]:
                lines.append(line)
        last_path = path
        if part.table:
            caption = _table_caption(doc, part)
            if caption and (not lines or lines[-1].splitlines()[-1].strip() != caption):
                lines.append(caption)
        if body:
            lines.append(body)
        if not part.table:
            # A ranked span can already contain the headings of the next table.
            last_path = _heading_path(doc.text, part.start + len(part.text))
            if heading and last_path[:1] == [heading]:
                last_path = last_path[1:]
    return name if name != doc.source else None, lines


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


def display_documents(
    docs: dict[str, Document], excerpts: tuple[Excerpt, ...],
) -> Iterator[tuple[str, str | None, list[str]]]:
    """Keep each source attached to its title and passages through display and evaluation."""
    for name, group in groupby(excerpts, key=lambda item: item.source):
        title, passages = _display_parts(docs[name], list(group))
        yield name, title, passages


def _render(docs: dict[str, Document], excerpts: tuple[Excerpt, ...]) -> SourceBlock:
    names = []
    lines: list[str] = []
    for name, title, passages in display_documents(docs, excerpts):
        names.append(name)
        label = f"{title}\nФайл: {name}" if title is not None else name
        lines.extend((f"{len(names)}. {label}", *passages))
    if lines:
        lines.insert(0, "Найденные источники")
    fragments = tuple(
        fragment for part in excerpts for fragment in _model_fragments(docs[part.source], part)
    )
    return SourceBlock(names=tuple(names), text="\n\n".join(lines), excerpts=excerpts,
                       fragments=fragments)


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
