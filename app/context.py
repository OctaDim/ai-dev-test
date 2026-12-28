"""Restore excerpts from the checked text selected for one request, without I/O."""

import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from typing import Annotated

from pydantic import ConfigDict, Field, validate_call

from .access import Contract, Document, Fragment


class LocatedFragment(Fragment):
    start: int = Field(ge=0)


class Excerpt(Contract):
    start: int = Field(default=0, ge=0)
    table: bool = False
    source: str = Field(pattern=r"^[^/\\\x00-\x1f\x7f]+\.md$")
    offsets: tuple[Annotated[int, Field(ge=0)], ...] = Field(min_length=1)
    text: str = Field(min_length=1)


# Only extend within a prose region. Paragraphs, list items and Markdown
# headings can end without punctuation, even in the middle of a document.
_BREAK = re.compile(
    r'(?m:^[ \t]*#{1,6}[ \t]+[^\n]*\n)'
    r'|\n[ \t]*\n+|\n(?=[ \t]*(?:#{1,6}|[-*+]|\d+[.)])\s)'
    # A name can start with a capital after an abbreviated title or address.
    # Never carry a prefix across a paragraph or a Markdown heading.
    r'|(?P<prefix>(?m:^[ \t]*\d+|\b[^\W\d_]'
    r'|\b(?i:им|акад|проф|доц|ул|пер|просп|пл|пос|дер))\.[ \t]+)'
    r'|(?P<stop>[.!?…])[»”"\')\]]*\s+'
)
_PIPE = re.compile(r"(?<!\\)\|")
_DIVIDER = re.compile(r":?-{3,}:?")


def _tables(text: str) -> Iterator[tuple[list[tuple[int, int]], int]]:
    """Yield row offsets and number of header lines including the separator."""
    lines = re.finditer(r"[^\n]+", text)
    rows: list[tuple[int, int]] = []
    headers = 0
    previous_end = -1
    for line in lines:
        row = line[0].strip()
        has_pipe = _PIPE.search(row) is not None
        if rows and (not has_pipe or line.start() > previous_end + 1):
            if headers:
                yield rows, headers
            rows, headers = [], 0
        if has_pipe:
            cells = _PIPE.split(row.strip("|"))
            if rows and not headers and all(_DIVIDER.fullmatch(c.strip()) for c in cells):
                headers = len(rows) + 1
            rows.append(line.span())
            previous_end = line.end()
    if headers:
        yield rows, headers


def _prose(
    text: str, start: int, end: int, hits: tuple[LocatedFragment, ...]
) -> Iterator[tuple[list[int], str, int, bool]]:
    """Expand to sentence boundaries and merge only overlapping source spans."""
    boundaries = [start]
    for separator in _BREAK.finditer(text, start, end):
        # Keep initials, list numbers and lower-case continuations together.
        if separator["prefix"]:
            continue
        if (separator["stop"] == "." and "\n" not in separator[0]
                and text[separator.end():separator.end() + 1].islower()):
            continue
        boundaries.append(separator.end())
    boundaries.append(end)
    spans = []
    for rank, hit in enumerate(hits):
        lo = max(start, hit.start)
        hi = min(end, hit.start + len(hit.text))
        if lo >= hi or not text[lo:hi].strip():
            continue
        lo += len(text[lo:hi]) - len(text[lo:hi].lstrip())
        hi = lo + len(text[lo:hi].rstrip())
        left = boundaries[bisect_right(boundaries, lo) - 1]
        right = boundaries[bisect_left(boundaries, hi)]
        spans.append((left, right, rank))

    merged: list[tuple[int, int, list[int]]] = []
    for left, right, rank in sorted(spans):
        if merged and left < merged[-1][1]:
            begin, stop, ranks = merged.pop()
            merged.append((begin, max(stop, right), [*ranks, rank]))
        else:
            merged.append((left, right, [rank]))
    for left, right, ranks in merged:
        content = text[left:right]
        offset = left + len(content) - len(content.lstrip())
        yield sorted(ranks), content.strip(), offset, False


def _selected_rows(
    text: str, rows: list[tuple[int, int]], headers: int, hits: tuple[LocatedFragment, ...],
) -> tuple[list[int], str]:
    selected = set(range(headers))
    ranks = []
    for rank, hit in enumerate(hits):
        matching = [
            i for i, (a, b) in enumerate(rows)
            if a < hit.start + len(hit.text) and hit.start < b
        ]
        if matching:
            selected.update(matching)
            ranks.append(rank)
    return ranks, "\n".join(text[a:b] for i, (a, b) in enumerate(rows) if i in selected)


def check_excerpt(text: str, part: Excerpt, hits: tuple[LocatedFragment, ...]) -> None:
    """Verify the selected occurrence, including noncontiguous rows of a single table."""
    if part.table:
        for rows, headers in _tables(text):
            if rows[0][0] != part.start:
                continue
            ranks, body = _selected_rows(text, rows, headers, hits)
            if part.text == body and part.offsets == tuple(hits[i].start for i in ranks):
                return
            break
    elif text.startswith(part.text, part.start):
        end = part.start + len(part.text)
        overlaps = {hit.start for hit in hits
                    if hit.start < end and part.start < hit.start + len(hit.text)}
        if overlaps.issuperset(part.offsets):
            return
    raise ValueError("unbound excerpt")


@validate_call(config=ConfigDict(strict=True, hide_input_in_errors=True))
def restore(
    document: Document, hits: tuple[LocatedFragment, ...], *,
    sentences: bool = True, tables: bool = True,
) -> tuple[Excerpt, ...]:
    """Recover ranked hits using a single already checked, permitted document."""
    text = document.text
    for hit in hits:
        if (hit.source, hit.acl) != (document.source, document.acl) or not text.startswith(
            hit.text, hit.start
        ):
            raise ValueError("fragment outside selected document")

    blocks: list[tuple[list[int], str, int, bool]] = []

    def raw(left: int, right: int) -> None:
        for rank, hit in enumerate(hits):
            lo = max(hit.start, left)
            hi = min(hit.start + len(hit.text), right)
            if lo < hi and text[lo:hi].strip():
                body = text[lo:hi]
                blocks.append(([rank], body.strip(), lo + len(body) - len(body.lstrip()), False))

    def prose(left: int, right: int) -> None:
        if sentences:
            blocks.extend(_prose(text, left, right, hits))
        else:
            raw(left, right)

    start = 0
    for rows, headers in _tables(text):
        prose(start, rows[0][0])
        start = rows[-1][1]
        if not tables:
            raw(rows[0][0], start)
            continue
        ranks, body = _selected_rows(text, rows, headers, hits)
        if ranks:
            blocks.append((ranks, body, rows[0][0], True))
    prose(start, len(text))
    return tuple(
        Excerpt(
            source=document.source,
            offsets=tuple(hits[i].start for i in ranks),
            text=body, start=offset, table=table,
        )
        for ranks, body, offset, table in sorted(blocks, key=lambda block: block[0][0])
    )
