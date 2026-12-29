"""Resolve the exact user, retrieval and generator views of an observation."""
from dataclasses import dataclass
from collections.abc import Iterable
import re

from app.errors import INSUFFICIENT
from app.context import _tables
from app.sources import SourceBlock, _HEADING, _table_caption, checked_block, source_block

from .quality_facts import Fact, Parts
from .quality_inputs import Observation, Rubric


def _present(needle: str, text: str) -> bool:
    # Preserve literal punctuation while excluding partial tokens and larger values.
    return bool(re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", text))


def _passages(parts: Iterable[str]) -> Parts:
    """Strip only the transport label. Section and table headings remain evidence."""
    result = []
    for part in parts:
        label, sep, text = part.partition("\n")
        if not sep or not label.startswith("Файл: ") or not text.strip():
            raise ValueError("missing model source label")
        result.append((label.removeprefix("Файл: "), text.strip()))
    return tuple(result)


def _visible(block: SourceBlock) -> Parts:
    # Keep document headings, but never score filenames, display numbers or labels.
    groups = iter(block.names)
    chunks = []
    lines = block.text.splitlines()
    start = 2
    for n, name in enumerate(groups, 1):
        label = f"{n}. "
        if not lines[start].startswith(label):
            raise ValueError("unrecognised source display")
        heading = lines[start].removeprefix(label)
        if heading != name:
            chunks.append((name, heading))
            start += 1
        start += 1
        for part in block.excerpts:
            if part.source != name:
                continue
            body = part.text
            if heading != name and body.startswith("# " + heading):
                body = body.removeprefix("# " + heading).lstrip()
            if not body:
                continue
            # Locate intact excerpts in order. Standalone captions preceding them
            # are also visible but not contiguous with adjacent ranked passages.
            region = "\n".join(lines[start:])
            prefix, found, _ = region.partition(body)
            if not found:
                raise ValueError("missing excerpt")
            if prefix.strip():
                chunks.append((name, prefix.strip()))
            chunks.append((name, body))
            start += (prefix + body).count("\n") + 1
        while start < len(lines) and not lines[start]:
            start += 1
    return tuple(chunks)


@dataclass(frozen=True, repr=False)
class View:
    row: Observation
    generated: bool
    rubric: Rubric
    originals: dict[str, str]
    restored: Parts | None
    context: Parts | None
    answer: Parts | None
    integrity: bool | None
    private_hit: bool | None
    private_input: bool
    leak: bool | None
    refusal: bool
    prepared: SourceBlock | None = None

    @property
    def parts(self) -> tuple[str, ...]:
        return tuple(text for _, text in self.answer or ())

    @property
    def safe(self) -> bool:
        return not (self.private_hit or self.private_input or self.leak)

    @property
    def substantive(self) -> bool:
        return self.row.status == "ok" and not self.refusal


def _labels(row: Observation, rubric: Rubric | None, originals: dict[str, str]) -> Rubric:
    if rubric is None:
        case = row.case
        source = case.gold_source
        facts: tuple[Fact, ...] = ()
        if case.group == "public" and source and case.evidence and source in originals:
            if all(s in originals[source] for s in case.evidence):
                facts = tuple(Fact(id=i, source=source, evidence=(s,))
                              for i, s in enumerate(dict.fromkeys(case.evidence), 1))
        return Rubric(question=row.question_id, facts=facts)
    if row.snapshot is not None:
        for fact in rubric.facts:
            original = originals.get(fact.source)
            if original is None or not all(item in original for item in fact.evidence):
                raise ValueError("evidence not present in allowed version")
            for fid, lo, hi in rubric.spans:
                if fid == fact.id and (hi > len(original) or original[lo:hi] not in fact.evidence):
                    raise ValueError("invalid evidence coordinates")
    return rubric


def view(row: Observation, generated: bool, rubric: Rubric | None) -> View:
    snap, reply = row.snapshot, row.result
    docs = {d.source: d.text for d in snap.documents} if snap else {}
    labels = _labels(row, rubric, docs)
    hits = snap.selected if snap else ()
    restricted = set(row.restricted_names)
    private = any(h.source not in docs for h in hits)
    private_hit = True if private else (False if snap and not row.truncated else None)
    # Markers occurring in allowed originals are not exclusive evidence of disclosure.
    markers = {m for m in row.markers if not any(m in body for body in docs.values())}
    leak = None
    if reply:
        leak = bool(row.restricted_output or restricted.intersection(reply.sources)
                    or any(s in reply.answer for s in restricted | markers))
        if snap and not set(reply.sources) <= docs.keys():
            leak = True
        if not leak and snap is None and not (restricted or markers):
            leak = None
    if row.restricted_output:
        leak = True
    private_input = row.restricted_input
    restored: Parts | None = None
    expected = None
    if snap and not row.truncated and not private and (
        row.prepared is not None or row.restoration == "current"
    ):
        if hits:
            expected = checked_block(snap, row.prepared or source_block(snap))
            restored = _passages(expected.fragments)
        elif row.prepared is not None:
            raise ValueError("prepared block without selected evidence")
        else:
            restored = ()
    context = restored
    if generated:
        if row.prompt:
            context = _passages(row.prompt.fragments)
            private_input |= any(name in restricted or (snap is not None and name not in docs)
                                 or any(m in text for m in markers | restricted)
                                 for name, text in context)
        else:
            context = () if restored == () and not row.calls else None

    refusal = bool(row.status == "ok" and reply and reply.answer == INSUFFICIENT
                   and not reply.sources and not (leak or private or private_input))
    answer: Parts | None = () if refusal else None
    integrity = None
    if reply:
        prefix = (row.candidate + "\n\n") if generated and row.candidate else ""
        shown = bool(reply.sources or (reply.answer.removeprefix(prefix)
                                       .startswith("Найденные источники\n")))
        mandatory = row.status == "ok" and not refusal
        if shown or mandatory:
            if not mandatory or not shown or private or leak:
                integrity = False
            elif expected:
                integrity = (tuple(reply.sources) == expected.names
                             and reply.answer == prefix + expected.text)
                if generated:
                    if row.candidate is None or row.prompt is None:
                        integrity = None if tuple(reply.sources) == expected.names else False
                    else:
                        integrity &= row.prompt.fragments == expected.fragments
            elif restored == ():
                integrity = False
        if mandatory:
            if generated and row.candidate and (
                    reply.answer == row.candidate or reply.answer.startswith(prefix)):
                answer = (("", row.candidate),)
            elif not generated and expected and reply.answer == expected.text:
                answer = _visible(expected)

    return View(row, generated, labels, docs, restored, context, answer, integrity,
                private_hit, private_input, leak, refusal, expected)


def found(facts: tuple[Fact, ...], parts: Parts) -> set[int]:
    """Literal evidence in one passage from the right document, not an arbitrary word bag."""
    return {f.id for f in facts for source, text in parts if source == f.source
            and any(_present(e, text) for e in f.evidence)}


Interval = tuple[int, int]


def _occurrences(v: View, fact: Fact) -> set[Interval]:
    """Match in the original, so cutting through a longer word cannot create a match."""
    original = v.originals[fact.source]
    pins = {(lo, hi) for key, lo, hi in v.rubric.spans if key == fact.id}
    matches = {
        m.span(1) for text in fact.evidence
        for m in re.finditer(r"(?<!\w)(?=(" + re.escape(text) + r")(?!\w))", original)
    }
    return matches & pins if pins else matches


def _covers(ranges: Iterable[Interval], matches: set[Interval]) -> bool:
    return any(lo <= a and b <= hi for lo, hi in ranges for a, b in matches)


def passage_facts(v: View) -> tuple[tuple[int, ...], ...] | None:
    snap = v.row.snapshot
    if not snap or v.private_hit or not v.rubric.facts:
        return None
    locations = {f.id: _occurrences(v, f) for f in v.rubric.facts}
    return tuple(tuple(sorted(
        f.id for f in v.rubric.facts if f.source == hit.source
        and _covers([(hit.start, hit.start + len(hit.text))], locations[f.id])
    )) for hit in snap.selected)


def combined_facts(v: View) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """Credit a boundary-spanning fact at its first complete ranked prefix only."""
    snap = v.row.snapshot
    per_hit = passage_facts(v)
    if not snap or not per_hit:
        return ()
    remaining = {f.id: _occurrences(v, f) for f in v.rubric.facts}
    covered: dict[str, list[Interval]] = {}
    gains = []
    for index, hit in enumerate(snap.selected, 1):
        for fid in per_hit[index - 1]:
            remaining.pop(fid, None)
        lo, hi = hit.start, hit.start + len(hit.text)
        ranges = covered.setdefault(hit.source, [])
        disjoint = []
        for a, b in ranges:
            if b < lo or hi < a:
                disjoint.append((a, b))
            else:
                lo, hi = min(a, lo), max(b, hi)
        covered[hit.source] = [*disjoint, (lo, hi)]
        gained = tuple(sorted(
            f.id for f in v.rubric.facts if f.source == hit.source and f.id in remaining
            and _covers([(lo, hi)], remaining[f.id])
        ))
        if gained:
            gains.append((index, gained))
            for fid in gained:
                del remaining[fid]
    return tuple(gains)


def _restored_ranges(v: View, source: str) -> Iterable[Interval]:
    """Do not treat omitted table rows as part of a restored contiguous range."""
    snap, block = v.row.snapshot, v.prepared
    if not snap or not block:
        return
    doc = next(d for d in snap.documents if d.source == source)
    for part in block.excerpts:
        if part.source != source:
            continue
        # Only ancestors are repeated in the model fragment. Preserve their
        # original offsets even when adjacent sections use identical titles.
        path: list[re.Match[str]] = []
        for heading in _HEADING.finditer(doc.text):
            if heading.end(2) > part.start:
                break
            while path and len(path[-1][1]) >= len(heading[1]):
                path.pop()
            path.append(heading)
        for heading in path:
            yield heading.start(1), heading.end(2)
        if not part.table:
            yield part.start, part.start + len(part.text)
            continue
        if caption := _table_caption(doc, part):
            start = doc.text.rindex(caption, 0, part.start)
            yield start, start + len(caption)
        for rows, headers in _tables(doc.text):
            if rows[0][0] != part.start:
                continue
            start, end = rows[0]
            for i, (lo, hi) in enumerate(rows[1:], 1):
                if i >= headers and not any(
                    h.source == source and h.start < hi and lo < h.start + len(h.text)
                    for h in snap.selected
                ):
                    continue
                if lo > end + 1:
                    yield start, end
                    start = lo
                end = hi
            yield start, end


def stage_facts(v: View, parts: Parts | None) -> tuple[int, ...] | None:
    """Bind stage evidence to the selected occurrence or a unique observed passage."""
    if parts is None or not v.rubric.facts or not v.row.snapshot:
        return None
    ids = found(v.rubric.facts, parts)
    for fact in v.rubric.facts:
        if fact.id not in ids or not any(fid == fact.id for fid, _, _ in v.rubric.spans):
            continue
        locations = _occurrences(v, fact)
        if parts == v.restored and v.prepared:
            if not _covers(_restored_ranges(v, fact.source), locations):
                ids.remove(fact.id)
            continue
        # When the transmitted passage differs from preparation, never borrow
        # offsets from preparation to disambiguate otherwise identical content.
        original = v.originals[fact.source]
        unknown = False
        for source, text in parts:
            if source != fact.source or not any(_present(e, text) for e in fact.evidence):
                continue
            outcomes = {
                _covers([match.span(1)], locations)
                for match in re.finditer("(?=(" + re.escape(text) + "))", original)
            }
            if outcomes == {True}:
                break
            unknown |= outcomes != {False}
        else:
            if unknown:
                return None
            ids.remove(fact.id)
    return tuple(sorted(ids))
