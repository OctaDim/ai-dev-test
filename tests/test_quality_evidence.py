"""Evidence binds to offsets in one version, not just to matching text."""
import pytest

from app.access import Document
from app.context import LocatedFragment
from app.sources import Snapshot, source_block
from eval import quality_evidence as evidence
from eval.metrics import Answer, Case
from eval.quality_facts import Fact
from eval.quality_inputs import Observation, Rubric


def sample(text, spans, needle, *, pins=(), **kwargs):
    doc = Document(source="hall.md", acl="public", text=text)
    selected = tuple(LocatedFragment(source=doc.source, acl=doc.acl, text=text[a:b], start=a)
                     for a, b in spans)
    snap = Snapshot(documents=(doc,), selected=selected)
    block = source_block(snap)
    if kwargs.pop("capture", False):
        kwargs["prepared"] = block
    row = Observation(
        number=1, case=Case(question="Что?", expected=needle, gold_source=doc.source, acl="public"),
        result=Answer(answer=block.text, sources=list(block.names)), snapshot=snap, **kwargs,
    )
    rubric = Rubric(question=row.question_id,
                    facts=(Fact(id=1, source=doc.source, evidence=(needle,)),),
                    spans=tuple((1, start, start + len(needle)) for start in pins))
    return row, rubric


@pytest.mark.parametrize("spans", [((3, 8), (0, 3)), ((0, 5), (3, 8))])
def test_combination_is_a_prefix_gain_not_a_self_contained_hit(spans):
    row, labels = sample("Свет 123.", (*spans, (0, 8)), "Свет 123")
    v = evidence.view(row, False, labels)
    assert evidence.passage_facts(v) == ((), (), (1,))
    assert evidence.combined_facts(v) == ((2, (1,)),)


def test_gap_is_never_filled_until_its_rank_arrives():
    row, labels = sample("Свет 123.", ((5, 8), (0, 4), (4, 5)), "Свет 123", pins=(0,))
    assert evidence.combined_facts(evidence.view(row, False, labels)) == ((3, (1,)),)


def test_fragment_boundary_does_not_turn_part_of_a_number_into_evidence():
    row, labels = sample("17 дней. 7 дней.", ((1, 7),), "7 дней")
    assert evidence.passage_facts(evidence.view(row, False, labels)) == ((),)


@pytest.mark.parametrize("pins,expected", [((0,), ()), ((0, 7), (1,))])
def test_occurrences_are_alternatives_at_raw_and_restored_stages(pins, expected):
    row, labels = sample("Свет.\n\nСвет.", ((7, 12),), "Свет.", pins=pins)
    v = evidence.view(row, False, labels)
    assert evidence.passage_facts(v) == (expected,)
    assert evidence.stage_facts(v, v.restored) == expected


def test_ambiguous_unanchored_transmission_is_not_a_hit_or_a_miss():
    text = "Свет. Отдел А.\n\nСвет. Отдел Б."
    row, labels = sample(text, ((0, 14),), "Свет.", pins=(0,))
    v = evidence.view(row, False, labels)
    assert evidence.stage_facts(v, (("hall.md", "Свет."),)) is None
    assert evidence.stage_facts(v, (("hall.md", "Свет. Отдел Б."),)) == ()
    assert evidence.stage_facts(v, (("hall.md", "Свет. Отдел А."),)) == (1,)


def test_archival_gaps_do_not_trigger_reconstruction(monkeypatch):
    row, labels = sample("Свет.", ((0, 4),), "Свет.", restoration="unknown")
    monkeypatch.setattr(evidence, "source_block", lambda _: pytest.fail("new reconstruction"))
    v = evidence.view(row, False, labels)
    assert v.restored is v.context is v.integrity is None
    assert evidence.stage_facts(v, v.restored) is None
    assert evidence.passage_facts(v) == ((),)


def test_archival_prepared_evidence_binds_to_original():
    row, labels = sample("Свет.", ((0, 4),), "Свет.", restoration="unknown", capture=True)
    v = evidence.view(row, False, labels)
    assert v.integrity and evidence.stage_facts(v, v.restored) == (1,)


def test_pinned_heading_present_only_after_restoration():
    text = "# Сад\n\nУход продолжен."
    start = text.index("Уход")
    row, labels = sample(text, ((start, len(text)),), "Сад", pins=(2,))
    v = evidence.view(row, False, labels)
    assert evidence.passage_facts(v) == ((),)
    assert evidence.stage_facts(v, v.restored) == (1,)


@pytest.mark.parametrize("needle, expected", [("7", ()), ("Коды", (1,))])
def test_pinned_table_caption_and_omitted_duplicate_row(needle, expected):
    line = "| Шар | 7 |"
    text = "Таблица Коды\n| Имя | Дней |\n| --- | --- |\n" + line + "\n| Куб | 8 |\n" + line
    row, labels = sample(text, ((text.rindex(line), len(text)),), needle, pins=(text.index(needle),))
    v = evidence.view(row, False, labels)
    assert evidence.stage_facts(v, v.restored) == expected


def test_contiguous_table_rows_support_a_single_pinned_quote():
    rows = "| Шар | 7 |\n| Куб | 8 |"
    text = "| Имя | Дней |\n| --- | --- |\n" + rows
    row, labels = sample(text, ((text.index(rows), len(text)),), rows, pins=(text.index(rows),))
    v = evidence.view(row, False, labels)
    assert evidence.stage_facts(v, v.restored) == (1,)


@pytest.mark.parametrize("heading_only", [False, True])
def test_offline_evidence_keeps_a_repeated_heading_once_and_never_borrows_an_excerpt(heading_only):
    heading = "## Залы"
    early = "Зал открыт."
    late = "Перерыв отменён."
    text = f"# Центр\n\n{heading}\n\n{early}\n\n{late}"
    first = Document(source="one.md", acl="public", text=text)
    second = Document(source="two.md", acl="public", text=f"{heading}\n\n{early}")

    def hit(doc, body):
        return LocatedFragment(source=doc.source, acl=doc.acl, text=body, start=doc.text.index(body))

    snap = Snapshot(documents=(first, second), selected=(
        hit(first, late), hit(first, heading if heading_only else second.text), hit(second, second.text),
    ))
    block = source_block(snap)
    row = Observation(
        number=1, case=Case(question="Что с перерывом?", expected=late,
                            gold_source=first.source, acl="public"),
        snapshot=snap, prepared=block, result=Answer(answer=block.text, sources=list(block.names)),
    )
    expected = [(first.source, "Центр"), (first.source, heading), (first.source, late)]
    if not heading_only:
        expected.append((first.source, early))
    expected.append((second.source, second.text))
    v = evidence.view(row, False, None)
    assert v.integrity and v.answer == tuple(expected)
    # A matching quotation in another document cannot satisfy a fact in the first.
    cross = Fact(id=1, source=first.source, evidence=(second.text,))
    assert not evidence.found((cross,), v.answer)


@pytest.mark.parametrize("title,visible", [("# hall.md", ()), ("#   Павильон", ("Павильон",))])
def test_visible_title_excludes_filename_and_layout(title, visible):
    text = title + "\n\nОткрыто ежедневно."
    row, labels = sample(text, ((0, len(text)),), "ежедневно", capture=True)
    v = evidence.view(row, False, labels)
    assert v.integrity and v.answer == tuple(("hall.md", s) for s in (*visible, "Открыто ежедневно."))
