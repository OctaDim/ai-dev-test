"""Exercise the public report format without sharing any local report or fixture."""

from hashlib import sha256
import re

import pytest


@pytest.fixture
def report(monkeypatch):
    from eval import quality_markdown as md

    # Trust only this in-memory template during these tests. Local .docs files
    # need not exist on a fresh installation.
    rows = ["| № | time | name | method | group | base | offline | llm | dev |"]
    for title, numbers in (
        ("Both methods", md.PAIRED), ("Program", md.METRICS - md.PAIRED),
    ):
        rows.append(f"| * | * | {title} | * | * | * | * | * | * |")
        for n in sorted(numbers):
            rows.append(f"| {n} | time | {md.NAMES[n]} | method | group | a | b | c | d |")
    rows.extend("{{" + name + "}}" for name in md.NOTES)
    text = "\n".join(rows)
    monkeypatch.setattr(md, "_BLOCK_SHA256", sha256(text.encode()).hexdigest())
    template = "<!-- report:start -->\n" + text + "\n<!-- report:end -->\nHidden instructions"
    notes = dict.fromkeys(md.NOTES, "Сводка")
    return md, template, notes


def fields(text, n):
    line, = (s for s in text.splitlines() if s.startswith(f"| {n} |"))
    cols = [col.strip() for col in line.split("|")[1:-1]]
    assert len(cols) == 9
    return cols


def test_one_table_preserves_equal_pairs_and_one_sided_results(report):
    md, template, notes = report
    good = md.Cell(total=10, count=11)
    empty = md.Cell(total=0, count=0)
    offline = md.Column(
        code={4: (good,), 5: (empty,), 27: (md.Cell(total=0, count=2),)},
        agent={4: (good,), 5: (good,)},
    )
    notes["run"] = "Первая | вторая, Hit@1"
    text = md.render(template, {"offline": offline}, notes)
    assert len(re.findall(r"^\| \d+ \|", text, re.M)) == 36
    assert len(md.PAIRED) == 21 and len(md.METRICS - md.PAIRED) == 15
    assert "Hidden instructions" not in text and "{{" not in text
    assert "Первая \\| вторая, Hit@1" in text
    assert fields(text, 4)[3] == "Codex/Оценщик"
    assert fields(text, 4)[5:] == ["—", "**10/11 (Codex)**<br>**10/11 (Оценщик)**", "—", "—"]
    assert fields(text, 5)[3] == "Codex"
    assert fields(text, 5)[6] == "**10/11 (Codex)**"
    assert fields(text, 27)[3] == "Оценщик"
    assert fields(text, 27)[6] == "**🔍 0/2 (Оценщик)**"
    assert fields(text, 43)[3] == "—" and fields(text, 43)[5:] == ["—"] * 4


def test_diagnostic_marks_follow_mode_and_method_not_score(report):
    md, template, notes = report
    zero = md.Cell(total=0, count=2)
    full = md.Cell(total=2, count=2)
    empty = md.Cell(total=0, count=0)
    column = md.Column(
        code={n: (zero,) for n in (27, 28, 41, 44, 45)},
        agent={27: (full,), 28: (empty,)},
        times_ns={27: 1_000_000},
    )
    text = md.render(template, dict.fromkeys(("base", "offline", "llm", "dev"), column), notes)
    paired = "**2/2 (Codex)**<br>**0/2 (Оценщик)**"
    marked = "**🔍 2/2 (Codex)**<br>**🔍 0/2 (Оценщик)**"
    assert fields(text, 27)[5:] == [paired, marked, paired, marked]
    assert "🔍" not in fields(text, 27)[1]
    single = "**0/2 (Оценщик)**"
    assert fields(text, 28)[5:] == [single, "**🔍 0/2 (Оценщик)**", single, "**🔍 0/2 (Оценщик)**"]
    for n in (41, 44, 45):
        assert fields(text, n)[5:] == [single] * 4
    assert "≈" not in text


@pytest.mark.parametrize("mode,expected", [
    ("offline", "**🔍 1/2 (Codex)**"),
    ("llm", "**1/2 (Codex)**"),
    (None, "**1/2 (Codex)**"),
])
def test_baseline_uses_its_recorded_mode_and_keeps_missing_values_unmarked(report, mode, expected):
    md, template, notes = report
    base = md.Column(mode=mode, agent={28: (md.Cell(total=1, count=2),)})
    dev = md.Column(code={27: (md.Cell(total=0, count=0),)})
    text = md.render(template, {"base": base, "dev": dev}, notes)
    assert fields(text, 28)[5:] == [expected, "—", "—", "—"]
    assert fields(text, 27)[5:] == ["—"] * 4


@pytest.mark.parametrize("key,mode", [("dev", "llm"), ("offline", "llm"), ("llm", "offline")])
def test_explicit_mode_cannot_override_report_column(report, key, mode):
    md, template, notes = report
    column = md.Column(mode=mode)
    with pytest.raises(ValueError, match="inconsistent column mode"):
        md.render(template, {key: column}, notes)


def test_offline_baseline_rejects_generator_errors(report):
    md, template, notes = report
    base = md.Column(mode="offline", code={43: (md.Cell(total=0, count=1),)})
    with pytest.raises(ValueError):
        md.render(template, {"base": base}, notes)


def test_integers_percentages_averages_and_times(report):
    md, template, notes = report
    code = {n: (md.Cell(total=12, count=15),) for n in (4, 5, 18, 20, 22, 24, 25)}
    code.update({23: (md.Cell(total=5.125, count=2),), 29: (md.Cell(total=1.5, count=2),)})
    code[33] = tuple(md.Cell(total=k, count=10, depth=k) for k in (10, 3, 1))
    dev = md.Column(code=code, agent={}, times_ns={4: 9000, 5: 32_000_000_000, 22: 1_000_000_000})
    llm = md.Column(code={}, agent={4: code[4]}, agent_times_ns={4: 60_000_000_000})
    text = md.render(template, {"llm": llm, "dev": dev}, notes)
    assert fields(text, 4)[3] == "Codex/Оценщик"
    time = fields(text, 4)[1]
    assert "01:00 (Codex)" in time and "0,009 мс (Оценщик)" in time
    assert time.index("Codex") < time.index("Оценщик")
    assert "00:32 (Оценщик)" in fields(text, 5)[1] and "<br>" not in fields(text, 5)[1]
    assert "00:01" in fields(text, 22)[1]
    for n in (18, 20):
        assert fields(text, n)[8] == "**12/15 (80,00%) (Оценщик)**"
    for n in (22, 24, 25):
        assert fields(text, n)[8] == "**80,00% (Оценщик)**"
    assert fields(text, 23)[8] == "**2,56 (Оценщик)**"
    assert fields(text, 29)[8].startswith("**0,75")
    depth = fields(text, 33)[8]
    assert depth.index("1/10") < depth.index("3/10") < depth.index("10/10")


@pytest.mark.parametrize("number, cell, agent", [
    (44, {"total": 0, "count": 1}, True),
    (26, {"total": 1, "count": 1}, False),
    (4, {"total": 0.5, "count": 1}, False),
    (4, {"total": 2, "count": 1}, False),
    (4, {"total": 1_000_000_001, "count": 1_000_000_000}, False),
    (33, {"total": 0, "count": 1}, False),
    (29, {"total": float("nan"), "count": 1}, False),
    (20, {"total": 1, "count": 1, "depth": 1}, False),
    (23, {"total": 1, "count": 0}, False),
    (13, {"total": 1, "count": "1"}, False),
])
def test_inconsistent_inputs_are_rejected(report, number, cell, agent):
    md, _, _ = report
    with pytest.raises(ValueError):
        values = {number: (md.Cell(**cell),)}
        md.Column(code={} if agent else values, agent=values if agent else {})


def test_revalidate_nested_values_and_check_mode(report):
    md, template, notes = report
    item = md.Cell(total=0, count=1)
    column = md.Column(code={43: (item,)}, agent={})
    with pytest.raises(ValueError):
        md.render(template, {"offline": column}, notes)
    column.code[43] = (item, item)
    with pytest.raises(ValueError):
        md.render(template, {"llm": column}, notes)


@pytest.mark.parametrize("text", [
    "{{run}}", "new\nrow", "hidden.md", "token=TEST_MARK", "name@example.invalid", "",
])
def test_unsafe_notes_are_not_emitted(report, text):
    md, template, notes = report
    notes["agent_method"] = text
    with pytest.raises(ValueError) as caught:
        md.render(template, {"base": md.Column(code={}, agent={})}, notes)
    assert "TEST_MARK" not in str(caught.value)


def test_reject_changed_template_and_incomplete_report(report):
    md, template, notes = report
    columns = {"llm": md.Column(code={}, agent={})}
    with pytest.raises(ValueError):
        md.render(template.replace("Both methods", "Changed"), columns, notes)
    with pytest.raises(ValueError):
        md.render(template + "<!-- report:start -->", columns, notes)
    notes.pop("run")
    with pytest.raises(ValueError):
        md.render(template, columns, notes)
