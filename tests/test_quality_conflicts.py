"""Report source disagreements separately from contradictions in the answer."""
from hashlib import sha256

import pytest
from pydantic import ValidationError

from app.access import Document
from app.context import LocatedFragment
from app.llm import Prompt
from app.sources import Snapshot, source_block
from eval import quality_markdown
from eval.metrics import Answer
from eval.quality import Quality, evaluate_quality
from eval.quality_facts import Fact, analyze
from eval.quality_inputs import Mark
from eval.quality_report import markdown
from .test_quality import FILE, FIRST, SECOND, batch, example, ratio


BASE = "Выдача карт начинается в 12:00."
CHANGE = BASE.replace("12:00", "13:00")
OTHER = "Офис закрывается в 19:00."
FACT = Fact(id=7, source="rule.md", evidence=(BASE,))


def assess(reply, texts, *, generated=True):
    context = tuple(("rule.md" if s == BASE else "memo.md", s) for s in texts)
    return analyze((FACT,), context, (("" if generated else "rule.md", reply),),
                   {"rule.md": BASE}, generated=generated)


def render(monkeypatch, report):
    body = "\n".join("{{" + key + "}}" for key in quality_markdown.NOTES)
    monkeypatch.setattr(quality_markdown, "_BLOCK_SHA256", sha256(body.encode()).hexdigest())
    column = "llm" if report.mode == "llm" else "offline"
    return markdown("<!-- report:start -->" + body + "<!-- report:end -->", {column: report})


@pytest.mark.parametrize("reply", (BASE, CHANGE))
@pytest.mark.parametrize("context", ((BASE, CHANGE, CHANGE), (CHANGE, BASE)))
def test_either_side_of_unresolved_conflict_is_inconclusive(reply, context):
    result = assess(reply, context)
    assert result.sufficient is False
    assert result.claims == ("unknown",)
    assert result.claim_conflicts == ()
    assert [(c.item, c.cause) for c in result.source_conflicts] == [(7, "value")]


def test_one_discrepancy_with_the_reference_is_not_a_conflict_between_sources():
    result = assess(CHANGE, (CHANGE,))
    assert result.claims == ("supported",)
    assert result.sufficient is False
    assert not result.source_conflicts
    assert result.claim_conflicts == ()


@pytest.mark.parametrize("generated", [True, False])
@pytest.mark.parametrize("reply,reason", [
    (CHANGE, "value"),
    (BASE.replace("начинается", "не начинается"), "negation"),
])
def test_contradiction_of_an_unambiguous_source(generated, reply, reason):
    result = assess(reply, (BASE,), generated=generated)
    assert result.claims == ("contradicted",)
    assert [(c.item, c.cause) for c in result.claim_conflicts] == [(1, reason)]
    assert result.source_conflicts == ()


def test_source_and_answer_can_be_wrong_about_independent_facts():
    second = Fact(id=2, source=FACT.source, evidence=(OTHER,))
    result = analyze((FACT, second), ((FACT.source, BASE + " " + OTHER), ("b.md", CHANGE)),
                     (("", BASE + " " + OTHER.replace("19:00", "21:00")),), {}, generated=True)
    assert result.claims == ("unknown", "contradicted")
    assert [c.item for c in result.claim_conflicts] == [2]
    assert [c.item for c in result.source_conflicts] == [7]


def test_replayed_report_separates_reasons_passes_and_methods(monkeypatch):
    first = example(generated=True, candidate=FIRST.replace("7", "5"))
    second = example(generated=True, cycle=2)
    report = evaluate_quality(batch(first, second))
    text = render(monkeypatch, Quality.model_validate_json(report.model_dump_json()))
    assert "Противоречия ответа источнику (№4)" in text
    assert "Конфликты источников (№36)" in text
    assert "вопрос 1, утверждение 1 — другое значение" in text
    assert "Оценщик | 1 | 1/1" in text and "Оценщик | 0 | 1/1" in text
    assert "Codex | —" in text
    assert FILE not in text and FIRST not in text
    assert len({m.number for m in report.summary}) == 36
    assert ratio(report, 4) == (1, 2)


@pytest.mark.parametrize("generated", [False, True])
def test_independent_source_conflicts_are_bound_and_never_inferred_from_missing_data(
        generated, monkeypatch):
    row = example(generated=generated)
    info = dict(observation=row.digest, sufficient=False,
                source_conflicts=({"item": 1, "cause": "version"},))
    mark = Mark.model_validate(info)
    report = evaluate_quality(batch(row), marks=(mark,))
    assert ratio(report, 36, "agent") == (0, 1)
    assert ratio(report, 36) == (1, 1)
    text = render(monkeypatch, report)
    assert "вопрос 1, факт 1 — несовместимые версии" in text
    assert "Codex | 1 | 1/1" in text and "Оценщик | 0 | 1/1" in text
    missing = Mark(observation=row.digest, sufficient=False)
    legacy = evaluate_quality(batch(row), marks=(missing,))
    assert "Codex | — | 0/1" in render(monkeypatch, legacy)
    with pytest.raises(ValueError):
        foreign = Mark.model_validate({**info, "source_conflicts": ({"item": 9, "cause": "rule"},)})
        evaluate_quality(batch(row), marks=(foreign,))


def test_agent_reasons_and_old_unexplained_verdicts(monkeypatch):
    row = example(generated=True)
    legacy = Mark(observation=row.digest, claims=("contradicted",))
    old = evaluate_quality(batch(row), marks=(legacy,))
    assert "причина не указана" in render(monkeypatch, old)
    mark = Mark.model_validate({**legacy.model_dump(),
                                "claim_conflicts": ({"item": 1, "cause": "condition"},)})
    new = evaluate_quality(batch(row), marks=(mark,))
    assert new.annotations != old.annotations and new.summary == old.summary
    assert "другое условие" in render(monkeypatch, new)


def test_unsupported_and_unknown_are_not_contradictions(monkeypatch):
    row = example(generated=True, candidate=FIRST + " " + SECOND)
    mark = Mark(observation=row.digest, claims=("unknown", "unsupported"))
    text = render(monkeypatch, evaluate_quality(batch(row), marks=(mark,)))
    assert "Codex | 0 | 1/2<br><small>Без оценки — 1 из 2." in text
    assert "не удалось сверить утверждения с источником.</small>" in text


@pytest.mark.parametrize("bad", [
    {"source_conflicts": ({"item": 1, "cause": "untrusted text"},)},
    {"source_conflicts": ({"item": 0, "cause": "version"},)},
    {"source_conflicts": ({"item": "1", "cause": "rule"},)},
    {"source_conflicts": ({"item": 1},)},
    {"source_conflicts": ({"item": 1, "cause": "rule", "text": FIRST},)},
    {"source_conflicts": ({"item": 1, "cause": "rule"},) * 2},
    {"source_conflicts": ({"item": 1, "cause": "rule"},), "sufficient": True},
    {"claim_conflicts": ({"item": 1, "cause": "value"},), "claims": ("unsupported",)},
    {"claim_conflicts": ({"item": 2, "cause": "rule"},), "claims": ("contradicted",)},
])
def test_invalid_explanation_rejected_before_reporting(bad):
    with pytest.raises(ValidationError):
        Mark.model_validate({"observation": "a" * 64, "sufficient": False, **bad})


def test_wrong_unit_is_distinct_from_a_wrong_quantity():
    rate = "Погрузка стоит 20 рублей."
    fact = Fact(id=1, source=FILE, evidence=(rate,), subject="погрузка",
                relation="стоит", value="20", unit="рублей")
    result = analyze((fact,), ((FILE, rate),), (("", rate.replace("рублей", "евро")),),
                     {}, generated=True)
    assert result.claim_conflicts[0].cause == "unit"


@pytest.mark.parametrize("generated", (False, True))
def test_two_incompatible_documents_reach_the_detailed_report(generated, monkeypatch):
    row = example(generated=generated)
    alternative = FIRST.replace("7", "3")
    doc = Document(acl="public", source="second.md", text=alternative)
    extra = LocatedFragment(acl="public", source=doc.source, text=alternative, start=0)
    snap = Snapshot(documents=(*row.snapshot.documents, doc), selected=(*row.snapshot.selected, extra))
    block = source_block(snap)
    candidate = FIRST + "\n\n" if generated else ""
    result = Answer(answer=candidate + block.text, sources=list(block.names))
    prompt = Prompt(question=row.case.question, fragments=block.fragments) if generated else None
    observed = row.model_copy(update=dict(result=result, snapshot=snap, prompt=prompt))
    report = evaluate_quality(batch(observed))
    text = render(monkeypatch, report)
    assert ratio(report, 36) == (0, 1)
    assert "Конфликты источников (№36) | Оценщик | 1 | 1/1" in text
    assert "вопрос 1, факт 1 — другое значение" in text
    assert "Противоречия ответа источнику (№4) | Оценщик | 1" not in text
    assert doc.source not in text and alternative not in text


def test_lost_prompt_never_implies_verified_absence_of_conflicts(monkeypatch):
    row = example(generated=True).model_copy(update={"prompt": None})
    mark = Mark(observation=row.digest, sufficient=True)
    text = render(monkeypatch, evaluate_quality(batch(row), marks=(mark,)))
    for method in ("Codex", "Оценщик"):
        assert f"Конфликты источников (№36) | {method} | — | 0/1<br><small>Без оценки — 1 из 1." in text


def test_partial_unknown_and_unrelated_conditions_stay_distinct():
    fact = Fact(id=1, source=FILE, evidence=(FIRST,), subject="ремонт", relation="длится",
                conditions=("до мая",), value="7", unit="дней")
    result = analyze((fact,), ((FILE, FIRST), (FILE, SECOND)), (("", FIRST),), {}, generated=True)
    assert result.source_conflicts == () and result.sufficient is True
    unmarked = analyze((), ((FILE, FIRST),), (("", SECOND),), {}, generated=True)
    assert unmarked.source_conflicts is None and unmarked.claim_conflicts == ()
