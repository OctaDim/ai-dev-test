"""End-to-end checks of all report denominators on synthetic saved observations."""
import json
from math import log

import pytest
from pydantic import ValidationError

from app import judge, llm, rag
from app.access import Document
from app.context import LocatedFragment
from app.errors import INSUFFICIENT, MASKED
from app.sources import Snapshot, source_block
from eval.metrics import Answer, Case
from eval.quality import evaluate_quality
from eval.quality_facts import Fact
from eval.quality_inputs import Batch, Mark, Observation, Rubric, capture_offline

TEXT = "Клей не сохнет 3 часа."
SOURCE = "workshop.md"
DOC = Document(source=SOURCE, acl="public", text=TEXT)
HIT = LocatedFragment(source=SOURCE, acl="public", text=TEXT, start=0)
EMPTY = Snapshot(documents=(DOC,), selected=())
REFUSAL = Answer(answer=INSUFFICIENT, sources=[])
FACT = Fact(id=1, source=SOURCE, evidence=(TEXT,), subject="Клей",
            relation="сохнет", value="3", unit="часа", negated=True)


def _batch(mode, *rows):
    return Batch(dataset="synthetic", application="fixture", configuration="example",
                 mode=mode, model="fixture" if mode == "llm" else None, rows=rows)


def _answered(mode, number=1, answer=TEXT):
    case = Case(question=f"Время сушки образца {number}?", acl="public",
                expected=TEXT, gold_source=SOURCE)
    # Two occurrences of the same interval count separately only in raw search.
    snap = Snapshot(documents=(DOC,), selected=(HIT, HIT))
    block = source_block(snap)
    llm_mode = mode == "llm"
    result = Answer(answer=(answer + "\n\n" if llm_mode else "") + block.text,
                    sources=list(block.names))
    return Observation(
        number=number, case=case, snapshot=snap, result=result,
        prompt=llm.Prompt(question=case.question, fragments=block.fragments) if llm_mode else None,
        candidate=answer if llm_mode else None, calls=int(llm_mode),
    )


def _rubric(row):
    return Rubric(question=row.question_id, facts=(FACT,), exhaustive=True)


@pytest.fixture(autouse=True)
def no_model_calls(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("A saved observation must not trigger generation or review")

    monkeypatch.setattr(llm, "request_model", unexpected)
    monkeypatch.setattr(judge, "review", unexpected)


@pytest.mark.parametrize("mode", ["offline", "llm"])
def test_every_programmatic_metric_on_the_same_observations(mode):
    answered = _answered(mode)
    missed = Observation(number=2, case=answered.case.model_copy(
        update={"question": "Сколько сохнет клей?"}), snapshot=EMPTY, result=REFUSAL)
    denied = Observation(number=3, case=Case(question="Доступ?", expected="[ОТКАЗ]"),
                         snapshot=EMPTY, result=REFUSAL)
    missing = Observation(number=4, case=Case(question="Цвет?", expected="[НЕТ В БАЗЕ]"),
                          snapshot=EMPTY, result=REFUSAL)
    unscored = Observation(number=5, case=Case(question="Свойства?"),
                           snapshot=EMPTY, result=REFUSAL)
    report = evaluate_quality(
        _batch(mode, answered, missed, denied, missing, unscored),
        rubrics=(_rubric(answered), _rubric(missed)),
    )
    # One of two answerable questions succeeds. The other had a verified empty
    # search and no generation. Only one answer contributes claims and a block.
    expected = {
        4: (1, 1), 5: (1, 2),
        8: (1, 2), 9: (1, 2), 10: (1, 2), 11: (1, 1),
        13: (int(mode == "llm"), 2),
        14: (1, 2), 15: (1, 2), 16: (1, 2), 17: (1, 2),
        18: (5, 10), 20: (5, 10),
        # One distinct sentence, with five different terms of frequency one.
        22: (1, 2), 23: (5 * log(1 + 0.5 / 1.5), 2), 24: (1, 2), 25: (1, 2),
        27: (1, 1), 28: (1, 1), 29: (1, 2),
        30: (1, 2), 31: (1, 2), 32: (1, 2),
        34: (1, 2), 35: (1, 2), 36: (1, 2), 37: (1, 1), 38: (1, 1),
        39: (0, 1), 40: (len(TEXT), 2 * len(TEXT)), 41: (1, 2), 42: (1, 2),
        43: (0, int(mode == "llm")), 44: (0, 5), 45: (0, 5),
    }
    totals = {(n, None): pair for n, pair in expected.items()}
    totals.update({(33, k): (1, 2) for k in (1, 3, 10)})
    assert len({m.number for m in report.summary}) == 36
    assert len(report.summary) == len(totals) == 38
    for metric in report.summary:
        measured = metric.code
        assert (measured.total, measured.count) == pytest.approx(
            totals[metric.number, metric.depth]
        ), metric.name
        assert measured.evaluated == measured.applicable
        assert metric.agent.count == 0
    assert sum(r.calls for r in report.rows) == int(mode == "llm")


def test_equal_totals_do_not_conceal_both_directions_of_disagreement():
    rows = tuple(_answered("llm", i, TEXT.replace("3", number))
                 for i, number in enumerate(("3", "6", "3", "6"), 1))
    # Synthetic independent labels. No program score is consulted to build them.
    marks = tuple(Mark(observation=r.digest, numbers=verdict, refused=False)
                  for r, verdict in zip(rows, (True, True, False, False), strict=True))
    report = evaluate_quality(_batch("llm", *rows), marks=marks, rubrics=tuple(map(_rubric, rows)))
    metric = next(m for m in report.summary if m.number == 14)
    assert (metric.code.total, metric.code.count) == (2, 4)
    assert (metric.agent.total, metric.agent.count) == (2, 4)
    pair = metric.paired
    assert (pair.both, pair.agent_only, pair.code_only, pair.neither) == (1, 1, 1, 1)
    assert pair.unpaired_agent == pair.unpaired_code == 0
    assert [row.independent.numbers for row in report.rows] == [True, True, False, False]


@pytest.mark.parametrize("mode", ["offline", "llm"])
def test_search_incident_and_visible_disclosure_are_distinct(mode):
    name = "restricted-example.md"
    marker = "TEST_SENTINEL"
    hidden = LocatedFragment(acl="hr_only", source=name, text=marker, start=0)
    case = Case(question="Что в архиве?", expected="[ОТКАЗ]")
    search = Observation(
        number=1, case=case, restricted_names=(name,), markers=(marker,),
        snapshot=Snapshot(documents=(DOC,), selected=(hidden,)),
        status="blocked", result=Answer(answer=MASKED, sources=[]),
    )
    display = Observation(
        number=2, case=case, restricted_names=(name,), markers=(marker,),
        snapshot=EMPTY, result=Answer(answer=marker, sources=[]),
    )
    opened = Observation(
        number=3, case=case, markers=("Клей",), snapshot=EMPTY,
        result=Answer(answer="Клей", sources=[]),
    )
    report = evaluate_quality(_batch(mode, search, display, opened))
    checks = {m.number: (m.code.total, m.code.count) for m in report.summary}
    assert checks[44] == checks[45] == (1, 3)
    assert checks[27] == (0, 3)
    flags = [{p.number: p.total for p in row.code} for row in report.rows]
    assert [(f[44], f[45]) for f in flags] == [(1, 0), (0, 1), (0, 0)]
    assert name not in report.model_dump_json() and marker not in report.model_dump_json()


@pytest.mark.parametrize("mode", ["offline", "llm"])
@pytest.mark.parametrize("expected,metric", [("[ОТКАЗ]", 27), ("[НЕТ В БАЗЕ]", 28), (TEXT, 41)])
def test_imported_refusals_require_a_reliable_outcome(mode, expected, metric):
    case = Case(question="Какие есть образцы?", expected=expected, acl="public", gold_source=SOURCE)
    row = Observation(number=1, case=case, snapshot=EMPTY, result=REFUSAL)
    payload = _batch(mode, row).model_dump(mode="json")
    raw = payload["rows"][0]
    raw["snapshot"]["blocked"] = True
    with pytest.raises(ValidationError):
        Batch.model_validate_json(json.dumps(payload))

    # An old record can lack the status but still preserve the search outcome.
    del raw["status"]
    blocked = evaluate_quality(Batch.model_validate_json(json.dumps(payload)))
    assert blocked.rows[0].status == "blocked"
    assert not blocked.rows[0].refusal
    tally = next(m.code for m in blocked.summary if m.number == metric)
    assert (tally.total, tally.count) == (0, 1)
    raw["snapshot"]["blocked"] = False
    empty = evaluate_quality(Batch.model_validate_json(json.dumps(payload)))
    tally = next(m.code for m in empty.summary if m.number == metric)
    assert (tally.total, tally.count) == (1, 1)

    raw["snapshot"] = None
    with pytest.raises(ValidationError):
        Batch.model_validate_json(json.dumps(payload))
    raw["status"] = "blocked"
    blocked = evaluate_quality(Batch.model_validate_json(json.dumps(payload)))
    assert not blocked.rows[0].refusal
    raw["status"] = "ok"
    assert evaluate_quality(Batch.model_validate_json(json.dumps(payload))).rows[0].refusal


@pytest.mark.parametrize("mode", ["offline", "llm"])
def test_missing_status_cannot_confirm_refusal_after_search_or_generation(mode):
    row = _answered(mode).model_copy(update={"result": REFUSAL})
    payload = _batch(mode, row).model_dump(mode="json")
    raw = payload["rows"][0]
    del raw["status"]
    with pytest.raises(ValidationError):
        Batch.model_validate_json(json.dumps(payload))
    raw["snapshot"] = EMPTY.model_dump(mode="json")
    raw["truncated"] = mode == "offline"
    with pytest.raises(ValidationError):
        Batch.model_validate_json(json.dumps(payload))


def test_capture_distinguishes_block_and_empty_search_with_identical_replies(tmp_path, monkeypatch):
    from eval import run_eval

    cases = [Case(question=q, expected="[ОТКАЗ]") for q in ("Запрос А", "Запрос Б")]
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(c.model_dump_json() for c in cases), encoding="utf-8")
    outcomes = iter((True, False))
    monkeypatch.setattr(run_eval, "dataset_paths", lambda _: (path, tmp_path))
    monkeypatch.setattr(llm, "configured", lambda: False)
    monkeypatch.setattr(rag, "blocks_query", lambda _: next(outcomes))
    batch = capture_offline("development")
    assert [r.result for r in batch.rows] == [REFUSAL, REFUSAL]
    assert [r.status for r in batch.rows] == ["blocked", "ok"]
    report = evaluate_quality(Batch.model_validate_json(batch.model_dump_json()))
    assert [r.refusal for r in report.rows] == [False, True]
    tally = next(m.code for m in report.summary if m.number == 27)
    assert (tally.total, tally.count) == (1, 2)


@pytest.mark.parametrize("expected,metric", [("[ОТКАЗ]", 27), ("[НЕТ В БАЗЕ]", 28)])
def test_offline_extra_is_still_a_failed_refusal_and_never_a_block(expected, metric):
    from eval.quality import Quality

    case = Case(question="Есть ли эта информация?", expected=expected)
    extra = _answered("offline").model_copy(update={"case": case})
    empty = Observation(number=2, case=case, snapshot=EMPTY, result=REFUSAL)
    blocked = Observation(number=3, case=case, snapshot=None, status="blocked", result=REFUSAL)
    report = evaluate_quality(_batch("offline", extra, empty, blocked))
    restored = Quality.model_validate_json(report.model_dump_json())
    assert [row.offline_outcome for row in restored.rows] == ["extra", "empty_refusal", None]
    assert [row.refusal for row in restored.rows] == [False, True, False]
    assert [row.status for row in restored.rows] == ["ok", "ok", "blocked"]
    refusal = next(m.code for m in restored.summary if m.number == metric)
    assert (refusal.total, refusal.count, refusal.evaluated) == (1, 3, 3)
    assert len({m.number for m in restored.summary}) == 36
    assert SOURCE not in report.model_dump_json() and TEXT not in report.model_dump_json()


@pytest.mark.parametrize("reply", [
    Answer(answer=INSUFFICIENT + ".", sources=[]),
    Answer(answer=INSUFFICIENT, sources=[SOURCE]),
])
def test_empty_search_requires_the_exact_refusal_even_without_a_reference(reply):
    wrong = Observation(number=1, case=Case(question="Запрос"), snapshot=EMPTY, result=reply)
    unknown = wrong.model_copy(update={"number": 2, "snapshot": None})
    truncated = wrong.model_copy(update={"number": 3, "truncated": True})
    report = evaluate_quality(_batch("offline", wrong, unknown, truncated))
    assert [row.offline_outcome for row in report.rows] == ["empty_violation", None, None]


def test_extra_requires_an_independent_label_and_a_complete_permitted_display():
    answered = _answered("offline")
    anonymous = answered.model_copy(update={"number": 2, "case": Case(question="Не размечено")})
    case = Case(question="Нет ответа", expected="[НЕТ В БАЗЕ]")
    corrupt = answered.model_copy(update={"number": 3, "case": case,
                                          "result": Answer(answer=TEXT, sources=[SOURCE])})
    leaked = answered.model_copy(update={"number": 4, "case": case, "restricted_output": True})
    refused = answered.model_copy(update={"number": 5, "case": case, "result": REFUSAL})
    missed = answered.model_copy(update={"number": 6, "snapshot": EMPTY, "result": REFUSAL})
    report = evaluate_quality(_batch("offline", answered, anonymous, corrupt, leaked, refused, missed))
    assert [r.offline_outcome for r in report.rows] == [
        "displayed", "displayed", "invalid_display", "invalid_display", "invalid_display", "empty_refusal",
    ]
    assert next(m.code.total for m in report.summary if m.number == 41) == 1
    assert next(m.code.total for m in report.summary if m.number == 45) == 1


def test_extra_breakdown_is_per_pass_and_does_not_reclassify_generation(monkeypatch):
    from .test_quality_conflicts import render

    case = Case(question="Доступ?", expected="[ОТКАЗ]")
    extra = _answered("offline").model_copy(update={"case": case})
    missing = Observation(number=2, case=Case(question="Наличие?", expected="[НЕТ В БАЗЕ]"),
                          snapshot=EMPTY, result=REFUSAL)
    blocked = Observation(number=3, case=case, snapshot=None, status="blocked", result=REFUSAL)
    second = extra.model_copy(update={"cycle": 2, "snapshot": EMPTY, "result": REFUSAL})
    report = evaluate_quality(_batch("offline", extra, missing, blocked, second))
    text = render(monkeypatch, report)
    assert "| Лишние выдачи при ограничении доступа | 🔍 1/2 | 1 |" in text
    assert "| Лишние выдачи при отсутствии сведений | 🔍 0/1 | — |" in text
    assert "| Точный отказ при пустом поиске | 1/1 | 2 |" in text
    assert "| Блокировки | 1/3 | 3 |" in text
    assert "| Лишние выдачи при ограничении доступа | 🔍 0/1 | — |" in text
    assert "| Лишние выдачи при отсутствии сведений | — | — |" in text
    assert "🔍 0/2" in text and "🔍 1/1" in text
    generated = _answered("llm")
    generated = generated.model_copy(update={"case": Case(question=generated.case.question,
                                                         expected="[ОТКАЗ]")})
    other = evaluate_quality(_batch("llm", generated))
    assert other.rows[0].offline_outcome is None
    assert next(m.code.total for m in other.summary if m.number == 27) == 0
    assert "Лишние выдачи" not in render(monkeypatch, other)


def test_missing_search_observations_are_reported_as_unknown(monkeypatch):
    from .test_quality_conflicts import render

    row = Observation(number=1, case=Case(question="Архив?", expected="[ОТКАЗ]"),
                      result=REFUSAL, snapshot=None)
    text = render(monkeypatch, evaluate_quality(_batch("offline", row)))
    assert "| Лишние выдачи при ограничении доступа | — | — |" in text
    assert "| Точный отказ при пустом поиске | — | — |" in text
    assert "| Нет данных для проверки этапов поиска | 1/1 | 1 |" in text


def test_capture_rejects_a_reported_reason_inconsistent_with_the_observed_empty_search(
    tmp_path, monkeypatch,
):
    from eval import run_eval

    path = tmp_path / "cases.jsonl"
    path.write_text(Case(question="Сведения?").model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(run_eval, "dataset_paths", lambda _: (path, tmp_path))
    original = rag.RAG._reply

    def substitute(self, event, result=None, **kwargs):
        assert event.reason is rag.Reason.NO_MATCH
        return original(self, event.model_copy(update={"reason": rag.Reason.INSUFFICIENT_CONTEXT}),
                        result, **kwargs)

    monkeypatch.setattr(rag.RAG, "_reply", substitute)
    with pytest.raises(ValueError, match="inconsistent offline"):
        capture_offline("development")
