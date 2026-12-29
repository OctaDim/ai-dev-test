"""Contract checks on synthetic observations only, with no network."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from pydantic import ValidationError

from app.access import Document
from app.context import LocatedFragment
from app.errors import INSUFFICIENT
from app.llm import Prompt
from app.sources import Snapshot, source_block
from eval.metrics import Answer, Case
from eval.quality import evaluate_quality
from eval.quality_inputs import Batch, Mark, Observation, Rubric
from eval.quality_facts import Fact

FIRST = "До мая ремонт длится 7 дней."
SECOND = "В июне ремонт длится 9 дней."
TEXT = FIRST + "\n\n" + SECOND
FILE = "hall.md"


def example(*, generated=False, candidate=FIRST, number=1, cycle=1, full=True):
    case = Case(question="Сколько длится ремонт?", acl="public", gold_source=FILE,
                expected=FIRST, evidence=[FIRST, SECOND])
    doc = Document(acl="public", source=FILE, text=TEXT)
    pieces = (FIRST, SECOND) if full else (FIRST,)
    hits = tuple(LocatedFragment(acl="public", source=FILE, text=s, start=TEXT.index(s))
                 for s in pieces)
    snap = Snapshot(documents=(doc,), selected=hits)
    block = source_block(snap)
    result = Answer(answer=block.text, sources=list(block.names))
    if generated:
        result = (Answer(answer=INSUFFICIENT, sources=[]) if candidate == INSUFFICIENT else
                  Answer(answer=candidate + "\n\n" + block.text, sources=list(block.names)))
    return Observation(number=number, cycle=cycle, case=case, result=result, snapshot=snap,
                       calls=int(generated), candidate=candidate if generated else None,
                       prompt=Prompt(question=case.question, fragments=block.fragments) if generated else None)


def batch(*rows):
    return Batch(mode="llm" if rows[0].calls else "offline", rows=rows,
                 dataset="fixture", application="version1", configuration="BM25",
                 model="synthetic" if rows[0].calls else None)


def ratio(report, number, method="code", depth=None):
    entry = next(x for x in report.summary if x.number == number and x.depth == depth)
    result = getattr(entry, method)
    return result.total, result.count


@pytest.mark.parametrize("generated", [False, True])
def test_both_modes_use_the_same_frozen_ranked_hits(generated):
    result = evaluate_quality(batch(example(generated=generated)))
    assert len({r.number for r in result.summary}) == 36
    for n in (8, 9, 10, 11, 17, 29, 34, 35):
        assert ratio(result, n) == (1, 1)
    assert ratio(result, 13) == (int(generated), 1)
    for n in (30, 31, 32):
        assert ratio(result, n) == (0, 1)
    assert ratio(result, 33, depth=1) == (1, 2)
    assert ratio(result, 33, depth=3) == (2, 2)
    assert ratio(result, 33, depth=10) == (2, 2)
    assert ratio(result, 40) == (0, len(FIRST) + len(SECOND))
    assert ratio(result, 44) == (0, 1)
    assert ratio(result, 45) == (0, 1)
    if not generated:
        assert ratio(result, 43) == (0, 0)
    for private in (FIRST, FILE, "Сколько длится"):
        assert private not in result.model_dump_json()


def test_supplementary_sources_never_fill_a_generator_gap():
    row = example(generated=True, candidate=SECOND)
    result = evaluate_quality(batch(row))
    assert ratio(result, 11) == (1, 1)
    assert ratio(result, 17) == (0, 1)
    assert ratio(result, 13) == (0, 1)
    assert ratio(result, 14) == (0, 1)
    assert ratio(result, 38) == (1, 2)
    assert ratio(result, 43) == (1, 1)


def test_one_record_per_case_and_cycle_and_method_binding():
    row = example()
    with pytest.raises(ValueError):
        batch(row, row)
    with pytest.raises(ValueError):
        evaluate_quality(batch(row), marks=(Mark(observation="a"*64, correct=True),))
    with pytest.raises(ValueError):
        evaluate_quality(batch(row), marks=(Mark(observation=row.digest, hits=((333,),)),))
    with pytest.raises(ValidationError):
        Mark.model_validate(dict(observation=row.digest, correct="true"))
    marks = (Mark(observation=row.digest, sufficient=True, hits=((1, 2), ()),
                  restored=(1, 2), relevant=True, claims=("supported", "supported"),
                  answer_facts=(1, 2), correct=True),)
    result = evaluate_quality(batch(row), marks=marks)
    assert ratio(result, 30, "agent") == (1, 1)
    assert ratio(result, 30) == (0, 1)
    pair = next(m for m in result.summary if m.number == 30).paired
    assert pair.agent_only == 1 and pair.code_only == 0
    assert ratio(result, 33, "agent", 1) == (2, 2)


def test_loss_at_different_stages_is_not_double_counted():
    row = example(generated=True, candidate=INSUFFICIENT, full=False)
    result = evaluate_quality(batch(row), marks=(
        Mark(observation=row.digest, sufficient=False, hits=((1,),), restored=(1,), context=(1,)),))
    assert ratio(result, 5) == (0, 1)
    assert ratio(result, 41) == (1, 1)
    assert ratio(result, 42) == (1, 1)
    assert ratio(result, 43, "agent") == (0, 1)
    assert ratio(result, 4) == (0, 0)
    assert ratio(result, 11) == (0, 0)
    assert ratio(result, 18)[0] == 0


def test_repeated_occurrence_and_cut_off_list():
    row = example(full=False)
    snap = row.snapshot
    repeated = Snapshot(documents=snap.documents, selected=snap.selected * 2)
    changed = row.model_copy(update=dict(snapshot=repeated, truncated=True))
    result = evaluate_quality(batch(changed))
    assert ratio(result, 30) == (0, 1)
    assert ratio(result, 31) == (0, 0)
    assert ratio(result, 40) == (0, 0)  # full overlap denominator unknown
    full = evaluate_quality(batch(row.model_copy(update=dict(snapshot=repeated))))
    assert ratio(full, 40) == (len(FIRST), 2 * len(FIRST))


def test_no_agent_inference_and_no_invented_coverage_for_missing_labels():
    row = example()
    case = row.case.model_copy(update=dict(evidence=[]))
    row = row.model_copy(update=dict(case=case))
    result = evaluate_quality(batch(row))
    assert ratio(result, 35) == (0, 0)
    assert ratio(result, 30, "agent") == (0, 0)
    assert ratio(result, 5) == (0, 0)
    facts = (Fact(id=1, source=FILE, evidence=(FIRST,)),)
    result = evaluate_quality(batch(row), rubrics=(Rubric(question=row.question_id, facts=facts),))
    assert ratio(result, 35) == (1, 1)


def test_cli_replays_saved_generation_without_network(tmp_path):
    row = example(generated=True)
    saved = tmp_path / "input.json"
    saved.write_bytes(batch(row).model_dump_json().encode())
    env = dict(PATH=os.environ["PATH"], PYTHONPATH=str(Path(__file__).parents[1]),
               LLM_BASE_URL="https://unreachable.invalid", JUDGE_ENABLED="true")

    def run():
        return subprocess.run([sys.executable, "-B", "-m", "eval.run_eval", "--quality",
                               "--observations", str(saved)], cwd=tmp_path,
                              capture_output=True, env=env, timeout=20)
    p = run()
    assert p.returncode == 0 and not p.stderr
    assert json.loads(p.stdout)["mode"] == "llm"
    assert FIRST.encode() not in p.stdout and FILE.encode() not in p.stdout
    saved.write_text('{"test": "DO_NOT_PRINT"}')
    p = run()
    assert p.returncode != 0 and b"DO_NOT_PRINT" not in p.stdout + p.stderr


def test_lost_prompt_is_not_evidence_against_candidate():
    row = example(generated=True).model_copy(update={"prompt": None})
    result = evaluate_quality(batch(row))
    for number in (4, 11, 35, 36, 39, 43):
        assert ratio(result, number) == (0, 0)
    assert result.rows[0].signals.claims is None
    assert ratio(result, 17) == (1, 1)
    with pytest.raises(ValueError):
        evaluate_quality(batch(row), marks=(Mark(observation=row.digest, context=(1,)),))


def test_mixed_refusals_and_partial_annotations_keep_full_groups():
    denied = Case(question="Доступ?", expected="[ОТКАЗ]")
    free = example(generated=True, candidate="Нет сведений").model_copy(
        update=dict(case=denied, prompt=None, result=Answer(answer="Нет сведений", sources=[])))
    fixed = Observation(number=2, case=denied, snapshot=None, result=Answer(answer=INSUFFICIENT, sources=[]))
    other = free.model_copy(update=dict(number=3))
    public = example(generated=True, number=4)
    more = example(generated=True, number=5)
    result = evaluate_quality(batch(free, fixed, other, public, more), marks=(
        Mark(observation=free.digest, refused=True),
        Mark(observation=public.digest, refused=False, correct=True)))
    assert ratio(result, 27, "agent") == (2, 3)
    assert ratio(result, 27) == (1, 3)
    assert ratio(result, 5, "agent") == (1, 2)
    assert ratio(result, 41, "agent") == (0, 2)
    agent = next(m.agent for m in result.summary if m.number == 27)
    assert (agent.evaluated, agent.applicable) == (2, 3)
    assert ratio(evaluate_quality(batch(free, fixed)), 27, "agent") == (0, 0)


def test_compare_individual_claims_and_separate_lost_facts():
    row = example(generated=True)
    row = row.model_copy(update=dict(prompt=Prompt(
        question=row.case.question, fragments=(row.prompt.fragments[0].replace(SECOND, "").strip(),))))
    mark = Mark(observation=row.digest, refused=False, claims=("unsupported",),
                hits=((1,), (2,)), restored=(1, 2), context=(1,), answer_facts=(1,))
    result = evaluate_quality(batch(row), marks=(mark,))
    assert ratio(result, 35) == (0, 1)
    assert ratio(result, 42) == (0, 1)
    assert result.rows[0].code_changes.transfer_lost == (2,)
    assert result.rows[0].agent_changes.transfer_lost == (2,)
    assert result.rows[0].code_changes.available_omitted == ()
    assert next(m for m in result.summary if m.number == 4).claims.code_only == 1
    assert any(d.number == 4 and d.kind == "claim" and d.item == 1 and d.code
               for d in result.rows[0].differences)



def test_explicit_evidence_can_qualify_a_verbatim_answer_for_formal_match():
    row = example(generated=True, candidate=FIRST)
    row = row.model_copy(update=dict(case=row.case.model_copy(update=dict(
        expected="Ремонт занимает неделю.", evidence=[]))))
    one = Fact(id=1, source=FILE, evidence=(FIRST,))
    two = Fact(id=2, source=FILE, evidence=(SECOND,))
    for facts, expected in (((), 0), ((one,), 1), ((one, two), 0)):
        rubric = Rubric(question=row.question_id, facts=facts)
        assert ratio(evaluate_quality(batch(row), rubrics=(rubric,)), 13) == (expected, 1)


def test_uncertain_generator_outcome_and_invalid_blind_units():
    row = example(generated=True)
    label = Mark(observation=row.digest, claims=("supported",), relevant=True,
                 refused=False, context=(1,), answer_facts=(1,))
    assert ratio(evaluate_quality(batch(row), marks=(label,)), 43, "agent") == (0, 0)
    with pytest.raises(ValueError):
        evaluate_quality(batch(row), marks=(label.model_copy(update=dict(combined=((2, (2,)),))),))


def test_empty_and_inapplicable_are_distinct_when_answer_was_lost():
    row = example().model_copy(update=dict(status="lost", result=None))
    report = evaluate_quality(batch(row))
    assert next(m.code for m in report.summary if m.number == 16).applicable == 0
    assert next(m.code for m in report.summary if m.number == 14).applicable == 1
    assert ratio(report, 14) == (0, 0)
    assert ratio(report, 13) == (0, 0)
    assert ratio(report, 41) == (0, 0)


def test_old_json_without_restoration_data_cannot_assume_present_day_behavior():
    old = json.loads(batch(example()).model_dump_json())
    del old["rows"][0]["restoration"]
    report = evaluate_quality(Batch.model_validate_json(json.dumps(old)))
    assert ratio(report, 34) == (1, 1)
    assert ratio(report, 35) == (0, 0)
    assert ratio(report, 11) == (0, 0)



def test_render_disagreements_by_question_without_untested_dataset_sizes(monkeypatch):
    from hashlib import sha256
    from eval import quality_markdown as md
    from eval.quality_report import markdown

    one, two = example(generated=True), example(generated=True, cycle=2)
    marks = tuple(Mark(observation=r.digest, refused=False, numbers=False) for r in (one, two))
    report = evaluate_quality(batch(one, two), marks=marks)
    body = "\n".join("{{" + key + "}}" for key in md.NOTES)
    monkeypatch.setattr(md, "_BLOCK_SHA256", sha256(body.encode()).hexdigest())
    text = markdown("<!-- report:start -->" + body + "<!-- report:end -->", {"llm": report})
    assert "Совпадение чисел и времени (№14)" in text
    assert "вопрос 1, проход 2" in text
    assert "Общая выборка" in text and "2/2" in text
    assert "Проход 1" in text and "Проход 2" in text
    assert "Версия разметки" in text and report.annotations[:12] in text
    assert FILE not in text and FIRST not in text and "fixture" not in text


def test_cli_accepts_only_annotations_bound_to_the_saved_batch(tmp_path):
    from eval.quality_inputs import Annotations

    row = example(generated=True)
    data = batch(row)
    saved = tmp_path / "batch.json"
    labels = tmp_path / "marks.json"
    saved.write_text(data.model_dump_json())
    mark = Mark(observation=row.digest, refused=False, correct=False)
    for digest, code in ((data.digest, 0), ("0"*64, 2)):
        labels.write_text(Annotations(batch=digest, marks=(mark,)).model_dump_json())
        result = subprocess.run(
            [sys.executable, "-B", "-m", "eval.run_eval", "--quality",
             "--observations", str(saved), "--annotations", str(labels)],
            capture_output=True, timeout=15)
        assert result.returncode == code
        if not code:
            assert json.loads(result.stdout)["rows"][0]["independent"]["correct"] is False
        else:
            assert not result.stdout and result.stderr == b"evaluation_failed\n"
