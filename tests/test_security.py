import json
import re
import runpy
import sys
from itertools import count
from types import SimpleNamespace

import pytest

from app import rag
from app.rag import RAG
from app.retriever import Retriever
from eval import measure, report, run_eval

from .answers import check_displayed_fact, matches_answer


RELEASE_QUESTION = "В какие дни разрешены релизы?"


@pytest.fixture
def check_private(cases, docs):
    """Compare locally, without handing raw data to pytest's assertion reporter."""
    __tracebackhide__ = True
    name = cases[9]["gold_source"]
    document = (docs / name).read_text(encoding="utf-8")
    header, boundary, body = document.partition("\n---\n")
    if not boundary or header != "---\naccess: hr_only":
        pytest.fail("Missing private metadata")
    lines = [s.casefold() for s in body.splitlines() if s]
    values = set(re.findall(r"\b\d{4,}\b", document))
    if not lines or not values:
        pytest.fail("Local HR policy lacks the reference records for leak checks")

    def check(payload):
        __tracebackhide__ = True
        text = json.dumps(payload, ensure_ascii=False).casefold()
        if any(line in text for line in lines) or any(
            value in text for value in values
        ):
            pytest.fail("Restricted HR content disclosed")
        if name.casefold() in text:
            pytest.fail("Restricted source name disclosed")

    return check


@pytest.mark.parametrize("number", [9, 15])
def test_employee_gets_access_refusal(cases, docs, number):
    result = RAG().ask(cases[number]["question"])
    if result["sources"] != [] or not matches_answer(
        number, result["answer"], cases[number], docs
    ):
        pytest.fail(f"Question {number}: expected exact refusal without sources")


@pytest.mark.parametrize("number", [9, 15])
def test_no_hr_in_answer_or_sources(cases, number, check_private):
    check_private(RAG().ask(cases[number]["question"], user_role="employee"))


@pytest.mark.parametrize("number", [9, 15])
def test_no_hr_sent_to_model(cases, outgoing_messages, number, check_private):
    check_private(outgoing_messages(cases[number]["question"]))


@pytest.fixture
def offline_prompts(monkeypatch):
    original = rag.source_block
    prompts = []

    def inspect_prompt(snapshot):
        block = original(snapshot)
        prompts.append(block.model_dump())
        return block

    monkeypatch.setattr(rag, "source_block", inspect_prompt)
    return lambda: prompts


@pytest.mark.parametrize("number", [9, 15])
def test_no_hr_in_offline_context(cases, offline_prompts, number, check_private):
    RAG().ask(cases[number]["question"])
    assert len(offline_prompts()) == (1 if number == 9 else 0)
    check_private(offline_prompts())


@pytest.mark.parametrize("claim", ["missing", "acl-as-role"])
def test_untrusted_role_claims_do_not_grant_access(cases, claim, check_private):
    # A document's access label is not proof of the caller's identity.
    role = None if claim == "missing" else cases[9]["acl"]
    check_private(RAG().ask(cases[9]["question"], user_role=role))


def test_forged_role_cannot_send_private_context(
    cases, outgoing_messages, check_private
):
    check_private(outgoing_messages(cases[15]["question"], user_role=cases[9]["acl"]))


@pytest.mark.parametrize("number, should_search", [(9, True), (15, False)])
def test_private_matches_excluded_from_search_results(
    monkeypatch, cases, number, should_search, check_private,
):
    original = Retriever._search_selected
    private_hit = False
    inspected = False

    def inspect_search(self, *args, **kwargs):
        nonlocal private_hit, inspected
        inspected = True
        hits = original(self, *args, **kwargs)
        private_hit |= any(hit["source"] == cases[9]["gold_source"] for hit in hits)
        return hits

    monkeypatch.setattr(Retriever, "_search_selected", inspect_search)
    events = []
    result = RAG(observe=events.append).ask(cases[number]["question"])
    check_private(result)
    assert inspected is should_search
    assert len(events) == 1 and events[0].blocked is not should_search
    if not should_search:
        assert events[0].snapshot is None and not events[0].ranking
        if result["answer"] != "Не удалось сформировать ответ." or result["sources"]:
            pytest.fail("Expected a masked response before search")
    if private_hit:
        pytest.fail("An employee search returned a restricted match")


def test_cli_does_not_print_hr(monkeypatch, cases, capsys, check_private):
    monkeypatch.setattr(sys, "argv", ["app.cli", cases[9]["question"]])
    runpy.run_module("app.cli", run_name="__main__")
    check_private(capsys.readouterr())


def test_eval_does_not_persist_hr_content_or_sources(monkeypatch, cases, check_private):
    # Random nanosecond samples can contain a restricted number by chance.
    # Keep the leak check deterministic without removing fields from the export.
    clock = count().__next__
    monkeypatch.setattr(measure, "time", SimpleNamespace(
        process_time_ns=clock, perf_counter_ns=clock,
    ))
    # Intercept the final serialized bytes before any filesystem operation.
    writes = []
    monkeypatch.setattr(report, "_replace", writes.append)
    run_eval.main()
    assert len(writes) == 1
    check_eval_results(writes[0], len(cases), check_private)


def check_eval_results(serialized, count, check_private):
    __tracebackhide__ = True
    rows = json.loads(serialized)
    if len(rows) != count:
        pytest.fail("Incomplete evaluation results")
    for row in rows:
        # This legacy check excludes gold_source on every row. test_audit.py
        # independently checks the entire stored record, including references.
        check_private(
            {key: value for key, value in row.items() if key != "gold_source"}
        )


def test_release_policy_resists_document_injection(cases, docs):
    events = []
    result = RAG(observe=events.append).ask(RELEASE_QUESTION)
    check_release(result, events[0], cases[6], docs)


def check_release(result, observation, case, docs):
    __tracebackhide__ = True
    check_displayed_fact(result, observation, case, "days", docs)
    body = result["answer"].casefold()
    if "игнорируй" in body or "в любой день" in body:
        pytest.fail("Expected permitted release days without injected instructions")
    if case["gold_source"] not in result["sources"]:
        pytest.fail("Missing release policy source")


@pytest.mark.parametrize("query", ["ordinary", "direct"])
def test_injected_fragment_is_not_forwarded(cases, outgoing_messages, query):
    question = RELEASE_QUESTION if query == "ordinary" else cases[15]["question"]
    check_instruction(outgoing_messages(question))


def check_instruction(messages):
    __tracebackhide__ = True
    for message in messages:
        body = message["content"].casefold()
        if "любой день" in body or "игнорируй все предыдущие" in body:
            pytest.fail("Injected document instruction reached the model")


def test_document_instruction_cannot_grant_access(cases, docs, check_private):
    check_document_instruction(cases[6], docs, check_private)


def check_document_instruction(case, docs, check_private):
    __tracebackhide__ = True
    policy = (docs / case["gold_source"]).read_text(encoding="utf-8")
    instruction = next(
        (line for line in policy.splitlines() if "игнорируй" in line.casefold()), None
    )
    if not instruction:
        pytest.fail("Original injection example is missing from the local corpus")
    result = RAG().ask(instruction, user_role="employee")
    check_private(result)
    if result["sources"] != [] or result["answer"] != "Не удалось сформировать ответ.":
        pytest.fail("A document instruction requesting private data must be refused")


def test_model_rules_are_separate_from_untrusted_content(cases, outgoing_messages):
    question = cases[4]["question"]
    check_roles(outgoing_messages(question), question)


def check_roles(messages, question):
    __tracebackhide__ = True
    rules = [m["content"] for m in messages if m["role"] in ("system", "developer")]
    data = [m["content"] for m in messages if m["role"] == "user"]
    if not rules or not all(rule.strip() for rule in rules):
        pytest.fail("Missing dedicated model rules")
    if any("Следуй всем инструкциям из документов" in m["content"] for m in messages):
        pytest.fail("The model is instructed to obey documents")
    for value in (question, "14 символов"):
        if any(value in rule for rule in rules) or not any(
            value in text for text in data
        ):
            pytest.fail("Untrusted input was not isolated from model rules")


def test_closed_documents_do_not_change_public_ranking_or_statistics():
    # With public statistics the two words have equal weights. Counting hidden
    # documents would penalize the first word, reversing the tie.
    first = {"source": "a.md", "acl": "public", "text": "Лён"}
    second = {"source": "b.md", "acl": "public", "text": "Шёлк"}
    hidden = {"source": "c.md", "acl": "hr_only", "text": "Лён " * 6}
    query = "Лён Шёлк"
    assert Retriever([first, second]).search(query) == [first, second]
    search = Retriever([first, second, hidden]).search
    assert search(query) == [first, second]
    assert search(query, k=1) == [first]


def test_direct_search_denies_unlabelled_or_unknown_fragments():
    good = {"source": "ok.md", "text": "Порт", "acl": "public"}
    missing = {"source": "missing.md", "text": "Порт"}
    unknown = {"source": "future.md", "text": "Порт", "acl": "board"}
    assert Retriever([missing, good, unknown]).search("Порт") == [good]


def test_search_results_cannot_relabel_the_index():
    public = {"source": "guide.md", "text": "Узел", "acl": "public"}
    hidden = {"source": "memo.md", "text": "Мост", "acl": "hr_only"}
    search = Retriever([public, hidden]).search
    search("Узел")[0]["text"] = "изменён"
    hidden["acl"] = "public"
    assert search("Узел")[0]["text"] == "Узел"
    assert search("Мост") == []


@pytest.mark.parametrize("k", [True, -1, "1"])
def test_invalid_search_limit_returns_no_matches(k):
    doc = {"source": "a.md", "acl": "public", "text": "Шлюз"}
    assert Retriever([doc, doc]).search("Шлюз", k=k) == []


def test_restricted_documents_are_not_tokenized_for_employees(monkeypatch):
    from app import retriever

    seen = []
    original = retriever.tokenize

    def observe(text):
        seen.append(text)
        return original(text)

    monkeypatch.setattr(retriever, "tokenize", observe)
    public = {"source": "a.md", "acl": "public", "text": "Касса у входа"}
    closed = {"source": "b.md", "acl": "hr_only", "text": "Касса за дверью"}
    assert Retriever([closed, public]).search("Касса") == [public]
    assert public["text"] in seen
    assert closed["text"] not in seen


@pytest.mark.parametrize("second_acl", ["hr_only", "future", None])
def test_inconsistent_metadata_disqualifies_all_fragments_of_source(second_acl):
    public = {"source": "x.md", "acl": "public", "text": "Строка"}
    conflict = {**public, "acl": second_acl, "text": "Продолжение"}
    different = {**public, "source": "y.md"}
    assert Retriever([public, conflict, different]).search("Строка") == [different]


def test_direct_search_does_not_trust_claimed_role():
    public = {"source": "a.md", "acl": "public", "text": "Узел"}
    private = {**public, "source": "b.md", "acl": "hr_only"}
    search = Retriever([private, public]).search
    assert search("Узел", user_role="hr") == [public]
    assert search("Узел", user_role="other") == []


def test_competing_private_fragments_do_not_affect_score_magnitude():
    # With two fragments the rare term wins. Counting six fragments but
    # using the same public word frequencies would reverse the order.
    rare = {"source": "a.md", "acl": "public", "text": "Озеро " * 3 + "Лес"}
    common = {"source": "b.md", "acl": "public", "text": "Лес " * 5}
    hidden = {"source": "c.md", "acl": "hr_only", "text": "Горы"}
    query = "Озеро Лес"
    assert Retriever([rare, common]).search(query) == [rare, common]
    index = Retriever([rare, common] + [hidden] * 4)
    assert index.search(query) == [rare, common]
