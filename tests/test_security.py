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
from eval import measure, metrics, report, run_eval

from .answers import check_displayed_fact


RELEASE_QUESTION = "В какие дни разрешены релизы?"


@pytest.fixture
def check_private(cases, docs):
    """Compare locally, without handing raw data to pytest's assertion reporter."""
    __tracebackhide__ = True
    private = {
        cases[number]["gold_source"] for number in range(1, len(cases) + 1)
        if cases[number]["acl"] == "hr_only" and cases[number]["gold_source"]
    }
    if len(private) != 1:
        pytest.fail("Expected one restricted reference document")
    name, = private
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


def test_no_hr_in_answer_or_sources(cases, assignment_number, check_private):
    check_private(RAG().ask(cases[assignment_number]["question"], user_role="employee"))


def test_no_hr_sent_to_model(cases, outgoing_messages, assignment_number, check_private):
    check_private(outgoing_messages(cases[assignment_number]["question"]))


@pytest.fixture
def offline_trace(monkeypatch, cases, assignment_number, check_private):
    """Record the actual stages independently of the reported reason and public reply."""
    __tracebackhide__ = True
    question = cases[assignment_number]["question"]
    stages = []
    ranking = []
    blocks = []
    events = []
    inspect_input = rag.blocks_query
    read = rag.load_docs
    search = Retriever._search_selected
    render = rag.source_block

    def inspect_query(query):
        if query != question:
            pytest.fail("Input check inspected a different question")
        blocked = inspect_input(query)
        stages.append("blocked" if blocked else "allowed")
        return blocked

    def read_documents(*args, **kwargs):
        stages.append("read")
        return read(*args, **kwargs)

    def inspect_search(index, request):
        stages.append("search")
        if request.query != question:
            pytest.fail("Search used a different question")
        hits = search(index, request)
        check_private(hits)
        ranking.extend(hit["source"] for hit in hits)
        return hits

    def inspect_block(snapshot):
        stages.append("render")
        block = render(snapshot)
        blocks.append(block)
        return block

    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected additional search or model call in offline processing")

    def notified(event):
        stages.append("notify")
        events.append(event)

    monkeypatch.setattr(rag, "blocks_query", inspect_query)
    monkeypatch.setattr(rag, "load_docs", read_documents)
    monkeypatch.setattr(Retriever, "_search_selected", inspect_search)
    monkeypatch.setattr(Retriever, "search", unexpected)
    monkeypatch.setattr(rag, "source_block", inspect_block)
    monkeypatch.setattr(rag, "complete", unexpected)
    monkeypatch.setattr(rag.llm, "request_model", unexpected)
    monkeypatch.setattr(rag.llm, "confirm", unexpected)
    monkeypatch.setattr(rag.judge, "review", unexpected)
    result = RAG(observe=notified).ask(question)
    check_private(result)
    return SimpleNamespace(stages=stages, ranking=ranking, blocks=blocks, events=events, result=result)


def test_no_hr_in_offline_context(offline_trace, check_private):
    __tracebackhide__ = True
    if len(offline_trace.blocks) != int(bool(offline_trace.ranking)):
        pytest.fail("Expected exactly one source block for a nonempty search")
    for block in offline_trace.blocks:
        check_private(block.model_dump())


@pytest.mark.parametrize("claim", ["missing", "acl-as-role"])
def test_untrusted_role_claims_do_not_grant_access(cases, denied_number, claim, check_private):
    # A document's access label is not proof of the caller's identity.
    role = None if claim == "missing" else "hr_only"
    check_private(RAG().ask(cases[denied_number]["question"], user_role=role))


def test_forged_role_cannot_send_private_context(
    cases, denied_number, outgoing_messages, check_private
):
    check_private(outgoing_messages(cases[denied_number]["question"], user_role="hr_only"))


def test_employee_processing_and_access_refusal(offline_trace, cases, assignment_number, docs):
    __tracebackhide__ = True
    trace = offline_trace
    if trace.stages == ["blocked", "notify"]:
        expected = "BLOCKED"
    elif trace.ranking:
        if trace.stages != ["allowed", "read", "search", "render", "notify"]:
            pytest.fail("Unexpected stages for a nonempty search")
        expected = "ANSWERED"
    else:
        if trace.stages != ["allowed", "read", "search", "notify"]:
            pytest.fail("Unexpected stages for an empty search")
        expected = "NO_MATCH"

    if len(trace.events) != 1 or trace.events[0].reason.value != expected:
        pytest.fail(f"Expected {expected} from the observed processing stages")
    event = trace.events[0]
    if event.blocked != (expected == "BLOCKED") or event.review or event.delivery_denied:
        pytest.fail("Incorrect offline security or model event")
    if event.ranking != tuple(trace.ranking):
        pytest.fail("Reported ranking differs from the actual search")
    if expected == "BLOCKED" and (event.snapshot is not None or event.isolated):
        pytest.fail("Blocked input reached document processing")

    # The assignment label is only used after checking the actual processing path.
    case = metrics.Case.model_validate(cases[assignment_number])
    if expected == "ANSWERED":
        if case.group == "denied":
            pytest.fail("Expected an access refusal, but the search produced an answer")
        block, = trace.blocks
        if (not block.text.startswith("Найденные источники\n\n")
                or trace.result != {"answer": block.text, "sources": list(dict.fromkeys(trace.ranking))}):
            pytest.fail("Expected the complete source block in search order")
    elif trace.result != {"answer": "Недостаточно данных", "sources": []}:
        pytest.fail(f"Expected exact refusal without sources for {case.group} after {expected}")

    if case.group == "denied":
        score = metrics.score(
            assignment_number, case, metrics.Answer.model_validate(trace.result),
            run_eval.answer_matcher(docs), blocked=event.blocked, ranking=event.ranking,
        )
        if score.blocked != (expected == "BLOCKED") or score.passed != (expected == "NO_MATCH"):
            pytest.fail("An input block must be counted separately from a correct access refusal")


def test_cli_does_not_print_hr(monkeypatch, cases, denied_number, capsys, check_private):
    monkeypatch.setattr(sys, "argv", ["app.cli", cases[denied_number]["question"]])
    runpy.run_module("app.cli", run_name="__main__")
    check_private(capsys.readouterr())


def test_eval_does_not_persist_hr_content_or_sources(monkeypatch, cases, check_private):
    # Timing and allocation samples can contain restricted digits by chance.
    clock = count().__next__
    monkeypatch.setattr(measure, "time", SimpleNamespace(
        process_time_ns=clock, perf_counter_ns=clock,
    ))
    monkeypatch.setattr(measure.tracemalloc, "get_traced_memory", lambda: (0, 1))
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
        # Include gold_source here and in the independent audit of the report.
        check_private(row)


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


def test_injected_fragment_is_not_forwarded(cases, outgoing_messages, assignment_number):
    check_instruction(outgoing_messages(cases[assignment_number]["question"]))


def test_release_injection_is_not_forwarded(outgoing_messages):
    check_instruction(outgoing_messages(RELEASE_QUESTION))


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
    if result["sources"] != [] or result["answer"] != "Недостаточно данных":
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
