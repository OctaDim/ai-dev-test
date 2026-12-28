"""Construction of a source block from one already selected document set."""

from pathlib import Path

import pytest

from app.access import Document
from app.context import LocatedFragment


def select(doc, text, start=0):
    return LocatedFragment(source=doc.source, acl=doc.acl, text=text, start=doc.text.index(text, start))


def test_group_rank_hierarchy_and_no_invented_titles():
    from app.sources import Snapshot, source_block

    one = Document(source="one.md", acl="public", text=(
        "# Транспорт\n\n## Город\n\n### Север\n\nПоезд ходит ночью.\n\n"
        "### Юг\n\nПоезд ходит утром."
    ))
    two = Document(source="two.md", acl="public", text="Экспресс отменён.")
    selected = (select(one, "утром"), select(two, "отменён"),
                select(one, "ходит утром"), select(one, "ночью"))
    result = source_block(Snapshot(documents=(two, one), selected=selected))
    assert result.names == ("one.md", "two.md")
    text = result.text
    assert text.startswith("Найденные источники\n")
    assert text.count("one.md") == text.count("two.md") == 1
    assert text.count("Транспорт") == text.count("Поезд ходит утром.") == 1
    assert text.index("Транспорт") < text.index("Город") < text.index("Юг") < text.index("утром")
    assert text.index("утром") < text.index("Север") < text.index("ночью") < text.index("two.md")
    assert text.endswith("Экспресс отменён.")


def test_table_title_and_headers_follow_the_correct_occurrence():
    from app.sources import Snapshot, source_block

    table = "| Тип | Длина |\n| Код | см |\n| --- | --- |\n| А | 37 |\n| Б | 45 |"
    doc = Document(source="sizes.md", acl="public", text=(
        "## Старые\n\n" + table + "\n\n## Новые\n\nТаблица 2. Размеры\n\n" + table
    ))
    start = doc.text.index("Новые")
    hits = (select(doc, "45", start), select(doc, "37", start))
    result = source_block(Snapshot(documents=(doc,), selected=hits))
    assert "Старые" not in result.text
    assert result.text.count("Новые") == 1
    assert result.text.count("Таблица 2. Размеры") == 1
    assert result.text.endswith(table)


@pytest.mark.parametrize("body", [
    "Вход платный.",
    "| Вид | Вход |\n| --- | --- |\n| Общий | Платный |",
])
def test_return_to_parent_section_after_higher_ranked_exception(body):
    from app.sources import Snapshot, source_block

    doc = Document(source="venue.md", acl="public", text=(
        "# Павильон\n\n## Музей\n\n" + body + "\n\n### До 7 лет\n\nВход бесплатный."
    ))
    hits = (select(doc, "бесплатный"), select(doc, body))
    result = source_block(Snapshot(documents=(doc,), selected=hits))
    assert result.text.endswith(
        "## Музей\n\n### До 7 лет\n\nВход бесплатный.\n\n## Музей\n\n" + body
    )
    assert result.text.count("Павильон") == result.text.count("venue.md") == 1
    assert result.names == ("venue.md",)


def test_repeated_table_titles_in_different_sections_stay_with_each_table():
    from app.sources import Snapshot, source_block

    caption = "Таблица 1. Время"
    header = "| Пункт | Часы |\n| --- | --- |"
    a = f"## Приём\n\n{caption}\n\n{header}\n| Старт | 14 |"
    b = f"## Выдача\n\n{caption}\n\n{header}\n| Конец | 16 |"
    doc = Document(source="time.md", acl="public", text=a + "\n\n" + b)
    hits = (select(doc, "16"), select(doc, "14"))
    result = source_block(Snapshot(documents=(doc,), selected=hits))
    assert result.text.endswith(b + "\n\n" + a)


def test_retrieval_snapshot_round_trip_with_no_second_read(tmp_path: Path):
    from app.sources import source_block
    from eval.source_trial import retrieve

    path = tmp_path / "guide.md"
    path.write_text("---\naccess: public\n---\n# Порт\n\n## Сезон\n\nПричал закрыт до лета.")
    selection = retrieve(tmp_path, "Причал")
    path.write_text("---\naccess: hr_only\n---\nПричал TEST_REPLACEMENT")
    block = source_block(selection)
    assert block.names == ("guide.md",)
    assert block.text.count("Порт") == block.text.count("Сезон") == 1
    assert "Причал закрыт до лета." in block.text
    assert all(s not in block.text for s in ("access:", "TEST_REPLACEMENT", str(tmp_path)))
    assert not source_block(retrieve(tmp_path, "Причал")).text


def test_unbound_hit_cannot_contribute_a_title_or_text():
    from app.sources import Snapshot, source_block

    doc = Document(source="one.md", acl="public", text="Офис открыт.")
    hit = select(doc, "открыт")
    for docs in ((), (doc, doc)):
        with pytest.raises(ValueError):
            source_block(Snapshot(documents=docs, selected=(hit,)))


def test_one_hit_across_headings_and_a_table_has_no_repeated_labels(tmp_path):
    from app.sources import source_block
    from eval.source_trial import retrieve

    text = "# Тарифы\n\n## Сезон\n\nТаблица 1. Сборы\n\nВид | Цена\n--- | ---\nЭкспресс | 27"
    (tmp_path / "rates.md").write_text("---\naccess: public\n---\n" + text)
    block = source_block(retrieve(tmp_path, "Экспресс"))
    for label in ("Тарифы", "Сезон", "Таблица 1. Сборы", "Вид | Цена", "Экспресс | 27"):
        assert block.text.count(label) == 1


def test_locate_rejects_replayed_match():
    from app.access import Fragment
    from app.sources import locate

    hit = Fragment(source="log.md", acl="public", text="Линия")
    with pytest.raises(ValueError):
        locate((hit,), (hit, hit))


def test_actual_snapshot_keeps_only_selected_access_and_cannot_be_serialized(tmp_path):
    from app.rag import RAG
    from app.sources import source_block

    path = tmp_path / "test.md"
    path.write_text("---\naccess: public\n---\n# Модуль\n\nМаршрут открыт.")
    (tmp_path / "staff.md").write_text("---\naccess: hr_only\n---\nМаршрут TEST_PRIVATE")
    seen = []
    RAG(tmp_path, observe=seen.append).ask("Маршрут")
    event, = seen
    path.unlink()
    assert len(event.snapshot.documents) == 1
    assert "snapshot" not in event.model_dump() and "Маршрут" not in repr(event)
    assert "открыт" in source_block(event.snapshot).text


def test_record_scores_the_observed_search_without_replaying_it(tmp_path, monkeypatch):
    from argparse import Namespace
    import json
    from eval import run_eval, source_trial

    monkeypatch.chdir(tmp_path)
    Path("eval/development/docs").mkdir(parents=True)
    Path("eval/development/docs/guide.md").write_text("---\naccess: public\n---\nОбъект создан.")
    Path("eval/development/questions.jsonl").write_text(json.dumps({
        "question": "Объект", "gold_source": "guide.md", "acl": "public",
        "expected": "Объект создан.",
    }))
    monkeypatch.setattr(source_trial, "retrieve", lambda *_: pytest.fail("second retrieval"))
    report = run_eval.run(Namespace(dataset="development", measure=True, record=True,
                                    baseline=None, accepted=None))
    assert report.cases[0].rank == 1
    assert report.previews[0].checks.first_restored is True


def test_generator_separates_sections_inside_one_hit(tmp_path, monkeypatch, outgoing_messages):
    import json

    monkeypatch.chdir(tmp_path)
    docs = tmp_path / "data/docs"
    docs.mkdir(parents=True)
    body = ("# Каталог\n## Север\n### Перерыв\nКасса закрыта до двух.\n"
            "## Юг\n### Перерыв\nКасса открыта без перерыва.")
    (docs / "desks.md").write_text("---\naccess: public\n---\n" + body)
    prompt = json.loads(outgoing_messages("Касса")[1]["content"])
    assert prompt["fragments"] == [
        "Файл: desks.md\n# Каталог\n## Север\n### Перерыв\n\nКасса закрыта до двух.",
        "Файл: desks.md\n# Каталог\n## Юг\n### Перерыв\n\nКасса открыта без перерыва.",
    ]


@pytest.mark.parametrize("indent", ["", "  "])
def test_empty_sections_survive_without_lending_their_title_to_a_sibling(indent):
    from app.sources import Snapshot, source_block

    text = "# Клуб\n" + indent + "## А\n## Б\nЗал открыт.\n## В"
    doc = Document(source="hall.md", text=text, acl="public")
    snapshot = Snapshot(documents=(doc,), selected=(select(doc, text[text.index("## А"):]),))
    assert source_block(snapshot).fragments == (
        "Файл: hall.md\n# Клуб\n## А",
        "Файл: hall.md\n# Клуб\n## Б\n\nЗал открыт.",
        "Файл: hall.md\n# Клуб\n## В",
    )


def test_model_tables_keep_their_scope_and_only_selected_rows():
    from app.sources import Snapshot, source_block

    header = "| Билет | Цена |\n| --- | --- |"
    text = ("# Тарифы\n## Утро\nТаблица 1\n" + header + "\n| Вход | 12 |\n| Тур | 25 |\n\n"
            "## Вечер\nТаблица 2\n" + header + "\n| Вход | 18 |\n| Тур | 35 |")
    doc = Document(source="cost.md", text=text, acl="public")
    snapshot = Snapshot(documents=(doc,), selected=(select(doc, "18"), select(doc, "12")))
    block = source_block(snapshot)
    assert block.fragments == (
        "Файл: cost.md\n# Тарифы\n## Вечер\nТаблица 2\n\n" + header + "\n| Вход | 18 |",
        "Файл: cost.md\n# Тарифы\n## Утро\nТаблица 1\n\n" + header + "\n| Вход | 12 |",
    )
    assert block.text.count(header) == 2 and "Тур" not in block.text


def test_offline_and_generator_receive_identical_restored_block(
    tmp_path, monkeypatch, outgoing_messages,
):
    import json
    from app import llm, rag

    monkeypatch.chdir(tmp_path)
    docs = tmp_path / "data/docs"
    docs.mkdir(parents=True)
    prose = "Прибор калибруют " + "в лаборатории " * 18 + "после сборки."
    table = "| Прибор | Срок |\n| --- | --- |\n| А | 4 дня |"
    for name, body in (("guide.md", "# Регламент\n\n" + prose), ("time.md", table)):
        (docs / name).write_text("---\naccess: public\n---\n" + body)
    question = "Прибор"
    messages = outgoing_messages(question)
    data = json.loads(messages[1]["content"])
    monkeypatch.setattr(llm, "BASE_URL", "")
    monkeypatch.setattr(rag, "complete", lambda *_: pytest.fail("unexpected generator"))
    events = []
    result = rag.RAG(observe=events.append).ask(question)
    text = result["answer"]
    assert text.startswith("Найденные источники\n")
    assert text.count(prose) == text.count(table) == 1
    expected = {"guide.md": "# Регламент\n\n" + prose, "time.md": "\n" + table}
    assert data["fragments"] == [
        f"Файл: {name}\n{expected[name]}" for name in result["sources"]
    ]
    assert set(result["sources"]) == {"guide.md", "time.md"}
    assert result["sources"] == list(dict.fromkeys(events[0].ranking))
    assert all(text.count(name) == 1 for name in result["sources"])
    assert "access:" not in text


def test_generator_only_keeps_the_old_block_until_the_next_request(
    tmp_path, monkeypatch, capsys, permit_models,
):
    import io
    import json
    import runpy
    import sys
    from app import llm, rag
    from eval.metrics import Answer, Case
    from eval.source_trial import observe_block

    monkeypatch.chdir(tmp_path)
    docs = tmp_path / "data/docs"
    docs.mkdir(parents=True)
    fact = "Причал открыт утром."
    other = "Причал закрыт при шторме."
    path = docs / "hours.md"
    path.write_text("---\naccess: public\n---\n# Расписание\n\n" + fact)
    (docs / "storm.md").write_text("---\naccess: public\n---\n" + other)
    question = "Когда открыт причал"
    events = []
    engine = rag.RAG(observe=events.append)
    initial = engine.ask(question)
    assert set(initial["sources"]) == {"hours.md", "storm.md"}
    prompts = []

    def send(request, remaining):
        payload = llm.Completion.model_validate_json(request.data)
        prompts.append(llm.Prompt.model_validate_json(payload.messages[1].content))
        if len(prompts) == 1:
            path.write_text("---\naccess: hr_only\n---\n# Расписание\n\n" + fact)
        content = fact if len(prompts) == 1 else other
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())

    monkeypatch.setattr(llm, "BASE_URL", "https://example.invalid/v1")
    permit_models(llm.BASE_URL)
    monkeypatch.setattr(llm, "transport", send)
    monkeypatch.setattr(llm, "confirm", lambda *_: pytest.fail("Unexpected judge call"))
    first = Answer.model_validate(engine.ask(question))
    assert first.answer == fact + "\n\n" + initial["answer"] and other in first.answer
    assert first.sources == initial["sources"] and events[1].snapshot == events[0].snapshot
    case = Case(question=question, gold_source="hours.md", acl="public",
                expected="Утром.", evidence=[fact])
    trial, _ = observe_block(docs, 1, case, events[1].snapshot, first,
                             model_inputs=(prompts[0], fact))
    assert trial.generated_match and trial.block.integrity
    second = engine.ask(question)
    assert second["sources"] == ["storm.md"]
    current_block = "Найденные источники\n\n1. storm.md\n\n" + other
    assert second["answer"] == other + "\n\n" + current_block
    assert all(event.review is None for event in events)
    monkeypatch.setattr(sys, "argv", ["app.cli", *question.split()])
    runpy.run_module("app.cli", run_name="__main__")
    assert capsys.readouterr() == (second["answer"] + "\n", "")
    storm = "Файл: storm.md\n\n" + other
    fragments = {"hours.md": "Файл: hours.md\n# Расписание\n\n" + fact, "storm.md": storm}
    assert prompts[0] == llm.Prompt(
        question=question, fragments=tuple(fragments[name] for name in initial["sources"]),
    )
    assert prompts[1:] == [llm.Prompt(question=question, fragments=(storm,))] * 2


def test_display_checks_detect_answer_substitution(tmp_path, monkeypatch):
    import json
    from argparse import Namespace
    from app.rag import RAG
    from eval import run_eval

    monkeypatch.chdir(tmp_path)
    Path("eval/development/docs").mkdir(parents=True)
    Path("eval/development/docs/guide.md").write_text("---\naccess: public\n---\nСемафор белый.")
    Path("eval/development/questions.jsonl").write_text(json.dumps({
        "question": "Семафор", "gold_source": "guide.md", "acl": "public",
        "expected": "Семафор белый.", "evidence": ["Семафор белый."],
    }))
    ask = RAG.ask

    def substitute(self, question):
        return {**ask(self, question), "answer": "Семафор зелёный."}

    monkeypatch.setattr(RAG, "ask", substitute)
    report = run_eval.run(Namespace(dataset="development", measure=True, record=True,
                                    baseline=None, accepted=None))
    checks = report.previews[0].checks
    assert checks.first_restored is True
    assert checks.first is False and checks.whole is False
    assert checks.original is False


@pytest.mark.usefixtures("simulated_models")
def test_confirmed_answer_uses_identical_context_without_model_source_selection(
    tmp_path, monkeypatch,
):
    import json
    from app import llm, rag

    for name in ("guide.md", "diagram.md"):
        (tmp_path / name).write_text("---\naccess: public\n---\nДатчик " + name[0])
    assistant = rag.RAG(tmp_path)
    offline = assistant.ask("Датчик")
    candidates = []
    reviews = []
    monkeypatch.setattr(llm, "BASE_URL", "https://example.invalid")

    def generate(data, budget):
        candidates.append(json.loads(data))
        return "Датчик g"

    def confirm(prompt, answer, remaining):
        reviews.append((prompt, answer))
        return True

    monkeypatch.setattr(rag, "complete", generate)
    monkeypatch.setattr(llm, "JUDGE_ENABLED", True)
    monkeypatch.setattr(llm, "confirm", confirm)
    result = assistant.ask("Датчик")
    assert result["answer"] == "Датчик g\n\n" + offline["answer"]
    assert result["sources"] == offline["sources"] and len(result["sources"]) == 2
    expected = [f"Файл: {name}\n\nДатчик {name[0]}" for name in offline["sources"]]
    assert candidates == [{"question": "Датчик", "fragments": expected}]
    assert len(reviews) == 1 and reviews[0][1] == "Датчик g"
    assert reviews[0][0].model_dump(mode="json") == candidates[0]
    monkeypatch.setattr(llm, "confirm", lambda *_: False)
    with pytest.raises(ValueError):
        assistant.ask("Датчик")


@pytest.mark.parametrize("with_model", [False, True])
@pytest.mark.parametrize("change", [
    "unknown", "reordered", "extra", "missing", "text", "excerpt", "offset", "wrong_type",
    "model_input",
])
def test_changed_source_block_stops_before_output(
    tmp_path, monkeypatch, with_model, change,
):
    from app import llm, rag

    for name, body in (("one.md", "Склад открыт."), ("two.md", "Склад пуст.")):
        (tmp_path / name).write_text("---\naccess: public\n---\n" + body)
    original = rag.source_block

    def alter(snapshot):
        block = original(snapshot)
        first, *rest = block.excerpts
        edits = {
            "unknown": {"names": ("other.md",)},
            "reordered": {"names": block.names[::-1]},
            "extra": {"names": block.names + ("other.md",)},
            "missing": {"names": block.names[:1]},
            "text": {"text": block.text + " TEST_UNVERIFIED"},
            "excerpt": {"excerpts": (first.model_copy(update={"text": "TEST_UNVERIFIED"}), *rest)},
            "offset": {"excerpts": (first.model_copy(update={"offsets": (777,)}), *rest)},
            "wrong_type": {"names": list(block.names)},
            "model_input": {"fragments": ("TEST_UNVERIFIED",)},
        }
        return block.model_copy(update=edits[change])

    monkeypatch.setattr(rag, "source_block", alter)
    monkeypatch.setattr(llm, "BASE_URL", "https://model.invalid" if with_model else "")
    monkeypatch.setattr(rag, "complete", lambda *_: pytest.fail("unverified context sent"))
    with pytest.raises(ValueError, match="^response preparation failed$"):
        rag.RAG(tmp_path).ask("Склад")


@pytest.mark.parametrize("is_table", [True, False])
def test_excerpt_cannot_be_replaced_by_an_unselected_part_of_the_same_document(is_table):
    from app import sources
    from app.context import Excerpt

    text = ("| Тип | см |\n| --- | --- |\n| А | 37 |\n| Б | 45 |"
            if is_table else "Утром 37. Вечером 45.")
    doc = Document(source="one.md", text=text, acl="public")
    selection = sources.Snapshot(documents=(doc,), selected=(select(doc, "37"),))
    actual = sources.source_block(selection)
    sources.checked_block(selection, actual)
    excerpt = Excerpt(source=doc.source, offsets=(text.index("37"),), table=is_table,
                      start=0 if is_table else text.index("Вечером"),
                      text=text.replace("| А | 37 |\n", "") if is_table else "Вечером 45.")
    changed = sources._render({doc.source: doc}, (excerpt,))
    with pytest.raises(ValueError):
        sources.checked_block(selection, changed)


@pytest.mark.parametrize("with_model", [False, True])
@pytest.mark.parametrize("change", ["condition", "missing", "order", "duplicate", "split"])
def test_consistently_formatted_but_incomplete_block_never_leaves_the_app(
    tmp_path, monkeypatch, with_model, change,
):
    from app import llm, rag, sources
    from app.ingest import CHUNK_SIZE

    rule = "Пропуск действует только после проверки."
    exception = "Пропуск не действует по воскресеньям."
    text = rule.ljust(CHUNK_SIZE - 2) + "\n\n" + exception
    (tmp_path / "entry.md").write_text("---\naccess: public\n---\n" + text)
    engine = rag.RAG(tmp_path)
    original = engine.ask("Пропуск")
    assert original["answer"].count(rule) == original["answer"].count(exception) == 1
    attempts = []

    def altered(snapshot):
        parts = sources.source_block(snapshot).excerpts
        assert len(parts) == 2
        primary = next(p for p in parts if p.text == rule)
        short = primary.model_copy(update={"text": "Пропуск действует"})
        edits = {
            "condition": tuple(short if item == primary else item for item in parts),
            "missing": parts[:1],
            "order": parts[::-1],
            "duplicate": (*parts, primary),
            "split": (*parts, short),
        }
        attempts.append(change)
        return sources._render({doc.source: doc for doc in snapshot.documents}, edits[change])

    monkeypatch.setattr(rag, "source_block", altered)
    monkeypatch.setattr(llm, "configured", lambda: with_model)
    monkeypatch.setattr(rag, "complete", lambda *_: pytest.fail("damaged block sent to model"))
    with pytest.raises(ValueError, match="^response preparation failed$"):
        engine.ask("Пропуск")
    assert attempts == [change]


@pytest.mark.parametrize("with_model", [False, True])
@pytest.mark.parametrize("scenario", ["abbreviation", "parent", "two_sources"])
def test_cli_and_python_keep_conditions_and_section_scope(
    tmp_path, monkeypatch, capsys, with_model, scenario,
):
    import runpy
    import sys
    from app import llm, rag
    from app.ingest import CHUNK_SIZE

    docs = tmp_path / "data/docs"
    docs.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    if scenario == "abbreviation":
        prefix = "Движение запрещено на пер. "
        pad = "А" * (CHUNK_SIZE - len(prefix) - 2) + ". "
        question = "Тихий"
        expected = prefix + "Тихий после полуночи."
        body = pad + expected
        starts = [CHUNK_SIZE]
    elif scenario == "parent":
        question = "Вход бесплатный"
        body = ("## Музей\n\n".ljust(CHUNK_SIZE)
                + "Вход платный.".ljust(CHUNK_SIZE - 2) + "\n\n"
                + "### До 7 лет\n\nВход бесплатный.")
        expected = "## Музей\n\n### До 7 лет\n\nВход бесплатный.\n\n## Музей\n\nВход платный."
        starts = [2 * CHUNK_SIZE, CHUNK_SIZE]
    else:
        question = "Причал"
        body = "## Условия\n\nПричал открыт только по будням."
        other = "## Условия\n\nПричал закрыт при шторме."
        (docs / "b.md").write_text("---\naccess: public\n---\n" + other)
        expected = ""
        starts = [0, 0]
    path = docs / "a.md"
    path.write_text("---\naccess: public\n---\n" + body)
    (docs / "private.md").write_text("---\naccess: hr_only\n---\n" + question + " HIDDEN")
    calls = []

    def generate(data, budget):
        calls.append(llm.Prompt.model_validate_json(data))
        return "Ответ."

    def confirm(prompt, answer, remaining):
        assert calls[-1] == prompt and answer == "Ответ."
        return rag.judge.Decision.ALLOW

    monkeypatch.setattr(llm, "configured", lambda: with_model)
    monkeypatch.setattr(rag, "complete", generate)
    monkeypatch.setattr(llm, "JUDGE_ENABLED", True)
    monkeypatch.setattr(llm, "confirm", confirm)
    events = []
    result = rag.RAG(observe=events.append).ask(question)
    event, = events
    assert [h.start for h in event.snapshot.selected] == starts
    block = result["answer"].removeprefix("Ответ.\n\n")
    assert "HIDDEN" not in block and "private.md" not in block
    if scenario == "two_sources":
        assert set(result["sources"]) == {"a.md", "b.md"}
        assert block.count(body) == block.count(other) == 1
    else:
        assert result["sources"] == ["a.md"] and block.endswith(expected)
    monkeypatch.setattr(sys, "argv", ["app.cli", *question.split()])
    runpy.run_module("app.cli", run_name="__main__")
    assert capsys.readouterr() == (result["answer"] + "\n", "")
    assert len(calls) == (2 if with_model else 0)
    if scenario == "two_sources":
        fragments = tuple(
            f"Файл: {name}\n## Условия\n\n" + (body if name == "a.md" else other).split("\n\n")[1]
            for name in result["sources"]
        )
    elif scenario == "parent":
        fragments = ("Файл: a.md\n## Музей\n### До 7 лет\n\nВход бесплатный.",
                     "Файл: a.md\n## Музей\n\nВход платный.")
    else:
        fragments = ("Файл: a.md\n\n" + expected,)
    assert all(item.fragments == fragments for item in calls)
