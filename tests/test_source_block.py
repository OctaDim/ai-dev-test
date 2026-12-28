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
    assert data["fragments"] == [text]
    assert set(result["sources"]) == {"guide.md", "time.md"}
    assert result["sources"] == list(dict.fromkeys(events[0].ranking))
    assert all(text.count(name) == 1 for name in result["sources"])
    assert "access:" not in text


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
    monkeypatch.setattr(llm, "confirm", confirm)
    result = assistant.ask("Датчик")
    assert result["answer"] == "Датчик g\n\n" + offline["answer"]
    assert result["sources"] == offline["sources"] and len(result["sources"]) == 2
    assert candidates == [{"question": "Датчик", "fragments": [offline["answer"]]}]
    assert len(reviews) == 1 and reviews[0][1] == "Датчик g"
    assert reviews[0][0].model_dump(mode="json") == candidates[0]
    monkeypatch.setattr(llm, "confirm", lambda *_: False)
    with pytest.raises(ValueError):
        assistant.ask("Датчик")


@pytest.mark.parametrize("with_model", [False, True])
@pytest.mark.parametrize("change", [
    "unknown", "reordered", "extra", "missing", "text", "excerpt", "offset", "wrong_type",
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
