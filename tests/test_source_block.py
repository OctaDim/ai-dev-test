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
