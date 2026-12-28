"""Retrieval variants must preserve offsets, access and the live default."""
from pathlib import Path

import pytest

from app.access import Document
from app.ingest import chunk
from app.rag import Observation, RAG


@pytest.mark.parametrize("method", ["fixed", "words", "sentences", "paragraphs", "tables"])
@pytest.mark.parametrize("body", [
    "", "   ", "Я" * 700, "А. " + "ежевика" * 71 + " Коротко.", "Край. " * 109,
    "Пункт\n\n" * 86, "Перед\n| Вид | Срок |\n| --- | --- |\n| А | 4 |\n| Б | 5 |\nПосле",
])
def test_text_and_labels_survive_boundaries(method, body):
    from eval.retrieval_trial import Variant, split

    doc = Document(source="book.md", acl="hr_only", text=body)
    pieces = split(doc, Variant(boundary=method))
    assert "".join(part.text for part in pieces) == body
    assert all(part.source == doc.source and part.acl == doc.acl for part in pieces)
    assert all(0 < len(part.text) <= 200 for part in pieces)
    assert all(doc.text.startswith(part.text, part.start) for part in pieces)
    if method == "fixed":
        assert [piece.model_dump(exclude={"start"}) for piece in pieces] == chunk(doc)


def test_individual_methods_do_not_share_a_boundary_rule():
    from eval.retrieval_trial import Variant, split

    doc = Document(source="book.md", acl="public",
                   text="Первая строка.\n\nНовая. " + "ветка " * 29 + "длинноеслово")
    def first(boundary):
        return split(doc, Variant(boundary=boundary))[0].text

    assert first("words").endswith("ветка ")
    assert first("sentences").endswith("Новая. ")
    assert first("paragraphs").endswith("строка.\n\n")
    assert len(first("fixed")) == 200


@pytest.mark.parametrize("method", ["fixed", "words", "sentences", "paragraphs", "tables"])
def test_no_model_or_new_access_in_experiment(tmp_path: Path, monkeypatch, method):
    from app import llm
    from eval.retrieval_trial import TrialRAG, Variant

    (tmp_path / "a.md").write_text("---\naccess: public\n---\n" + "Берег. " * 76)
    (tmp_path / "b.md").write_text("---\naccess: hr_only\n---\nБерег TEST_PRIVATE")
    variant = Variant(boundary=method)
    trial = TrialRAG(tmp_path, variant)
    output = trial.ask("Берег")
    assert output["sources"] == ["a.md"] and "TEST_PRIVATE" not in output["answer"]
    if method == "fixed":
        assert output == RAG(tmp_path).ask("Берег")
    monkeypatch.setattr(llm, "BASE_URL", "https://network.invalid")
    with pytest.raises(ValueError, match="offline"):
        trial.ask("Берег")


def test_table_search_uses_header_and_row_but_display_uses_original(tmp_path: Path):
    from eval.retrieval_trial import TrialRAG, Variant

    content = "Ставки\n| Вид | Число |\n| --- | --- |\n| Сова | 4 |\n| Снегирь | 9 |"
    (tmp_path / "birds.md").write_text("---\naccess: public\n---\n" + content)
    records: list[Observation] = []
    result = TrialRAG(tmp_path, Variant(boundary="tables"), observe=records.append).ask("Снегирь Число")
    snapshot = records[0].snapshot
    assert snapshot is not None
    first = snapshot.selected[0]
    assert content.startswith(first.text, first.start) and "Снегирь" in first.text
    assert "Снегирь | 9" in result["answer"] and result["answer"].count("Число") == 1


def test_old_literal_ranks_are_distinct_from_evidence_checks():
    from eval.historical import literal_rank

    assert literal_rank("Белая птица", "Белая  птица", [(4, "Белая\nптица")]) == (True, 4)
    assert literal_rank("Белая птица", "Птица", [(1, "Птица")]) == (False, None)
    table = "| Вид | Вес |\n| --- | --- |\n| Сова | 77 |"
    assert literal_rank("77", table, [(1, "77 |")]) == (True, None)
    assert literal_rank("77", table, [(2, "| Сова | 77 |")]) == (True, 2)


def test_experiment_retains_no_text_in_serialized_result(tmp_path):
    import json

    from eval.retrieval_trial import Series, Variant, experiment

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "fixture.md").write_text("---\naccess: public\n---\nTEST_TOPIC TEST_RECORD")
    (docs / "hidden.md").write_text("---\naccess: hr_only\n---\nTEST_TOPIC TEST_PRIVATE")
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps(dict(question="TEST_TOPIC", acl="public",
                                          gold_source="fixture.md", evidence=["TEST_RECORD"],
                                          expected="TEST_RECORD")) + "\n")
    result = experiment(docs, questions, Variant())
    raw = result.model_dump_json()
    assert "TEST_" not in raw and ".md" not in raw
    assert Series.model_validate_json(raw) == result
    assert result.rows[0].trial.block.whole is True
    assert result.rows[0].evidence_rank == 1 and result.rows[0].covered == {1: 1, 3: 1, 10: 1}
    assert result.rows[0].literal_rank is None and result.rows[0].literal_labeled is False
