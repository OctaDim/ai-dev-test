import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from eval.lemmatization import Answers, Example, measure, tokenizer


def test_automatic_tokens_share_filter_and_preserve_identifiers() -> None:
    def analyze(word: str) -> str | None:
        return {"возле": None, "озёр": "озеро"}.get(word, word)

    text = "Возле озёр, P42"
    assert tokenizer(analyze, lemma=False)(text) == ["озер", "p42"]
    assert tokenizer(analyze, lemma=True)(text) == ["озеро", "p42"]


def test_sentence_and_source_are_distinct_and_no_match_abstains() -> None:
    rows = [
        Example(id=1, title="a", context="Сосна растёт в лесу. Кедр растёт на склоне.",
                question="Где сосна растёт?", answers=Answers(text=["в лесу"], answer_start=[13])),
        Example(id=2, title="a", context="Сосна растёт в лесу. Кедр растёт на склоне.",
                question="Сосна растёт или кедр?", answers=Answers(text=["на склоне"], answer_start=[33])),
        Example(id=3, title="b", context="Парк открыт.", question="Когда закрывается зоопарк?",
                answers=Answers(text=["открыт"], answer_start=[5])),
    ]
    stats = measure(rows, tokenizer(lambda w: w, lemma=False))
    assert stats["questions"] == 3
    assert stats["source"] == 2
    assert stats["answered"] == 2
    assert stats["supported"] == 1


def test_binary_frequency_prefers_distinct_matches() -> None:
    row = Example(id=1, title="a", context="Архив архив архив архив. Архив закрыт.",
                  question="Архив закрыт?", answers=Answers(text=["закрыт"], answer_start=[31]))
    words = tokenizer(lambda word: word, lemma=False)
    assert measure([row], words)["supported"] == 0
    assert measure([row], words, binary=True)["supported"] == 1


def test_absent_evaluation_excludes_answers_found_elsewhere() -> None:
    # Only the first context hashes into the excluded partition.
    rows = [
        Example(id=1, title="a", context="Зал закрыт.", question="Зал закрыт?",
                answers=Answers(text=["закрыт"], answer_start=[4])),
        Example(id=2, title="b", context="Парк открыт.", question="Когда открыт парк?",
                answers=Answers(text=["открыт"], answer_start=[5])),
    ]
    words = tokenizer(lambda w: w, lemma=False)
    stats = measure(rows, words, absent=True)
    assert stats["questions"] == 1 and stats["answered"] == 0
    rows[1].context = "Парк закрыт."
    rows[1].answers = Answers(text=["закрыт"], answer_start=[5])
    assert measure(rows, words, absent=True)["questions"] == 0


def test_two_thirds_counts_distinct_terms_and_requires_two_matches() -> None:
    row = Example(id=1, title="a", context="Зал закрыт.", question="Сегодня зал зал закрыт?",
                  answers=Answers(text=["закрыт"], answer_start=[4]))
    words = tokenizer(lambda word: word, lemma=False)
    assert measure([row], words)["strict_supported"] == 1
    row.question = "Сегодня зал закрыт вечером?"
    assert measure([row], words)["strict_answered"] == 0
    row.question = "Зал?"
    assert measure([row], words)["strict_answered"] == 0


def test_offline_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    # Standard CI needs no morphological dictionary. Stand in only for the parser.
    def parse(word: str) -> list[SimpleNamespace]:
        pos = "PREP" if word == "на" else "NOUN"
        return [SimpleNamespace(tag=SimpleNamespace(POS=pos), normal_form=word.rstrip("ы"))]

    parser = SimpleNamespace(parse=parse)
    monkeypatch.setitem(sys.modules, "pymorphy3", SimpleNamespace(MorphAnalyzer=lambda: parser))
    row = Example(id=1, title="a", context="Зал закрыт.", question="Залы закрыты на ремонт?",
                  answers=Answers(text=["закрыт"], answer_start=[4]))
    path = tmp_path / "data.jsonl"
    path.write_text(row.model_dump_json(), encoding="utf-8")
    script = Path("eval/lemmatization.py")
    monkeypatch.setattr(sys, "argv", [str(script), str(path)])
    runpy.run_path(str(script), run_name="__main__")
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 12
    assert "'supported': 0" in lines[0]
    assert "'supported': 1" in lines[8]
    assert "'strict_supported': 1" in lines[8]
    assert row.question not in "".join(lines)
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValidationError):
        runpy.run_path(str(script), run_name="__main__")
