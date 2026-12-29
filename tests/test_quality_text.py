"""Synthetic inputs for the text-only checks of saved answers."""
import math

import pytest
from pydantic import ValidationError

from eval import quality_text
from eval.quality_text import Corpus, TextLabels, units


def check(number, reference, *parts, **kwargs):
    return Corpus([parts]).measure(number, reference, parts, **kwargs)


def test_segment_preserves_sentences_and_table_scope():
    text = (
        "# Перевалка\nНачало в 9:30. Повтор в 15:30!\n\n"
        "| Товар | Срок, дни |\n| --- | ---: |\n| Песок | 3 |\n| Глина | 5 |\n"
        "Время местное."
    )
    first, second, sand, clay, last = units((text,))
    assert first == "# Перевалка\nНачало в 9:30."
    assert second == "Повтор в 15:30!"
    assert "Срок, дни" in sand and "Песок" in sand and "Глина" not in sand
    assert "Срок, дни" in clay and "Глина" in clay and "Песок" not in clay
    assert last == "Время местное."


@pytest.mark.parametrize("reference,answer,matched", [
    ("15", "115", 0),
    ("15", "15,1", 0),
    ("15", "15:20", 0),
    ("15:20", "В 15:20.", 1),
    ("9:00", "К 09:00.", 1),
    ("15 и 18", "от пятнадцати до восемнадцати", 1),
    ("15 и 18", "15", 0),
    ("25", "BM25 или SHA-25", 0),
    ("25", "сто двадцать пять", 0),
    ("две", "Не более 2.", 1),
    ("2,5", "2.50", 1),
    ("-5", "5", 0),
    ("3", "До 3%", 1),
    ("1000", "1 000 единиц", 1),
    ("1", "1 000 единиц", 0),
    ("1000", "одна тысяча", 1),
    ("1250", "тысяча двести пятьдесят", 1),
    ("5", "пять тысяч", 0),
    ("9:30", "В девять часов тридцать минут.", 1),
    ("9:30", "Девять часов. Ремонт тридцать минут.", 0),
])
def test_all_numbers_must_match_complete_values(reference, answer, matched):
    assert check(14, reference, answer) == (matched, 1)


def test_number_absent_and_explicit_labels():
    assert check(14, "SHA-256", "256") is None
    assert check(14, "Алгоритм BM25", "25") is None
    assert check(14, "2 и 5", "5", labels=TextLabels(numbers=("5",))) == (1, 1)
    assert check(14, "2", "2", labels=TextLabels(numbers=())) is None
    with pytest.raises(ValidationError):
        TextLabels.model_validate({"quantities": (("1", ""),)})
    with pytest.raises(ValidationError):
        TextLabels.model_validate({"numbers": ("abc",)})


def test_quantity_is_attached_to_its_unit_or_header():
    ref = "Три часа и 8 минут"
    assert check(15, ref, "3 ч 8 мин") == (1, 1)
    assert check(15, ref, "3 мин 8 ч") == (0, 1)
    assert check(15, ref, "3", "ч 8 мин") == (0, 1)
    assert check(15, ref, "Часы | Минуты\n--- | ---\n3 | 8") == (1, 1)
    assert check(15, ref, "Часы | Минуты\n--- | ---\n8 | 3") == (0, 1)
    assert check(15, "3 рабочих дня", "три календарных дня") == (0, 1)
    assert check(15, "3 рабочих дня", "три рабочих дня") == (1, 1)
    assert check(15, "3 дня", "3.\nДня не хватит.") == (0, 1)
    assert check(15, "3 дня", "3\nДня не хватит.") == (0, 1)
    assert check(15, "3 килограмма", "3кг") == (1, 1)
    assert check(15, "3 кг", "3 | дни\n---|---\n5 | кг") == (0, 1)
    assert check(15, "В 7:00", "7 часов") is None
    label = TextLabels(quantities=(("3", "пакета"),))
    assert check(15, "3 пакета", "три пакета", labels=label) == (1, 1)
    assert check(15, "3 пакета", "три пакетами", labels=label) == (0, 1)


def test_negation_requires_explicit_words_and_repetition():
    ref = "Не брать без записи"
    assert check(16, ref, "НЕ бери без пропуска.") == (1, 1)
    assert check(16, ref, "Безопасность неизвестна") == (0, 1)
    assert check(16, ref, "Не брать.") == (0, 1)
    assert check(16, "Не ждать, не брать.", "Не ждать.") == (0, 1)
    assert check(16, "Безопасность", "без") is None
    assert check(16, "не", "НЕ_ГОДЕН не3") == (0, 1)
    assert check(16, "Запрещено", "запрещено", labels=TextLabels(
        negations=("запрещено",),
    )) == (1, 1)


def test_verbatim_phrases_do_not_span_passages():
    assert check(17, "Ёж!", "Это Ёж!") == (1, 1)
    assert check(17, "Ёж!", "Это еж!") == (0, 1)
    assert check(17, "Малый сад", "Малый", "сад") == (0, 1)
    assert check(18, "Ёж, ёж и сад", "еж", "сад сад") == (2, 4)


def test_lemma_coverage_never_substitutes_a_different_method():
    assert check(20, "дом", "дом") is None
    assert check(20, "дом", "сады", lemmatize={"дом": "дом"}.get) is None
    forms = {"дом": "дом", "дома": "дом", "сады": "сад", "сад": "сад"}
    assert check(20, "Дом дома сад", "дома сады", lemmatize=forms.get) == (2, 3)


def test_installed_russian_dictionary_and_short_answers():
    lemmatize = quality_text.russian_lemmatizer()
    assert lemmatize is not None
    assert lemmatize("елки") == "елка"
    assert lemmatize("люди") == "человек"
    assert lemmatize("в") == "в"
    assert lemmatize("") is None
    assert check(20, "Человек с ковшом", "Люди с ковшами", lemmatize=lemmatize) == (3, 3)
    assert check(20, "дома дома ёлки", "дом", lemmatize=lemmatize) == (1, 3)
    assert check(20, "парк", lemmatize=lemmatize) == (0, 1)


@pytest.mark.parametrize("missing", ["pymorphy3", "pymorphy3_dicts_ru"])
def test_dictionary_or_library_unavailable(monkeypatch, missing):
    from importlib import import_module

    def load(name):
        if name == missing:
            raise ModuleNotFoundError
        return import_module(name)

    monkeypatch.setattr(quality_text, "import_module", load)
    assert quality_text.russian_lemmatizer() is None
    assert check(18, "парк", "парк") == (1, 1)


def test_unreadable_dictionary_data(monkeypatch, tmp_path):
    from importlib import import_module

    module = import_module("pymorphy3_dicts_ru")
    monkeypatch.setattr(module, "get_path", lambda: str(tmp_path / "unavailable"))
    assert quality_text.russian_lemmatizer() is None


@pytest.mark.parametrize("number", [14, 15, 16, 17, 18, 20, 22, 23, 24, 25])
def test_refusal_is_zero_not_omitted(number):
    kwargs = {"lemmatize": str.lower} if number == 20 else {}
    assert check(number, "Не позже 3 дней", **kwargs) == (0, 4 if number in (18, 20) else 1)


@pytest.mark.parametrize("number", [18, 20, 22, 23, 24, 25])
def test_empty_normalized_reference_is_missing(number):
    assert check(number, "…", "Есть текст.") is None


@pytest.mark.parametrize("number", [22, 24, 25])
def test_cosines_and_rouge_use_best_sentence(number):
    assert check(number, "Синий лёд", "Тишина. СИНИЙ лед. Закат.") == pytest.approx((1, 1))
    assert check(number, "лёд", "вода") == (0, 1)


def test_corpus_idf_unique_units_and_query_term_multiplicity():
    corpus = Corpus([("хлеб соль. Хлеб.",), ("Хлеб.",)])
    weight = 1 + math.log(3 / 2)
    assert corpus.measure(22, "хлеб", ("хлеб соль.",)) == pytest.approx((
        1 / math.sqrt(1 + weight ** 2), 1,
    ))
    expected = math.log(1 + 0.5 / 2.5) * 2.2 / (1 + 1.2 * (0.25 + 0.75 / 1.5))
    assert corpus.measure(23, "хлеб хлеб", ("Хлеб.",)) == pytest.approx((2 * expected, 1))


def test_ngrams_have_word_boundaries_and_rouge_uses_lcs():
    # For each two-letter word the padded 3-grams and 4-gram occur once.
    assert check(24, "АБ", "АБ ВГ") == pytest.approx((1 / math.sqrt(2), 1))
    assert check(25, "час день час", "День час час") == pytest.approx((2 / 3, 1))


def test_inputs_are_strict_and_unknown_metric_rejected():
    with pytest.raises(ValidationError):
        units(("a", 1))
    with pytest.raises(ValueError):
        check(1000, "тест", "тест")
