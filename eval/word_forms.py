"""Offline experiment extending the existing TF-IDF tokenizer."""

from app.retriever import tokenize


# Exact forms only. Leave unknown words and existing domain stems alone.
FORMS = {
    form: lemma
    for lemma, variants in {
        "длина": "длины длине длину длиной",
        "символ": "символа символов символы символами",
        "знак": "знака знаков знаки знаками",
        "лог": "логи лога логов логам логами",
        "журнал": "журналы журнала журналов журналам журналами",
        "хост": "хоста хосту хостом хосте хосты хостов",
        "машина": "машины машине машину машиной машин",
        "действие": "действия действий действием действии",
        "первый": "первая первое первые первым первую",
        "шаг": "шага шаги шагов шагом",
        "девайс": "девайса девайсов девайсы",
        "админ": "админа админу админы админов",
        "выкладка": "выкладки выкладку выкладке выкладкой",
        "выпуск": "выпуска выпуску выпуски выпусков",
        "зашифрован": "зашифровано зашифрована зашифрованы",
        "скомпрометирован": "скомпрометирована скомпрометировано скомпрометированы",
    }.items()
    for form in variants.split()
}

# Values use the same vocabulary as the existing tokenizer and sufficient().
SYNONYMS = {
    "впн": "vpn",
    "админ": "администратор",
    "девайс": "устройств",
    "знак": "символ",
    "журнал": "лог",
    "машина": "хост",
    "шаг": "действие",
    "выкладка": "релиз",
    "выпуск": "релиз",
    "зашифрован": "шифр",
    "скомпрометирован": "компрометац",
}


def normalized_tokens(text: str, *, forms: bool, synonyms: bool) -> list[str]:
    words = tokenize(text)
    if forms:
        words = [FORMS.get(word, word) for word in words]
    if synonyms:
        words = [SYNONYMS.get(word, word) for word in words]
    return words
