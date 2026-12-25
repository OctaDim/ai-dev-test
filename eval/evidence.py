"""Offline checks for TF-IDF candidates with extended normalization."""

import re

from app import retriever


# These constraints apply to the top passage only. A familiar topic cannot
# substitute for the requested identifier, bound, measurement or table row.
MEASUREMENTS = (
    (r"\bминим\w*", r"\bминим\w*|\bне менее\b"),
    (r"\bмаксим\w*", r"\bмаксим\w*|\bне более\b"),
    (r"\b(?:цен[аыуе]|стоимост[ьи]|сколько стоит)\b",
     r"\b(?:руб|рублей|рубля|рубль|usd|eur|бесплатн\w*)\b|[₽$€]"),
    (r"\b(?:размер\w*|объем\w*)\b",
     r"\b(?:[кмгт]б|[kmgt]b|[кмгт]?байт\w*|бит(?:а|ах|ов)?)\b"),
)


def explicit_constraints(query: str, block: dict[str, str]) -> bool:
    if not retriever.sufficient(query, block):
        return False
    text = retriever.passage(block)
    normalized = query.casefold().replace("ё", "е")
    identifiers = set(re.findall(r"\b\w*[a-z0-9]\w*\b", normalized))
    if not identifiers <= set(re.findall(r"\w+", text.casefold())):
        return False
    for request, evidence in MEASUREMENTS:
        if re.search(request, normalized) and not re.search(evidence, text, re.I):
            return False
    # public_blocks prefixes the table header with the section title.
    columns = [c.strip().casefold() for c in block.get("heading", "").split("|")[1:]]
    if "роль" in columns:
        cells = block["text"].split("|")[1:]
        index = columns.index("роль")
        role = set(retriever.tokenize(cells[index])) if index < len(cells) else set()
        if not role or not role <= set(retriever.tokenize(query)):
            return False
    return True


# Permit grammatical scaffolding, but require evidence for unknown qualifiers.
FUNCTION_WORDS = set(
    "во до из об чего какое каким каков должен должна должно должны быть может могут "
    "нужно разрешено разрешается допустима требования используется".split()
)

# Query wording -> concept that must occur in the passage. These alternatives
# only affect acceptance, never term frequencies or the text sent to the model.
CONCEPTS = {
    "минимум": "минимум минимальная минимальный минимальное",
    "максимум": "максимум максимальная максимальный максимальное лимит ограничение",
    "хран": "хран держат сохраняют",
    "данн": "данн сведения",
    "договора": "договора контракта",
    "окончания": "окончания завершения расторжения",
    "восстановлен": "восстановлен восстановить",
    "провер": "провер тестируют тестов",
    "релиз": "релиз выкатывать выпустить",
    "первый": "первый сначала начать",
    "действие": "действие делать",
}
CANONICAL = {word: concept for concept, words in CONCEPTS.items() for word in words.split()}


def supported_terms(query: str, block: dict[str, str]) -> bool:
    if not retriever.sufficient(query, block):
        return False
    requested = {CANONICAL.get(w, w) for w in retriever.tokenize(query)}
    evidence = {CANONICAL.get(w, w) for w in retriever.tokenize(retriever.passage(block))}
    if evidence & {"минут", "час", "квартал", "хран", "срок"}:
        evidence.update("срок период время времени дедлайн долго часто периодичность частота".split())
    if "шифр" in evidence:
        evidence.add("алгоритмом")
    if "эскал" in evidence:
        evidence.update({"сообщать", "уведомить"})
    if "критичность" in evidence:
        evidence.update({"критичном", "уровня"})
    if "первый" in evidence and "действие" in evidence:
        evidence.add("порядок")
    if "хран" in evidence:
        evidence.add("доступен")
    if "устройств" in evidence:
        evidence.update({"подключить", "доступно"})
    if "срок" in evidence and "ключ" in evidence:
        evidence.update({"действие", "действует", "выдают"})
    return requested - FUNCTION_WORDS <= evidence
