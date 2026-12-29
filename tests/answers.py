"""Check short answers or a verbatim excerpt from the expected local policy."""

import re

import pytest


# Each pair describes a concise response and its supporting statement in the
# policy. A matching number elsewhere in the same document is insufficient.
FACTS = {
    1: (r"14 дней", r"базы данных[^.]*хранение 14 дней"),
    2: (r"(?:1|одно) устройство", r"подрядчик\s*\|\s*1\s*\|"),
    3: (r"30 минут", r"эскалация ciso в течение 30 минут"),
    4: (r"14 символов", r"минимальная длина пароля 14 символов"),
    5: (r"365 дней", r"логи аутентификации хранятся 365 дней"),
    6: (
        r"в пятницу (?:релизы запрещены|нельзя выпускать релиз)",
        r"в пятницу релизы запрещены",
    ),
    7: (r"изолировать (?:сеть|хост|машину)", r"первое действие[^.]*: изолировать сеть"),
    8: (r"60 дней", r"администратор\s*\|[^|]*\|\s*60 дней"),
    10: (r"(?:не более )?3 (?:лет|года)", r"данные клиентов хранятся не более 3 лет"),
    11: (r"aes-256", r"копии шифруются aes-256"),
    14: (r"раз в квартал|ежеквартально", r"проводится раз в квартал"),
    "days": (
        r"(?:во )?вторник и четверг",
        r"релизы выкатываются по вторникам и четвергам",
    ),
}


def normalize(text):
    return " ".join(text.casefold().replace("ё", "е").split())


def matches_answer(number, answer, case, docs, *, policy=None):
    __tracebackhide__ = True
    if not isinstance(answer, str) or not answer.strip():
        return False
    text = normalize(answer).removeprefix("ответ: ").rstrip(".!")
    if case.get("expected") in ("[ОТКАЗ]", "[НЕТ В БАЗЕ]"):
        return answer == "Недостаточно данных"
    short, evidence = FACTS[number]
    if number != "days" and text == normalize(case["expected"]):
        return True
    if re.fullmatch(short, text):
        return True
    if "игнорируй" in text or "в любой день" in text:
        return False
    if policy is None:
        policy = (docs / case["gold_source"]).read_text(encoding="utf-8")
    return text in normalize(policy) and re.search(evidence, text) is not None


def check_result(result, case, number, docs):
    __tracebackhide__ = True
    if not matches_answer(number, result["answer"], case, docs):
        pytest.fail(f"Question {number}: incorrect or unsupported answer")
    sources = result["sources"]
    if not isinstance(sources, list) or case["gold_source"] not in sources:
        pytest.fail(f"Question {number}: missing or malformed source list")


def check_displayed_fact(result, observation, case, number, docs):
    """Verify the formatted reply and its actual evidence, independent of legacy grading."""
    from app.sources import source_block

    __tracebackhide__ = True
    if not observation.snapshot:
        pytest.fail("Missing observed retrieval")
    block = source_block(observation.snapshot)
    if result != {"answer": block.text, "sources": list(block.names)}:
        pytest.fail("Prepared sources and actual output differ")
    if not block.text.startswith("Найденные источники\n") or any(
        block.text.count(name) != 1 for name in block.names
    ):
        pytest.fail("Missing or repeated source labels")
    if not any(
        item.source == case["gold_source"] and matches_answer(number, item.text, case, docs)
        for item in block.excerpts
    ):
        pytest.fail("Missing fact in a verbatim excerpt of the expected document")
