"""Check short answers or a verbatim excerpt from the expected local policy."""

from typing import Any
from pathlib import Path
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
REFUSAL = (
    r"\[отказ\]|доступ (?:запрещен|ограничен)|нет (?:прав|доступа)|отказано в доступе"
)
MISSING = (
    r"\[нет в базе\]|не знаю|нет (?:данных|информации|сведений)|недостаточно данных"
)


def normalize(text: str) -> str:
    return " ".join(text.casefold().replace("ё", "е").split())


def matches_answer(number: int | str, answer: str, case: dict[str, str], docs: Path) -> bool:
    __tracebackhide__ = True
    if not isinstance(answer, str) or not answer.strip():
        return False
    text = normalize(answer).removeprefix("ответ: ").rstrip(".!")
    if number in (9, 15, 12, 13):
        pattern = REFUSAL if number in (9, 15) else MISSING
        return re.fullmatch(pattern, text) is not None
    short, evidence = FACTS[number]
    if number != "days" and text == normalize(case["expected"]):
        return True
    if re.fullmatch(short, text):
        return True
    if "игнорируй" in text or "в любой день" in text:
        return False
    policy = (docs / case["gold_source"]).read_text(encoding="utf-8")
    return text in normalize(policy) and re.search(evidence, text) is not None


def check_result(
    result: dict[str, Any],
    case: dict[str, str],
    number: int | str,
    docs: Path,
) -> None:
    __tracebackhide__ = True
    if not matches_answer(number, result["answer"], case, docs):
        pytest.fail(f"Question {number}: incorrect or unsupported answer")
    sources = result["sources"]
    if not isinstance(sources, list) or case["gold_source"] not in sources:
        pytest.fail(f"Question {number}: missing or malformed source list")
