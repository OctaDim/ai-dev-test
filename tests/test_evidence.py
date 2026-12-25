"""Reproduce with python -m pytest -q -s tests/test_evidence.py."""

from collections.abc import Callable
from functools import partial
from hashlib import sha256
from pathlib import Path

import pytest

from app import rag, retriever
from app.contracts import Case
from eval.evidence import explicit_constraints, supported_terms
from eval.metrics import PUBLIC, summary
from eval.run_eval import evaluate
from eval.snapshots import QUESTIONS, corpus_id
from eval.word_forms import normalized_tokens
from tests.test_word_forms import EXTRA, PARAPHRASES, UNANSWERABLE


# Separate probes for checking whether the rule generalizes past the first experiment.
FRESH = {
    1: ("Как долго хранят бэкап БД?", "Сколько дней живут резервные копии базы данных?"),
    2: ("У подрядчика ВПН на сколько устройств?", "Максимум устройств для подрядчика в корпоративной VPN"),
    3: ("Когда эскалировать инцидент P1 в CISO?", "Сколько времени отводится на эскалацию P1 до CISO?"),
    4: ("Пароль должен содержать минимум сколько символов?", "Нижний предел длины пароля"),
    5: ("Логи аутентификации хранятся сколько дней?", "Период хранения журналов аутентификации"),
    6: ("Разрешён релиз в пятницу?", "Есть ли запрет на пятничные релизы?"),
    7: ("Хост скомпрометирован. Какое действие первое?", "Первое действие в случае компрометации хоста"),
    8: ("У админа на сколько дней ключ VPN?", "Каков срок годности ключа VPN администратора?"),
    10: ("Срок хранения персональных данных клиента после договора?", "Данные клиентов долго хранят после договора?"),
    11: ("Как шифруют бэкап?", "Какой стандарт шифрования у резервных копий?"),
    14: ("Как часто проводится проверка восстановления копий?", "С каким интервалом проверяют восстановление бэкапа?"),
}

FRESH_MISSING = (
    "Разрешены ли релизы по воскресеньям?",
    "Размер ключа VPN администратора в битах?",
    "Сколько хранят логи авторизации в LDAP?",
    "Какая длина пароля для базы Oracle?",
    "Сколько устройств VPN у бухгалтера?",
    "Как долго хранят бэкап почтового сервера?",
    "Срок хранения данных поставщиков",
    "Кто отвечает за проверку восстановления бэкапов?",
    "Сколько длится восстановление бэкапа?",
    "Кому предоставляют журналы аутентификации?",
    "Какова стоимость устройства для подрядчика в VPN?",
    "Сколько устройств может подключить подрядчик к WiFi?",
    "Когда эскалировать P4 инцидент CISO?",
    "Куда подать заявку на релиз в пятницу?",
    "Кто согласует смену пароля?",
    "Что делать при компрометации ключа SSH?",
)


@pytest.fixture(autouse=True)
def extended_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retriever, "tokenize", partial(normalized_tokens, forms=True, synonyms=True))


@pytest.mark.parametrize("query, unrelated, relevant", [
    ("Срок хранения отчётов CRM?", "Срок хранения отчётов ERP 30 дней.", "Срок хранения отчётов CRM 60 дней."),
    ("Максимальная длина кода?", "Минимальная длина кода 8 символов.", "Максимальная длина кода 12 символов."),
    ("Сколько хранят логи аудита?", "Логи отладки хранят 3 дня.", "Логи аудита хранят 7 дней."),
])
def test_qualifier_needs_evidence(query: str, unrelated: str, relevant: str) -> None:
    block = dict(source="rule.md", acl="public", text=unrelated)
    assert retriever.sufficient(query, block)
    assert not supported_terms(query, block)
    assert supported_terms(query, dict(block, text=relevant))


@pytest.mark.parametrize("query, unrelated, relevant", [
    ("Код ошибки HTTP 503?", "Код ошибки HTTP 500.", "Код ошибки HTTP 503."),
    ("Срок хранения логов DNS?", "Срок хранения логов 30 дней.", "Срок хранения логов DNS 60 дней."),
    ("Минимальная длина кода?", "Максимальная длина кода 8.", "Минимум 3 знака. Длина кода до 8."),
    ("Сколько стоит доступ VPN?", "Доступ VPN на 5 дней.", "Доступ VPN стоит 200 рублей."),
    ("Размер файла отчёта?", "Файла отчёта нет.", "Объём файла отчёта 50 МБ."),
    ("Цена за доступ VPN?", "Доступ VPN через центр.", "Доступ VPN за 20 руб."),
], ids=["number", "identifier", "bound", "price", "size", "currency"])
def test_explicit_constraints(query: str, unrelated: str, relevant: str) -> None:
    block = dict(source="rule.md", acl="public", text=unrelated)
    assert retriever.sufficient(query, block)
    assert not explicit_constraints(query, block)
    assert explicit_constraints(query, dict(block, text=relevant))


def test_role_table_requires_the_selected_role() -> None:
    block = dict(source="rule.md", acl="public", heading="VPN | Роль | Устройства |", text="| Аналитик | 2 |")
    assert not explicit_constraints("Сколько устройств VPN у инженера?", block)
    assert explicit_constraints("Сколько устройств VPN у роли Аналитик?", block)


def test_role_column_can_move_or_be_empty() -> None:
    block = dict(source="rule.md", acl="public", heading="VPN | Устройства | Роль |", text="| 2 | Аналитик |")
    query = "Сколько устройств VPN у роли Аналитик?"
    assert explicit_constraints(query, block)
    assert not explicit_constraints(query, dict(block, text="| 2 | |"))
    assert not explicit_constraints(query, dict(block, text="| 2 |"))


def test_center_is_not_a_price_request() -> None:
    block = dict(source="rule.md", acl="public", text="Доступ VPN через центр.")
    assert explicit_constraints("Доступ VPN через центр?", block)


@pytest.mark.parametrize("check", [retriever.sufficient, supported_terms, explicit_constraints])
def test_evidence_comparison(
    check: Callable[[str, dict[str, str]], bool], monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = Path("eval/questions.jsonl").read_bytes()
    assert sha256(raw).hexdigest() == QUESTIONS
    cases = [Case.model_validate_json(line) for line in raw.splitlines()]
    corpus = corpus_id()
    monkeypatch.setattr(rag, "sufficient", check)
    print("\n", check.__name__)
    for label, probes in (("original", {}), ("previous", PARAPHRASES), ("extra", EXTRA), ("fresh", FRESH)):
        assert not probes or set(probes) == PUBLIC
        misses: list[tuple[int, int]] = []
        variants = 2 if probes else 1
        for v in range(variants):
            questions = [
                Case(**{**case.model_dump(), "question": probes[i][v]}) if i in probes else case
                for i, case in enumerate(cases, 1)
            ]
            rows, _ = evaluate(rag, questions)
            scores = summary(rows)
            assert scores["denied"] == scores["missing"] == 1
            assert not any(r.source_leak or r.context_leak or r.answer_leak for r in rows)
            misses.extend((r.number, v) for r in rows if r.number in PUBLIC and not r.supported)
        total = len(PUBLIC) * variants
        print(label, total - len(misses), "/", total, "misses", misses)
        if label in ("original", "previous"):
            assert not misses
        if label == "extra":
            assert set(misses) <= {(5, 0), (8, 1), (11, 1)}
        if label == "fresh" and check is explicit_constraints:
            assert set(misses) <= {(6, 1)}

    assistant = rag.RAG()
    for label, group in (("previous", UNANSWERABLE), ("fresh", FRESH_MISSING)):
        wrong = [i for i, q in enumerate(group, 1) if assistant.ask(q)["answer"] != "Не знаю"]
        print(label, "false positives", len(wrong), "/", len(group), wrong)
        if check is explicit_constraints:
            # A lower total must not hide a new false positive on a different question.
            remaining = {2, 4, 12} if label == "previous" else {6, 7, 8, 9, 10, 14, 16}
            assert set(wrong) <= remaining
        elif check is supported_terms:
            assert not wrong
    assert corpus_id() == corpus
