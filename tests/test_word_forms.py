"""Paired offline experiment. Run python -m pytest -q -s tests/test_word_forms.py."""

from functools import partial
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import pytest

from app import rag, retriever
from app.contracts import Case
from eval.metrics import PUBLIC, summary
from eval.run_eval import evaluate
from eval.snapshots import QUESTIONS, corpus_id
from eval.word_forms import normalized_tokens


# Same cases and order as the BM25 experiment (29f08ff).
PARAPHRASES = {
    1: ("Сколько хранятся бэкапы БД?", "Срок хранения резервных копий баз данных"),
    2: ("Лимит устройств VPN для подрядчика", "Сколько устройств разрешено подрядчику в VPN?"),
    3: ("P1: срок эскалации до CISO?", "За какое время нужно уведомить CISO об инциденте P1?"),
    4: ("Минимум символов в пароле?", "Какой длины должен быть пароль?"),
    5: ("Срок хранения логов аутентификации", "Как долго сохраняют журналы аутентификации?"),
    6: ("Разрешены ли релизы по пятницам?", "В пятницу можно выпустить релиз?"),
    7: ("Что делать сначала при компрометации хоста?", "Хост скомпрометирован. Первый шаг?"),
    8: ("Срок действия VPN-ключа администратора", "На сколько выдают ключ VPN администратору?"),
    10: ("Срок хранения данных клиентов", "Как долго после окончания договора хранят данные клиента?"),
    11: ("Чем шифруют резервные копии?", "Какое шифрование используется для бэкапов?"),
    14: ("Периодичность проверки восстановления из копий", "Как часто тестируют восстановление бэкапов?"),
}

# Additional probes, scored separately from the previously observed cases.
EXTRA = {
    1: ("Срок хранения бэкапа базы данных", "На какое время сохраняют резервную копию БД?"),
    2: ("Сколько девайсов доступно подрядчику в ВПН?", "Ограничение на устройства VPN для подрядчиков"),
    3: ("Когда сообщать CISO о критичном инциденте P1?", "Дедлайн эскалации инцидента уровня P1 до CISO"),
    4: ("Сколько знаков должно быть в пароле?", "Требования к длине паролей"),
    5: ("Сколько держат логи входа?", "Как долго доступен журнал аутентификации?"),
    6: ("Допустима ли выкладка по пятницам?", "Разрешается выпуск в пятницу?"),
    7: ("С чего начать при компрометации машины?", "Порядок действий при подозрении на компрометацию хоста"),
    8: ("На какой период действует ключ ВПН у админа?", "Через сколько истекает VPN-ключ администратора?"),
    10: ("Сколько времени сохраняют сведения о клиентах после расторжения договора?",
         "Сколько держат клиентские данные после завершения контракта?"),
    11: ("Как зашифрованы резервные копии?", "Чем защищён бэкап при хранении, какой шифр?"),
    14: ("Как часто проверяют, что бэкап можно восстановить?", "Частота тестов восстановления резервных копий"),
}

# No policy in the local corpus answers these questions.
UNANSWERABLE = (
    "Какая максимальная длина пароля?",
    "Какая длина пароля у гостя?",
    "Как часто меняют мастер-пароль менеджера паролей?",
    "Сколько хранят журналы печати?",
    "Каков срок хранения логов DNS?",
    "Какой размер у резервной копии БД?",
    "Каким алгоритмом шифруют почту?",
    "Сколько устройств VPN разрешено стажёру?",
    "Когда истекает ключ API у админа?",
    "Какой срок у трудового договора?",
    "Возможна ли выкладка в субботу?",
    "Какой шаг при поломке хоста?",
    "Сколько стоит лицензия ВПН для подрядчика?",
    "Какой срок хранения записей с камер?",
    "Когда проводят тесты производительности БД?",
    "Как узнать адрес хоста?",
)


def test_forms_and_synonyms_are_independent() -> None:
    text = "Длине пароля ВПН"
    assert normalized_tokens(text, forms=True, synonyms=False) == ["длина", "парол", "впн"]
    assert normalized_tokens(text, forms=False, synonyms=True) == ["длине", "парол", "vpn"]
    assert normalized_tokens("", forms=True, synonyms=True) == []
    assert normalized_tokens("хостинг", forms=True, synonyms=True) == ["хостинг"]


def test_joint_normalization_matches_policy_without_changing_evidence(tmp_path: Path) -> None:
    rule = "Логи аутентификации хранятся 90 дней."
    (tmp_path / "policy.md").write_text("Доступ: public\n" + rule, encoding="utf-8")
    question = "Сколько дней доступен журнал аутентификации?"
    tokenize = partial(normalized_tokens, forms=True, synonyms=True)
    with patch.object(retriever, "tokenize", tokenize):
        assert rag.RAG(tmp_path).ask(question)["answer"] == rule


@pytest.mark.parametrize("mode, forms, synonyms", [
    ("baseline", False, False),
    ("forms", True, False),
    ("synonyms", False, True),
    ("both", True, True),
    ("ranking-only", True, True),
    ("validation-only", True, True),
    ("forms-check", True, True),
])
def test_offline_comparison(mode: str, forms: bool, synonyms: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = Path("eval/questions.jsonl").read_bytes()
    assert sha256(raw).hexdigest() == QUESTIONS
    cases = [Case.model_validate_json(line) for line in raw.splitlines()]
    assert set(PARAPHRASES) == set(EXTRA) == PUBLIC
    corpus = corpus_id()
    original = retriever.tokenize
    extended = partial(normalized_tokens, forms=forms, synonyms=synonyms)
    checks = {
        "ranking-only": original,
        "validation-only": extended,
        "forms-check": partial(normalized_tokens, forms=True, synonyms=False),
    }

    # Search and sufficient() normally share one tokenizer. Separate them for the controls.
    def check(query: str, block: dict[str, str]) -> bool:
        with patch.object(retriever, "tokenize", checks[mode]):
            return retriever.sufficient(query, block)

    if mode in checks:
        monkeypatch.setattr(rag, "sufficient", check)
    if mode not in ("baseline", "validation-only"):
        monkeypatch.setattr(retriever, "tokenize", extended)

    print(f"\n{mode}")
    for label, probes in (("original", {}), ("previous", PARAPHRASES), ("extra", EXTRA)):
        failed: list[tuple[int, int]] = []
        hits = 0
        variants = 2 if probes else 1
        for variant in range(variants):
            questions = [
                Case(**{**case.model_dump(), "question": probes[i][variant]})
                if i in probes else case
                for i, case in enumerate(cases, 1)
            ]
            rows, _ = evaluate(rag, questions)
            scores = summary(rows)
            assert scores["denied"] == scores["missing"] == 1
            assert not any(r.source_leak or r.context_leak or r.answer_leak for r in rows)
            hits += sum(r.rank == 1 for r in rows if r.number in PUBLIC)
            failed.extend((r.number, variant) for r in rows if r.number in PUBLIC and not r.supported)
        if not probes:
            assert not failed
        total = len(PUBLIC) * variants
        print(label, "hit1", hits, "supported", total - len(failed), "/", total, "misses", failed)
    assistant = rag.RAG()
    false_positives = [
        i for i, query in enumerate(UNANSWERABLE, 1)
        if assistant.ask(query)["answer"] != "Не знаю"
    ]
    print("false positives", len(false_positives), "/", len(UNANSWERABLE), false_positives)
    assert corpus_id() == corpus
