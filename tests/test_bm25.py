"""Run with python -m pytest -q -s tests/test_bm25.py for the paired results."""

from hashlib import sha256
from pathlib import Path
import re
from unittest.mock import patch

from app import rag
from app.contracts import Case
from app.ingest import load_docs
from app.retriever import Retriever, passage
from eval.bm25 import BM25
from eval.metrics import PUBLIC, RULES, normalize, summary
from eval.run_eval import evaluate
from eval.snapshots import QUESTIONS, corpus_id


# Two alternative phrasings per answerable case. Reuse its fact and source.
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


def test_length_normalization_and_stable_ties() -> None:
    long = dict(source="long.md", text="Архив документов отдела за прошлый год", acl="public")
    short = dict(source="short.md", text="Архив", acl="public")
    same = dict(short, source="same.md")
    hidden = dict(short, source="private.md", acl="hr_only")
    search = BM25([hidden, long, short, same]).search
    assert search("архив", k=1) == [short]
    assert search("архив") == [short, same, long]
    assert search("архив", k=0) == []
    assert not search("отпуск")
    assert not BM25([]).search("архив")
    assert not BM25([dict(short, text="?!")]).search("архив")


def test_repetition_does_not_outweigh_two_matching_terms() -> None:
    repeated = dict(source="one.md", text="архив архив архив архив", acl="public")
    both = dict(source="two.md", text="архив отпуск отдел кадры", acl="public")
    search = BM25([repeated, both]).search
    assert search("архив отпуск") == [both, repeated]
    assert search("архив") == [repeated, both]


def test_compare_offline() -> None:
    raw = Path("eval/questions.jsonl").read_bytes()
    assert sha256(raw).hexdigest() == QUESTIONS
    cases = [Case.model_validate_json(line) for line in raw.splitlines()]
    assert set(PARAPHRASES) == PUBLIC
    corpus = corpus_id()
    docs = [d for d in load_docs() if d["acl"] == "public"]
    for variant in range(3):
        questions = [
            Case(**{**case.model_dump(), "question": PARAPHRASES[i][variant - 1]})
            if variant and i in PUBLIC else case
            for i, case in enumerate(cases, 1)
        ]
        for ranker in (Retriever, BM25):
            # Hit@1 only checks the filename. Check the passage before sufficient() too.
            index = ranker(docs)
            missed = []
            for i in sorted(PUBLIC):
                case = questions[i - 1]
                top = index.search(case.question, k=1)
                if (not top or top[0]["source"] != case.gold_source
                        or not re.search(RULES[i][1], normalize(passage(top[0])))):
                    missed.append(i)
            with patch.object(rag, "Retriever", ranker):
                rows, _ = evaluate(rag, questions)
            metrics = summary(rows)
            failed = [r.number for r in rows if r.number in PUBLIC and not r.supported]
            print(variant, ranker.__name__, metrics, "missed passage", missed, "unsupported", failed)
            if variant == 0:
                assert not missed and not failed
            assert metrics["denied"] == metrics["missing"] == 1
            assert not any(r.source_leak or r.context_leak or r.answer_leak for r in rows)
            assert corpus_id() == corpus
