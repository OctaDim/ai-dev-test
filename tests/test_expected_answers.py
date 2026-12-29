import pytest

from app.retriever import Retriever

from .source_contract import check_offline_processing, check_public_reply, trace_offline


@pytest.mark.parametrize(
    "number",
    [1, 2, 6, 8],
    ids=["backup-retention", "vpn-contractor", "friday-release", "vpn-admin"],
)
def test_known_answer(cases, number, docs):
    check_public_reply(cases[number], number, docs)


def test_unknown_fact_is_reported_as_missing(monkeypatch, cases, missing_number, docs):
    case = cases[missing_number]
    trace = trace_offline(monkeypatch, case["question"], docs)
    check_offline_processing(trace, case, missing_number, docs)


@pytest.mark.parametrize("label", ["[ОТКАЗ]", "[НЕТ В БАЗЕ]"], ids=["access", "missing"])
@pytest.mark.parametrize("has_hit", [False, True], ids=["empty", "extra"])
def test_offline_refusal_depends_on_actual_search(tmp_path, monkeypatch, label, has_hit):
    # Exercise both outcomes for the same question without mandating a false
    # positive from any particular ranking algorithm.
    (tmp_path / "site.md").write_text(
        "---\naccess: public\n---\n# Площадка\n\nМастерская находится в парке.", encoding="utf-8",
    )
    monkeypatch.setattr(Retriever, "_rank", staticmethod(lambda request, texts: [0] if has_hit else []))
    case = {"question": "Мастерская стоимость", "expected": label}
    trace = trace_offline(monkeypatch, case["question"], tmp_path)
    assert bool(trace.ranking) == has_hit
    check_offline_processing(trace, case, 1, tmp_path)
