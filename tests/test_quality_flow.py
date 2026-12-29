"""Reproduce application answers from a request snapshot and the wire payload."""
from io import BytesIO

import pytest

from app import llm
from app.rag import RAG
from eval.metrics import Answer, Case
from eval.quality import evaluate_quality
from eval.quality_inputs import Batch, Observation


@pytest.mark.parametrize("mode", ["offline", "llm"])
def test_grade_exactly_what_the_application_sent_and_displayed(tmp_path, monkeypatch, mode):
    duration = "Экскурсия длится 50 минут."
    price = "Билет стоит 320 рублей."
    text = f"{duration} {price}"
    doc = tmp_path / "museum.md"
    doc.write_text("---\naccess: public\n---\n" + text, encoding="utf-8")
    case = Case(question="Сколько длится экскурсия и сколько стоит билет?", acl="public",
                expected=text, gold_source=doc.name, evidence=[duration, price])
    generated = mode == "llm"
    address = "https://museum.invalid/v1"
    permit = llm.Permit(role="generator", endpoint=address + "/chat/completions",
                        fields=frozenset({"instructions", "question", "fragments"}))
    exchanges = []

    def send(request, timeout):
        assert generated and request.full_url == permit.endpoint and timeout > 0
        payload = llm.Completion.model_validate_json(request.data)
        prompt = llm.Prompt.model_validate_json(payload.messages[1].content)
        # The generator omits the price, even though it is in the source.
        reply = llm.Response(choices=[llm.Choice(message=llm.Reply(content=duration))])
        exchanges.append((prompt, reply.choices[0].message.content))
        return BytesIO(reply.model_dump_json().encode())

    monkeypatch.setattr(llm, "transport", send)
    monkeypatch.setattr(llm, "BASE_URL", address if generated else "")
    monkeypatch.setattr(llm, "API_KEY", "")
    monkeypatch.setattr(llm, "MODEL", "fixture")
    monkeypatch.setattr(llm, "RULES", "Synthetic generator instructions")
    monkeypatch.setattr(llm, "permits", (permit,) if generated else ())
    monkeypatch.setattr(llm, "JUDGE_ENABLED", False)
    events = []
    result = Answer.model_validate(RAG(tmp_path, observe=events.append).ask(case.question))
    assert len(events) == 1 and events[0].review is None
    assert len(exchanges) == int(generated)
    prompt, candidate = exchanges[0] if generated else (None, None)
    if generated:
        assert prompt.question == case.question and price in prompt.fragments[0]
        assert result.answer.startswith(duration + "\n\n")
    assert result.sources == [doc.name] and text in result.answer

    row = Observation(number=1, case=case, snapshot=events[0].snapshot, result=result,
                      calls=len(exchanges), prompt=prompt, candidate=candidate)
    batch = Batch(mode=mode, dataset="museum", configuration="default", application="fixture",
                  model="fixture" if generated else None, rows=(row,))
    # Scoring must use the captured version, even if the current source has changed.
    doc.write_text("---\naccess: public\n---\nБилеты закончились.", encoding="utf-8")
    report = evaluate_quality(Batch.model_validate_json(batch.model_dump_json()))
    assert len(exchanges) == int(generated)
    values = {m.number: (m.code.total, m.code.count) for m in report.summary}
    for n in (4, 8, 11, 30, 34, 35, 36):
        assert values[n] == (1, 1), n
    for n in (5, 14, 15, 17):
        assert values[n] == (int(not generated), 1), n
    assert values[38] == (1 if generated else 2, 2)
    assert values[42] == (0, 1)
    assert values[43] == ((1, 1) if generated else (0, 0))
