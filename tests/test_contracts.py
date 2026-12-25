import pytest

from app.rag import RAG


@pytest.mark.parametrize("bad", [123, None, " ", {"test": "invalid"}])
def test_reject_invalid_question(bad: object) -> None:
    with pytest.raises(ValueError, match="invalid request"):
        RAG().ask(bad)


def test_invalid_inputs_do_not_reach_logs(
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    from app.contracts import Document, Result, validated

    for payload in ({"source": "a.md"}, {"key-marker": "value-marker"},
                    {"text": 1, "source": "a.md", "acl": "public"}):
        with pytest.raises(ValueError, match="invalid document") as exc:
            validated(Document, payload)
        assert "marker" not in str((exc.value, capsys.readouterr(), caplog.text))
    with pytest.raises(ValueError, match="invalid source"):
        Result(answer="yes", sources=["other.md"]).public({"a.md"})
