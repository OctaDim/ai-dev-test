"""The body limit includes JSON framing and applies before a reply is decoded."""

import io
import json
import runpy
import sys

import pytest

from app import llm
from app.settings import ModelSettings

LIMIT = 1_048_576


class Stream(io.BytesIO):
    def __init__(self, body, length):
        super().__init__(body)
        self.headers = {} if length is None else {"Content-Length": str(length)}
        self.consumed = 0

    def read(self, size=-1):
        assert 0 < size <= LIMIT + 1
        data = super().read(min(size, 8192))
        self.consumed += len(data)
        return data


@pytest.fixture
def setup(tmp_path, monkeypatch, permit_models):
    permit_models("https://generator.invalid/v1", "https://review.invalid/v1")
    monkeypatch.chdir(tmp_path)
    docs = tmp_path / "data/docs"
    docs.mkdir(parents=True)
    (docs / "gear.md").write_text("---\naccess: public\n---\nРычаг поднят.")
    monkeypatch.setattr(sys, "argv", ["app.cli", "Рычаг"])
    monkeypatch.setattr(llm, "BASE_URL", "https://generator.invalid/v1")
    monkeypatch.setattr(llm, "API_KEY", "first-fixture")
    monkeypatch.setattr(llm, "JUDGE", ModelSettings(
        base_url="https://review.invalid/v1", model="fixture-review", api_key="second-fixture",
    ))

    def review(prompt, answer, remaining):
        messages = (
            llm.Message(role="system", content="Fixture"),
            llm.Message(role="user", content=llm.Candidate.build(prompt, answer).model_dump_json()),
        )
        return llm.request_model("judge", messages, remaining) == "ok"

    monkeypatch.setattr(llm, "JUDGE_ENABLED", True)
    monkeypatch.setattr(llm, "confirm", review)


@pytest.mark.parametrize("index", [0, 1], ids=["generator", "judge"])
@pytest.mark.parametrize("extra, declared", [
    (0, None), (0, LIMIT), (1, None), (1, 5), (1, LIMIT + 1), (65536, None),
])
def test_response_body_size_at_transport_boundary(setup, monkeypatch, capsys, index, extra, declared):
    streams = []
    content = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()

    def send(request, remaining):
        i = len(streams)
        assert i < 2
        address = ("https://generator.invalid/v1", "https://review.invalid/v1")[i]
        assert request.full_url == address + "/chat/completions"
        key = ("first-fixture", "second-fixture")[i]
        assert request.get_header("Authorization") == "Bearer " + key
        assert b"first-fixture" not in request.data and b"second-fixture" not in request.data
        if i:
            assert json.loads(request.data)["model"] == "fixture-review"
        body = content.ljust(LIMIT + extra) if i == index else content
        response = Stream(body, declared if i == index else None)
        streams.append(response)
        return response

    monkeypatch.setattr(llm, "transport", send)
    if extra:
        with pytest.raises(SystemExit) as error:
            runpy.run_module("app.cli", run_name="__main__")
        assert error.value.code == "Техническая ошибка обработки запроса."
        assert capsys.readouterr() == ("", "")
        assert len(streams) == index + 1
    else:
        runpy.run_module("app.cli", run_name="__main__")
        out, err = capsys.readouterr()
        assert out.startswith("ok\n\nНайденные источники") and not err
        assert "fixture" not in out and len(streams) == 2
    assert all(stream.closed for stream in streams)
    assert streams[index].consumed == (0 if declared == LIMIT + 1 else min(LIMIT + 1, LIMIT + extra))


@pytest.mark.parametrize("length", [-1, "bad", 256])
def test_invalid_or_truncated_body_is_not_accepted(length):
    with pytest.raises(ValueError):
        llm._read_body(Stream(b"{}", length), llm.monotonic() + 10)


@pytest.mark.parametrize("index", [0, 1], ids=["writer", "reviewer"])
@pytest.mark.parametrize("fault", [
    "partial", "error_limit", "error_without_length", "slow_read", "empty", "malformed",
    "ambiguous", "blank", "transient",
])
def test_bad_response_never_reuses_a_candidate_or_retries_a_lost_result(
    setup, monkeypatch, capsys, index, fault,
):
    from errno import EHOSTUNREACH
    from urllib.error import HTTPError

    now = [0.0]
    pauses = []
    streams = []
    valid = b'{"choices":[{"message":{"content":"ok"}}]}'
    monkeypatch.setattr(llm, "monotonic", lambda: now[0])
    monkeypatch.setattr(llm, "sleep", pauses.append)

    class FailedRead(Stream):
        def read(self, size=-1):
            if fault == "slow_read":
                now[0] += 301
            if fault == "partial" and self.consumed:
                raise OSError(EHOSTUNREACH, "TEST_BODY")
            return super().read(size)

    def send(request, remaining):
        if index != len(streams):
            result = Stream(valid, None)
            streams.append(result)
            return result
        if fault in ("error_limit", "error_without_length", "transient"):
            length = LIMIT + 1 if fault == "error_limit" else None
            body = b"busy" if fault == "transient" else b"x" * (LIMIT + 1)
            result = Stream(body, length)
            streams.append(result)
            raise HTTPError(request.full_url, 503, "busy", result.headers, result)
        body = {
            "partial": b'{"choices":',
            "empty": b"",
            "malformed": b"TEST_BODY",
            "blank": valid.replace(b'"ok"', b'"  "'),
            "ambiguous": b'{"choices":[],' + valid[1:],
        }.get(fault, valid)
        result = FailedRead(body, None)
        streams.append(result)
        return result

    monkeypatch.setattr(llm, "transport", send)
    if fault == "transient":
        runpy.run_module("app.cli", run_name="__main__")
        out, err = capsys.readouterr()
        assert out.startswith("ok\n\nНайденные источники") and not err
        assert pauses == [3] and len(streams) == 3
    else:
        with pytest.raises(SystemExit) as error:
            runpy.run_module("app.cli", run_name="__main__")
        assert error.value.code == "Техническая ошибка обработки запроса."
        assert capsys.readouterr() == ("", "")
        assert not pauses and len(streams) == index + 1
    assert all(stream.closed for stream in streams)
    if fault == "error_limit":
        assert streams[index].consumed == 0
    if fault == "error_without_length":
        assert streams[index].consumed == LIMIT + 1
