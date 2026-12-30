"""Recipient and data authorization with synthetic messages and no network."""
import io
import json
import ssl
from http.client import HTTPSConnection
from urllib.error import HTTPError, URLError
from urllib.parse import unquote

import pytest

from app import llm
from app.settings import ModelSettings

WRITE = "https://write.invalid/v1"
READ = "https://review.invalid/v2"
PATH = "/chat/completions"
FIELDS = frozenset({"instructions", "question", "fragments"})
PROMPT = llm.Prompt(question="Synthetic question", fragments=("Test evidence",))


@pytest.fixture
def recorded(monkeypatch):
    monkeypatch.setattr(llm, "BASE_URL", WRITE)
    monkeypatch.setattr(llm, "API_KEY", "first-fixture")
    monkeypatch.setattr(llm, "JUDGE", ModelSettings(
        base_url=READ, model="second", api_key="second-fixture",
    ))
    calls = []

    def send(req, remaining):
        calls.append(req)
        return io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')

    monkeypatch.setattr(llm, "transport", send)
    return calls


def request(role="generator", **extra):
    data = PROMPT.model_dump()
    if role == "judge":
        data.update(answer="Test answer", fragments=[{"fragment_id": 1, "text": "Test evidence"}])
    messages = (
        llm.Message(role="system", content="Test rules"),
        llm.Message(role="user", content=json.dumps({**data, **extra})),
    )
    return llm.request_model(role, messages, 5.0)


@pytest.mark.parametrize("role", ["generator", "judge"])
def test_transport_alone_grants_no_permission(recorded, role):
    with pytest.raises(PermissionError):
        request(role)
    assert not recorded


@pytest.mark.parametrize("role, address, fields", [
    ("generator", READ, FIELDS),
    ("generator", WRITE, FIELDS - {"fragments"}),
    ("generator", WRITE, FIELDS - {"instructions"}),
    ("generator", WRITE, FIELDS - {"question"}),
    ("judge", READ, FIELDS),
    ("judge", READ, FIELDS - {"fragments"} | {"answer"}),
])
def test_incomplete_permission_stops_before_sending(recorded, monkeypatch, role, address, fields):
    monkeypatch.setattr(llm, "permits", (
        llm.Permit(role=role, endpoint=address + PATH, fields=fields),
    ))
    with pytest.raises(PermissionError):
        request(role)
    assert not recorded


@pytest.mark.parametrize("changed", [
    "https://write.invalid:8443/v1", "https://write.invalid/v2", "https://review.invalid/v1",
    "http://write.invalid/v1",
])
def test_changed_endpoint_needs_new_permission(recorded, monkeypatch, changed):
    monkeypatch.setattr(llm, "permits", (
        llm.Permit(role="generator", endpoint=WRITE + PATH, fields=FIELDS),
    ))
    monkeypatch.setattr(llm, "BASE_URL", changed)
    with pytest.raises(PermissionError):
        request()
    assert not recorded


@pytest.mark.parametrize("address", [
    "file:///tmp", "ftp://write.invalid", "https://user@write.invalid", "http:///v1",
    WRITE + "/first-fixture", WRITE + "/%66irst-fixture",
    WRITE + "/%2566irst-fixture", WRITE + "/second-fixture",
])
def test_unsafe_url_is_rejected_even_with_permission(recorded, monkeypatch, address):
    monkeypatch.setattr(llm, "permits", (
        llm.Permit(role="generator", endpoint=address + PATH, fields=FIELDS),
    ))
    monkeypatch.setattr(llm, "BASE_URL", address)
    with pytest.raises(PermissionError):
        request()
    assert not recorded


@pytest.mark.parametrize("enabled", [False, True])
def test_startup_grants_only_working_fields_for_enabled_roles(recorded, monkeypatch, enabled):
    from app.delivery import model_permits
    from app.settings import Settings

    writer = ModelSettings(base_url=WRITE, model="writer", api_key="")
    reviewer = ModelSettings(base_url=READ, model="reader", api_key="")
    settings = Settings(generator=writer, judge=reviewer, judge_enabled=enabled)
    monkeypatch.setattr(llm, "permits", model_permits(settings))
    assert request() == "ok"
    if enabled:
        assert request("judge") == "ok"
    else:
        with pytest.raises(PermissionError):
            request("judge")
    for extra in ({"reference": "private"}, {"required_facts": ["private"]}):
        with pytest.raises(PermissionError):
            request("judge", **extra)
    assert len(recorded) == 1 + int(enabled)
    offline = ModelSettings(base_url="", model="offline", api_key="")
    assert not model_permits(Settings(generator=offline, judge=reviewer, judge_enabled=enabled))


def test_permissions_cannot_be_shared_even_at_the_same_address(recorded, monkeypatch):
    monkeypatch.setattr(llm, "BASE_URL", READ)
    monkeypatch.setattr(llm, "permits", (
        llm.Permit(role="generator", endpoint=READ + PATH, fields=FIELDS | {"answer"}),
    ))
    with pytest.raises(PermissionError):
        request("judge")
    assert not recorded


def test_authorized_model_receives_only_its_key_and_payload(recorded, monkeypatch, capsys, caplog):
    monkeypatch.setattr(llm, "permits", (
        llm.Permit(role="generator", endpoint=WRITE + PATH, fields=FIELDS),
        llm.Permit(role="judge", endpoint=READ + PATH, fields=FIELDS | {"answer"}),
    ))
    assert request() == request("judge") == "ok"
    for extra in ({"reference": "Local only"}, {"required_facts": ["Local only"]}):
        with pytest.raises(PermissionError):
            request("judge", **extra)
    assert len(recorded) == 2
    for i, req in enumerate(recorded):
        assert req.full_url == (WRITE, READ)[i] + PATH
        assert req.get_method() == "POST"
        assert req.get_header("Authorization") == "Bearer " + ("first-fixture", "second-fixture")[i]
        messages = json.loads(req.data)["messages"]
        assert [m["role"] for m in messages] == ["system", "user"]
        user = json.loads(messages[1]["content"])
        assert user["question"] == PROMPT.question
        assert ("answer" in user) == bool(i)
        assert "Test evidence" in str(user["fragments"])
        for key in ("first-fixture", "second-fixture"):
            assert key not in req.full_url + unquote(req.full_url) + req.data.decode() + caplog.text
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("bad_certificate", [False, True])
def test_no_redirect_or_unverified_tls(recorded, monkeypatch, bad_certificate, capsys, caplog):
    from app.delivery import post

    monkeypatch.setattr(llm, "permits", (
        llm.Permit(role="generator", endpoint=WRITE + PATH, fields=FIELDS),
    ))
    monkeypatch.setattr(llm, "transport", post)
    contacts = []

    def connect(connection):
        assert connection._context.verify_mode == ssl.CERT_REQUIRED
        assert connection._context.check_hostname
        contacts.append(connection.host)
        if bad_certificate:
            raise ssl.SSLCertVerificationError("fixture")

    def exchange(connection, method, path, body, headers, **kw):
        connection.connect()
        recorded.append((connection.host, path, headers.get("Authorization")))

    def redirected(connection):
        from email.message import Message

        response = io.BytesIO()
        response.code = response.status = 307
        response.reason = "Redirect"
        response.info = lambda: response.headers
        response.msg = response.headers = Message()
        response.headers["Location"] = READ + PATH
        return response

    monkeypatch.setattr(HTTPSConnection, "connect", connect)
    monkeypatch.setattr(HTTPSConnection, "request", exchange)
    monkeypatch.setattr(HTTPSConnection, "getresponse", redirected)
    with pytest.raises(URLError if bad_certificate else HTTPError) as caught:
        request()
    if bad_certificate:
        assert isinstance(caught.value.reason, ssl.SSLCertVerificationError)
    else:
        assert caught.value.code == 307
        caught.value.close()
    assert contacts == ["write.invalid"]
    assert recorded == ([] if bad_certificate else [
        ("write.invalid", "/v1" + PATH, "Bearer first-fixture"),
    ])
    assert capsys.readouterr() == ("", "")
    assert "first-fixture" not in caplog.text


@pytest.mark.parametrize("grant_writer", [False, True])
def test_denied_request_stops_pipeline_and_keeps_safe_reason(
    tmp_path, recorded, monkeypatch, capsys, grant_writer,
):
    import runpy
    import sys

    from app import judge, rag
    from eval.run_eval import Case, evaluate

    monkeypatch.chdir(tmp_path)
    docs = tmp_path / "data/docs"
    docs.mkdir(parents=True)
    (docs / "light.md").write_text("---\naccess: public\n---\nМаяк горит.")
    monkeypatch.setattr(judge, "INSTRUCTION", "Test review")
    monkeypatch.setattr(llm, "JUDGE_ENABLED", True)
    monkeypatch.setattr(llm, "RULES", "Test generation")
    if grant_writer:
        monkeypatch.setattr(llm, "permits", (
            llm.Permit(role="generator", endpoint=WRITE + PATH, fields=FIELDS),
        ))
    events = []
    engine = rag.RAG(observe=events.append)
    with pytest.raises(ValueError, match="^model delivery denied$"):
        engine.ask("Маяк")
    assert len(recorded) == int(grant_writer)
    report = evaluate(
        [Case(question="Маяк", expected="[ОТКАЗ]")], engine.ask, lambda *_: True,
        {"light.md"}, observations=events,
    )
    assert report.cases[0].error == "delivery_denied"
    group = report.summary.refusals["denied"]
    assert group.technical_errors == 0
    assert group.delivery_denied == report.summary.delivery_denied == 1
    assert report.cases[0].passed is None and not report.summary.correct_denied
    monkeypatch.setattr(sys, "argv", ["app.cli", "Маяк"])
    with pytest.raises(SystemExit, match="^Техническая ошибка обработки запроса[.]$"):
        runpy.run_module("app.cli", run_name="__main__")
    assert capsys.readouterr() == ("", "")
    assert len(recorded) == 3 * int(grant_writer)
    monkeypatch.setattr(llm, "BASE_URL", "")
    assert engine.ask("Маяк")["sources"] == ["light.md"]
    assert len(recorded) == 3 * int(grant_writer)


@pytest.mark.parametrize("bad", [
    {"question": ""}, {"question": 1}, {"question": None}, {"unexpected": "extra"},
    {"fragments": ["   "]}, {"fragments": []}, {"fragments": [{"text": "missing id"}]},
])
def test_invalid_nested_request_stops_before_transport(recorded, permit_models, bad):
    permit_models(WRITE, READ)
    with pytest.raises(ValueError):
        request("generator", **bad)
    with pytest.raises(ValueError):
        request("judge", **bad)
    assert not recorded


@pytest.mark.parametrize("duplicate", [False, True])
def test_invalid_role_order_or_ambiguous_content_is_not_sent(recorded, permit_models, duplicate):
    permit_models(WRITE)
    content = PROMPT.model_dump_json()
    if duplicate:
        content = '{"question":"extra",' + content[1:]
    messages = (
        llm.Message(role="system", content="Test instruction"),
        llm.Message(role="user", content=content),
    )
    with pytest.raises(ValueError):
        llm.request_model("generator", messages if duplicate else messages[::-1], 5.0)
    assert not recorded
