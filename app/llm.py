from collections.abc import Callable
from concurrent.futures import Future
from email.utils import parsedate_to_datetime
from errno import EHOSTUNREACH, ENETUNREACH
import json
from socket import EAI_AGAIN, gaierror
from threading import Thread
from time import monotonic, sleep, time
from typing import Annotated, BinaryIO, Literal, TypeVar
from urllib.error import HTTPError, URLError
import urllib.request

from pydantic import BaseModel, ConfigDict, Field

from .access import Contract
from .delivery import DeliveryDenied, Permit, Role, authorize
from .generator_prompt import RULES as RULES
from .settings import startup_settings

_settings = startup_settings()
BASE_URL = _settings.generator.base_url
MODEL = _settings.generator.model
API_KEY = _settings.generator.api_key.get_secret_value()
JUDGE = _settings.judge
JUDGE_ENABLED = _settings.judge_enabled

MODEL_SECONDS = 300.0
MAX_REPEATS = 1
RETRY_SECONDS = 3.0
_T = TypeVar("_T")


def _retry_delay(error: OSError) -> float | None:
    """Retry only clear unavailability. A lost response may already have cost a call."""
    if isinstance(error, HTTPError):
        if error.code not in (429, 503):
            return None
        header = error.headers.get("Retry-After") if error.headers else None
        if header is None:
            return RETRY_SECONDS
        value = header.strip()
        try:
            if value.isascii() and value.isdecimal():
                delay = float(value)
            else:
                retry_at = parsedate_to_datetime(value)
                if retry_at.tzinfo is None:
                    return None
                delay = retry_at.timestamp() - time()
        except (ValueError, TypeError, OverflowError, OSError):
            return None
        return max(RETRY_SECONDS, delay)

    cause = error.reason if isinstance(error, URLError) else error
    if isinstance(cause, ConnectionRefusedError):
        return RETRY_SECONDS
    if isinstance(cause, gaierror) and cause.errno == EAI_AGAIN:
        return RETRY_SECONDS
    if isinstance(cause, OSError) and cause.errno in (ENETUNREACH, EHOSTUNREACH):
        return RETRY_SECONDS
    return None


class ModelBudget:
    """A single monotonic deadline for generation, review and any permitted repeats."""

    def __init__(self) -> None:
        self._end = monotonic() + MODEL_SECONDS
        self._attempts: dict[Role, int] = {"generator": 0, "judge": 0}

    def remaining(self) -> float:
        seconds = self._end - monotonic()
        if seconds <= 0:
            raise TimeoutError("model deadline exceeded")
        return seconds

    def call(self, role: Role, operation: Callable[[float], _T]) -> _T:
        while self._attempts[role] <= MAX_REPEATS:
            self.remaining()
            self._attempts[role] += 1
            try:
                return self._attempt(operation)
            except OSError as error:
                delay = _retry_delay(error)
                if delay is None or self._attempts[role] > MAX_REPEATS:
                    raise
                if delay >= self.remaining():
                    raise TimeoutError("no time for another attempt") from None
                sleep(delay)
        raise ValueError("model attempt limit reached")

    def _attempt(self, operation: Callable[[float], _T]) -> _T:
        # The transport receives the remaining timeout. Bound the caller's wait
        # as well, even when a client ignores it or only times out individual reads.
        result: Future[_T] = Future()

        def invoke() -> None:
            try:
                result.set_result(operation(self.remaining()))
            except BaseException as exc:
                result.set_exception(exc)

        Thread(target=invoke, daemon=True).start()
        value = result.result(timeout=self.remaining())
        self.remaining()
        return value


Text = Annotated[str, Field(pattern=r"\S")]


class Prompt(Contract):
    question: str = Field(pattern=r"\S")
    fragments: tuple[Text, ...] = Field(min_length=1)


class Fragment(Contract):
    fragment_id: int = Field(ge=1)
    text: Text


class Candidate(Contract):
    question: Text
    answer: Text
    fragments: tuple[Fragment, ...] = Field(min_length=1)

    @classmethod
    def build(cls, prompt: Prompt, answer: str) -> "Candidate":
        return cls(question=prompt.question, answer=answer, fragments=tuple(
            Fragment(fragment_id=i, text=text) for i, text in enumerate(prompt.fragments, 1)
        ))


class StudyInput(Candidate):
    reference: Text | None = None
    required_facts: tuple[Text, ...] = ()


class Message(Contract):
    role: Literal["system", "user"]
    content: str = Field(pattern=r"\S")


class Completion(Contract):
    model: str = Field(pattern=r"\S")
    messages: tuple[Message, Message]


# A compatible API can also return usage and other metadata.
class Reply(BaseModel):
    model_config = ConfigDict(strict=True, hide_input_in_errors=True)
    content: str = Field(pattern=r"\S")


class Choice(BaseModel):
    model_config = ConfigDict(strict=True, hide_input_in_errors=True)
    message: Reply


class Response(BaseModel):
    model_config = ConfigDict(strict=True, hide_input_in_errors=True)
    choices: list[Choice] = Field(min_length=1)


# A configured URL is not authorization to send a question or its sources.
# Only isolated tests supply a transport. They may substitute a simulated review.
permits: tuple[Permit, ...] = ()
transport: Callable[[urllib.request.Request, float], BinaryIO] | None = None
confirm: Callable[[Prompt, str, float], bool] | None = None


def configured() -> bool:
    return bool(BASE_URL)


MAX_BODY_BYTES = 1_048_576


def _read_body(stream: BinaryIO | HTTPError, deadline: float) -> bytearray:
    headers = getattr(stream, "headers", None)
    length = headers.get("Content-Length") if headers else None
    expected = None
    if length is not None:
        if not length.isascii() or not length.isdecimal():
            raise ValueError("invalid model response length")
        expected = int(length)
        if expected > MAX_BODY_BYTES:
            raise ValueError("oversized model response")
    body = bytearray()
    while len(body) <= MAX_BODY_BYTES:
        if monotonic() >= deadline:
            raise TimeoutError("response deadline exceeded")
        chunk = stream.read(min(65536, MAX_BODY_BYTES + 1 - len(body)))
        if not chunk:
            if expected is not None and len(body) != expected:
                raise ValueError("incomplete model response")
            return body
        body.extend(chunk)
    raise ValueError("oversized model response")


def unique_fields(items: list[tuple[str, object]]) -> dict[str, object]:
    record = dict(items)
    if len(record) != len(items):
        raise ValueError("duplicate field")
    return record


def _consume(stream: BinaryIO | HTTPError, deadline: float) -> bytearray:
    # A response has already started. Even a transient socket error at this
    # point cannot establish that the request was never executed.
    try:
        with stream:
            return _read_body(stream, deadline)
    except OSError:
        raise ValueError("interrupted model response") from None


def request_model(
    role: Role, messages: tuple[Message, Message], remaining: float,
) -> str:
    """One attempt for either role. Only the outer request budget schedules retries."""
    deadline = monotonic() + remaining
    if role == "generator":
        address, model, key = BASE_URL, MODEL, API_KEY
    elif role == "judge":
        address, model, key = JUDGE.base_url, JUDGE.model, JUDGE.api_key.get_secret_value()
    else:
        raise ValueError("unknown model role")
    if not address:
        raise ValueError("model not configured")
    request = Completion(model=model, messages=messages)
    body = request.model_dump_json().encode()
    parsed = Completion.model_validate_json(body)
    system, user = parsed.messages
    if parsed != request or system.role != "system" or user.role != "user":
        raise ValueError("invalid serialized request")
    try:
        # Reject duplicate keys even inside a fragment, before a decoder can overwrite them.
        json.loads(user.content, object_pairs_hook=unique_fields)
    except (ValueError, RecursionError):
        raise ValueError("invalid request fields") from None
    payload = (Prompt if role == "generator" else StudyInput).model_validate_json(user.content)
    endpoint = address + "/chat/completions"
    authorize(permits, role, endpoint, {"instructions", *payload.model_fields_set},
              (API_KEY, JUDGE.api_key.get_secret_value()))
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(endpoint, body, headers)
    send = transport
    if send is None:
        raise DeliveryDenied("model transport not authorized")
    timeout = deadline - monotonic()
    if timeout <= 0:
        raise TimeoutError("model deadline exceeded")
    try:
        stream = send(req, timeout)
    except HTTPError as error:
        # A retryable status is not permission to ignore an oversized response.
        _consume(error, deadline)
        raise
    raw = _consume(stream, deadline)
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    except (ValueError, RecursionError):
        raise ValueError("invalid model response") from None
    return Response.model_validate(data).choices[0].message.content


def complete(prompt: str, budget: ModelBudget | None = None) -> str:
    budget = budget or ModelBudget()
    messages = (
        Message(role="system", content=RULES),
        Message(role="user", content=prompt),
    )
    return budget.call("generator", lambda seconds: request_model("generator", messages, seconds))
