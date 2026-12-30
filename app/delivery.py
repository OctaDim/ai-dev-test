"""Bind model requests to the configured destinations and role-specific fields."""
import ssl
from time import monotonic
from typing import BinaryIO, Literal
from urllib.parse import unquote, urlsplit
from urllib.request import (
    HTTPRedirectHandler, HTTPSHandler, ProxyHandler, Request, build_opener,
)

from .access import Contract
from .settings import Settings

CHAT_COMPLETIONS = "/chat/completions"

Role = Literal["generator", "judge"]
Category = Literal["instructions", "question", "fragments", "answer", "reference", "required_facts"]


class DeliveryDenied(PermissionError):
    """No permission for this model request."""


class Permit(Contract):
    role: Role
    endpoint: str
    fields: frozenset[Category]


def model_permits(settings: Settings) -> tuple[Permit, ...]:
    """Allow normal inference only. Evaluation references stay local."""
    if not settings.generator.base_url:
        return ()
    fields: frozenset[Category] = frozenset({"instructions", "question", "fragments"})
    generator = Permit(
        role="generator", endpoint=settings.generator.base_url + CHAT_COMPLETIONS, fields=fields,
    )
    if not settings.judge_enabled or not settings.judge.base_url:
        return (generator,)
    judge = Permit(
        role="judge", endpoint=settings.judge.base_url + CHAT_COMPLETIONS, fields=fields | {"answer"},
    )
    return generator, judge


def authorize(
    permits: tuple[Permit, ...], role: Role, endpoint: str, fields: set[str],
    keys: tuple[str, ...],
) -> None:
    # Do not combine partial grants, even for different roles on a shared service.
    if not any(
        grant.role == role and grant.endpoint == endpoint and grant.fields.issuperset(fields)
        for grant in map(Permit.model_validate, permits)
    ):
        raise DeliveryDenied("model delivery not authorized")
    url = urlsplit(endpoint)
    if (url.scheme not in {"http", "https"} or not url.hostname
            or url.username is not None or url.password is not None):
        raise DeliveryDenied("invalid model endpoint")
    current = endpoint
    for _ in range(3):
        if (any(key and key in current for key in keys)
                or any(c in current for c in "?#\\")
                or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in current)):
            raise DeliveryDenied("unsafe model endpoint")
        decoded = unquote(current)
        if current == decoded:
            return
        current = decoded
    raise DeliveryDenied("ambiguous model endpoint")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def post(request: Request, timeout: float) -> BinaryIO:
    """One direct request. Neither proxies from the environment nor redirects are used."""
    deadline = monotonic() + timeout
    opener = build_opener(
        ProxyHandler({}), _NoRedirect(), HTTPSHandler(context=ssl.create_default_context()),
    )
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError("model deadline exceeded")
    return opener.open(request, timeout=remaining)
