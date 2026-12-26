"""Document permissions for local retrieval. Only the application assigns roles."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Contract(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )


# Positive grammar for the supported YAML subset: flat string fields.
# Never construct YAML objects, resolve tags, expand aliases or merge keys.
_FIELD = re.compile(
    r"""(?P<key>[a-z][a-z_]*): +(?P<quote>['"]?)(?P<value>[a-z_]+)(?P=quote) *"""
)


Permission = Literal["public", "hr_only"]


class Metadata(Contract):
    access: Permission


def parse_document(text: str) -> tuple[Metadata, str] | None:
    if not text.startswith("---\n"):
        return None
    header, boundary, body = text[4:].partition("\n---\n")
    if not boundary:
        return None
    fields: dict[str, str] = {}
    for line in header.split("\n"):
        match = _FIELD.fullmatch(line)
        if not match or match["key"] in fields:
            return None
        fields[match["key"]] = match["value"]
    try:
        return Metadata.model_validate(fields), body
    except ValidationError:
        return None


class Document(Contract):
    source: str = Field(pattern=r"^[^/\\\x00-\x1f\x7f]+\.md$")
    text: str
    acl: Permission


class Fragment(Document):
    text: str = Field(min_length=1)


class AccessContext(Contract):
    role: Literal["employee", "hr"]

    def allows(self, fragment: Fragment) -> bool:
        return fragment.acl == "public" or (
            self.role == "hr" and fragment.acl == "hr_only"
        )


def trusted_role() -> str:
    """Source of authority until an identity provider is connected."""
    return "employee"


def resolve(user_role: object = None) -> AccessContext | None:
    try:
        trusted = AccessContext.model_validate({"role": trusted_role()})
        if user_role is None:
            return trusted
        claim = AccessContext.model_validate({"role": user_role})
    except ValidationError:
        return None
    return claim if claim.role == "employee" else trusted
