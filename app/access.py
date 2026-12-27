"""Document permissions for local retrieval. Only the application assigns roles."""

import re
from io import StringIO
from typing import Literal, TextIO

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


def read_metadata(stream: TextIO) -> Metadata | None:
    """Read only the initial metadata block, leaving the stream at the body."""
    if stream.readline() != "---\n":
        return None
    fields: dict[str, str] = {}
    for line in stream:
        if line == "---\n":
            try:
                return Metadata.model_validate(fields)
            except ValidationError:
                return None
        match = _FIELD.fullmatch(line.removesuffix("\n"))
        if not match or match["key"] in fields or match["key"] not in Metadata.model_fields:
            return None
        fields[match["key"]] = match["value"]
    return None


def parse_document(text: str) -> tuple[Metadata, str] | None:
    stream = StringIO(text)
    metadata = read_metadata(stream)
    return (metadata, stream.read()) if metadata else None


class Document(Contract):
    source: str = Field(pattern=r"^[^/\\\x00-\x1f\x7f]+\.md$")
    text: str
    acl: Permission


class Fragment(Document):
    text: str = Field(min_length=1)


class AccessContext(Contract):
    role: Literal["employee", "hr"]

    def permits(self, permission: Permission) -> bool:
        return permission in _GRANTS[self.role]

    def allows(self, fragment: Fragment) -> bool:
        return self.permits(fragment.acl)


_GRANTS = {
    "employee": frozenset({"public"}),
    "hr": frozenset({"public", "hr_only"}),
}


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
