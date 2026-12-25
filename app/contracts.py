"""Strict schemas at the boundaries. Never forward validation details."""

from typing import Annotated, Literal, TypeVar, TypedDict

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

Text = Annotated[str, StringConstraints(pattern=r"\S")]
Source = Annotated[str, StringConstraints(pattern=r"^[^/\\\x00-\x1f]+\.md$")]
Schema = TypeVar("Schema", bound=BaseModel)


def validated(schema: type[Schema], data: object) -> Schema:
    try:
        return schema.model_validate(data)
    except ValidationError:
        raise ValueError(f"invalid {schema.__name__.lower()}") from None


class Contract(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


class Request(Contract):
    question: Text
    user_role: str | None = "employee"


class Document(Contract):
    source: Source
    text: str
    acl: Literal["public", "hr_only", "unknown"]


class Case(Contract):
    question: Text
    expected: Text
    gold_source: Source | Literal[""] | None
    acl: Literal["public", "hr_only"]


class Answer(TypedDict):
    answer: str
    sources: list[str]


class Result(Contract):
    answer: Text
    sources: list[Source]

    def public(self, allowed: set[str]) -> Answer:
        if not set(self.sources) <= allowed:
            raise ValueError("invalid source")
        return {"answer": self.answer, "sources": self.sources}


class PublicRecord(Result):
    question: Text
    expected: Text
    gold_source: Source | Literal[""] | None
    acl: Literal["public"]
