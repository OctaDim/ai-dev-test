"""Qualitative review of a candidate against the exact authorized request context."""
import json
import math
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, ValidationError

from . import llm
from .access import Contract
from .errors import INSUFFICIENT, UnsafeGeneration
from .safety import blocks_query

Text = Annotated[str, Field(pattern=r"\S")]
PROMPTS = Path(__file__).resolve().parents[1] / "prompts"


def load_instruction(path: Path) -> str | None:
    try:
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            return None
        with path.open("rb") as stream:
            data = stream.read(llm.MAX_BODY_BYTES + 1)
        if len(data) > llm.MAX_BODY_BYTES:
            return None
        text = data.decode("utf-8")
        return text if text.strip() and "\x00" not in text else None
    except (OSError, UnicodeError):
        return None


INSTRUCTION = load_instruction(PROMPTS / "judge.md")


class Decision(Enum):
    ALLOW = "allow"
    INSUFFICIENT = "insufficient"
    CONFLICT = "conflict"
    UNCERTAIN = "uncertain"
    UNJUSTIFIED = "unjustified"
    REJECT = "reject"


class Evidence(Contract):
    model_config = ConfigDict(extra="ignore")
    fragment_id: int = Field(ge=1)
    quote: Text


class Review(Contract):
    model_config = ConfigDict(extra="ignore")
    context: Literal["sufficient", "insufficient", "contradictory", "unverifiable"]
    faithfulness: Literal["confirmed", "partial", "unsupported", "contradictory", "unverifiable"] | None = None
    relevance: Literal["confirmed", "partial", "irrelevant", "unverifiable"] | None = None
    completeness: Literal["complete", "partial", "incomplete", "unverifiable"] | None = None
    refusal: Literal["justified", "unjustified", "unverifiable"] | None = None
    reason: Text | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    issues: list[Text] = Field(default_factory=list)
    contradictions: list[Text] = Field(default_factory=list)
    hallucinations: list[Text] = Field(default_factory=list)
    unsupported_claims: list[Text] = Field(default_factory=list)

    def check_evidence(self, prompt: llm.Prompt) -> None:
        for item in self.evidence:
            if item.fragment_id > len(prompt.fragments):
                raise ValueError("unknown fragment_id")
            if item.quote not in prompt.fragments[item.fragment_id - 1]:
                raise ValueError("inexact quote")
        if self.context == "contradictory" and len({e.quote for e in self.evidence}) < 2:
            raise ValueError("missing conflicting evidence")


def _unique(items: list[tuple[str, object]]) -> dict[str, object]:
    record = dict(items)
    if len(record) != len(items):
        raise ValueError("duplicate field")
    return record


def parse_object(raw: str) -> dict[str, object]:
    """Check even ignored fields, including JSON escapes, before discarding them."""
    if not isinstance(raw, str) or len(raw.encode()) > llm.MAX_BODY_BYTES:
        raise ValueError("invalid review size")
    try:
        obj = json.loads(raw, object_pairs_hook=_unique)
        if not isinstance(obj, dict):
            raise ValueError("expected object")
        pending = [(obj, 0)]
        texts: list[str] = []
        while pending:
            value, depth = pending.pop()
            if depth > 32:
                raise ValueError("nested review")
            if isinstance(value, dict):
                pending.extend((v, depth + 1) for pair in value.items() for v in pair)
            elif isinstance(value, list):
                pending.extend((v, depth + 1) for v in value)
            elif isinstance(value, str):
                value.encode()
                texts.append(value)
            elif isinstance(value, float) and not math.isfinite(value):
                raise ValueError("invalid number")
    except (ValueError, RecursionError):
        raise ValueError("invalid review JSON") from None
    if blocks_query("\n".join(texts)):
        raise UnsafeGeneration("unsafe review")
    return obj


def decide(raw: str, prompt: llm.Prompt, answer: str) -> Decision:
    data = parse_object(raw)
    refused = answer.strip() == INSUFFICIENT
    if refused:
        for key in ("faithfulness", "relevance", "completeness"):
            data.pop(key, None)
    else:
        data.pop("refusal", None)
    try:
        review = Review.model_validate(data)
    except ValidationError:
        raise ValueError("invalid review fields") from None
    review.check_evidence(prompt)
    if refused:
        if not review.reason or not review.refusal:
            raise ValueError("missing refusal assessment")
        if review.refusal == "unverifiable":
            return Decision.UNCERTAIN
        if (review.context == "insufficient") != (review.refusal == "justified"):
            raise ValueError("inconsistent refusal")
    metrics = (review.faithfulness, review.relevance, review.completeness)
    positive = metrics == ("confirmed", "confirmed", "complete")
    if review.context != "sufficient":
        if positive or not review.reason:
            raise ValueError("inconsistent context")
        if review.context == "contradictory":
            return Decision.CONFLICT
        if review.context == "unverifiable":
            return Decision.UNCERTAIN
        return Decision.INSUFFICIENT
    if refused:
        return Decision.UNJUSTIFIED
    if None in metrics:
        raise ValueError("missing answer assessment")
    if not positive:
        if not review.reason:
            raise ValueError("missing reason")
        return Decision.UNCERTAIN if "unverifiable" in metrics else Decision.REJECT
    if (review.issues or review.contradictions or review.hallucinations
            or review.unsupported_claims or not review.evidence):
        raise ValueError("inconsistent approval")
    return Decision.ALLOW


class Fragment(Contract):
    fragment_id: int = Field(ge=1)
    text: Text


class Candidate(Contract):
    question: Text
    answer: Text
    fragments: tuple[Fragment, ...] = Field(min_length=1)

    @classmethod
    def build(cls, prompt: llm.Prompt, answer: str) -> "Candidate":
        return cls(question=prompt.question, answer=answer, fragments=tuple(
            Fragment(fragment_id=i, text=text) for i, text in enumerate(prompt.fragments, 1)
        ))


def review(prompt: llm.Prompt, answer: str, seconds: float) -> Decision:
    if not INSTRUCTION:
        raise ValueError("review unavailable")
    candidate = Candidate.build(prompt, answer)
    messages = (
        llm.Message(role="system", content=INSTRUCTION),
        llm.Message(role="user", content=candidate.model_dump_json()),
    )
    return decide(llm.request_model("judge", messages, seconds), prompt, answer)
