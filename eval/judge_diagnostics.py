"""In-memory, post-hoc diagnostics for isolated trials of the working judge.

Only Diagnostic may leave the trial. Labels are never part of the model request.
"""
from typing import Literal, Self, get_args

from pydantic import ConfigDict, Field, ValidationError, model_validator, validate_call

from app import judge, llm
from app.access import Contract
from app.errors import INSUFFICIENT, UnsafeGeneration

Context = Literal["sufficient", "insufficient", "contradictory", "unverifiable"]
Metric = Literal["context", "faithfulness", "relevance", "completeness", "refusal"]
_METRICS: tuple[Metric, ...] = ("context", "faithfulness", "relevance", "completeness", "refusal")


class Diagnostic(Contract):
    outcome: Literal[
        "allow", "insufficient", "conflict", "uncertain", "unjustified", "reject",
        "technical", "security",
    ]
    failure: Literal["none", "security", "json", "schema", "evidence", "logic"]
    evidence: Literal["unreadable", "absent", "empty", "invalid", "present"] = "unreadable"
    context: Context | None = None
    unverifiable: tuple[Metric, ...] = ()
    nested_pairs: bool | None = None
    reason_present: bool | None = None
    submitted: int = Field(default=0, ge=0)
    valid: int = Field(default=0, ge=0)
    distinct: int = Field(default=0, ge=0)
    wrong_id: int = Field(default=0, ge=0)
    wrong_quote: int = Field(default=0, ge=0)
    coverage: Literal["unassessed", "neither", "one", "both"] = "unassessed"

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.distinct > self.valid or self.valid + self.wrong_id + self.wrong_quote > self.submitted:
            raise ValueError("inconsistent evidence counts")
        if (self.outcome == "technical") != (self.failure not in ("none", "security")):
            raise ValueError("inconsistent failure")
        if (self.outcome == "security") != (self.failure == "security"):
            raise ValueError("inconsistent security outcome")
        return self


def _has_pair(value: object) -> bool:
    if isinstance(value, dict):
        return ("fragment_id" in value and "quote" in value) or any(
            _has_pair(item) for item in value.values()
        )
    return isinstance(value, list) and any(_has_pair(item) for item in value)


Sides = tuple[judge.Evidence, judge.Evidence]


def _coverage(
    prompt: llm.Prompt, valid: list[judge.Evidence], sides: Sides | None,
) -> Literal["unassessed", "neither", "one", "both"]:
    """Only independently marked, unambiguous passages can establish coverage."""
    if sides is None:
        return "unassessed"
    spans = []
    matches = []
    for side in sides:
        if side.fragment_id > len(prompt.fragments):
            return "unassessed"
        text = prompt.fragments[side.fragment_id - 1]
        start = text.find(side.quote)
        if start < 0 or start != text.rfind(side.quote):
            return "unassessed"
        spans.append((start, start + len(side.quote)))
        matches.append({item.quote for item in valid
                        if item.fragment_id == side.fragment_id and side.quote in item.quote})
    if sides[0].fragment_id == sides[1].fragment_id:
        first, second = sorted(spans)
        if first[1] > second[0]:
            return "unassessed"
    left, right = matches
    if left and right:
        return "both" if len(left | right) >= 2 else "unassessed"
    return "one" if left or right else "neither"


@validate_call(config=ConfigDict(strict=True, hide_input_in_errors=True), validate_return=True)
def diagnose(
    raw: str, prompt: llm.Prompt, answer: str, *, sides: Sides | None = None,
) -> Diagnostic:
    """Replay the actual decision, then inspect even the evidence past the first fault."""
    outcome = "technical"
    failure = "none"
    try:
        outcome = judge.decide(raw, prompt, answer).value
    except UnsafeGeneration:
        return Diagnostic(outcome="security", failure="security")
    except ValueError:
        failure = "logic"

    # The working validator stops at the first error and normalizes omitted lists.
    # Inspect the original shape separately, only here, outside the request path.
    try:
        data = judge.parse_object(raw)
    except ValueError:
        return Diagnostic(outcome="technical", failure="json")

    evidence = data.get("evidence")
    items = evidence if isinstance(evidence, list) else []
    state = "present" if items else "empty"
    if "evidence" not in data:
        state = "absent"
    elif not isinstance(evidence, list):
        state = "invalid"
    nested = any(_has_pair(v) for k, v in data.items() if k != "evidence")
    valid = []
    wrong_id = wrong_quote = 0
    for item in items:
        try:
            entry = judge.Evidence.model_validate(item)
        except ValidationError:
            if isinstance(item, dict) and type(item.get("fragment_id")) is int and item["fragment_id"] < 1:
                wrong_id += 1
            state = "invalid"
            nested |= _has_pair(item)
            continue
        if entry.fragment_id > len(prompt.fragments):
            wrong_id += 1
        elif entry.quote not in prompt.fragments[entry.fragment_id - 1]:
            wrong_quote += 1
        else:
            valid.append(entry)
    distinct = len({item.quote for item in valid})
    refused = answer.strip() == INSUFFICIENT
    ignored = ("faithfulness", "relevance", "completeness") if refused else ("refusal",)
    for field in ignored:
        data.pop(field, None)
    context = data.get("context")
    if outcome == "technical":
        try:
            judge.Review.model_validate(data)
        except ValidationError:
            failure = "schema"
        else:
            if wrong_id or wrong_quote or (context == "contradictory" and distinct < 2):
                failure = "evidence"
    reason = data.get("reason")
    return Diagnostic.model_validate(dict(
        outcome=outcome, failure=failure, evidence=state, nested_pairs=nested,
        reason_present=isinstance(reason, str) and bool(reason.strip()),
        context=context if context in get_args(Context) else None,
        unverifiable=tuple(k for k in _METRICS if data.get(k) == "unverifiable"),
        submitted=len(items), valid=len(valid), distinct=distinct,
        wrong_id=wrong_id, wrong_quote=wrong_quote,
        coverage=_coverage(prompt, valid, sides),
    ))
