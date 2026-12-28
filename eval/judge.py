"""Post-hoc research only. An assessment has no authority over application output."""
from typing import Literal

from pydantic import Field, ValidationError

from app import llm
from app.errors import INSUFFICIENT
from app.judge import Candidate, PROMPTS, Review, Text, load_instruction, parse_object

INSTRUCTION = load_instruction(PROMPTS / "judge.experimental.md")


class StudyInput(Candidate):
    reference: Text | None = None
    required_facts: tuple[Text, ...] = ()


class Assessment(Review):
    correctness: Literal["confirmed", "partial", "incorrect", "unverifiable"] | None = None
    overall_completeness: Literal["complete", "partial", "incomplete", "unverifiable"] | None = None
    reasons: dict[str, Text]
    missing_information: list[Text] = Field(default_factory=list)


def assess(
    raw: str, prompt: llm.Prompt, answer: str, *,
    reference: str | None = None, required_facts: tuple[str, ...] = (),
) -> Assessment:
    """Validate independent grounds separately from support in the retrieved text."""
    data = StudyInput(**Candidate.build(prompt, answer).model_dump(),
                      reference=reference, required_facts=required_facts)
    return _assess(raw, prompt, data)


def _assess(raw: str, prompt: llm.Prompt, data: StudyInput) -> Assessment:
    obj = parse_object(raw)
    answer_fields = ("faithfulness", "relevance", "completeness", "correctness", "overall_completeness")
    refused = data.answer.strip() == INSUFFICIENT
    for key in answer_fields if refused else ("refusal",):
        obj.pop(key, None)
    try:
        result = Assessment.model_validate(obj)
    except ValidationError:
        raise ValueError("invalid assessment") from None
    result.check_evidence(prompt)
    applicable = ("context", "refusal") if refused else ("context", *answer_fields)
    if any(getattr(result, k) is None or k not in result.reasons for k in applicable):
        raise ValueError("incomplete assessment")
    if refused:
        if ((result.refusal == "justified" and result.context != "insufficient")
                or (result.refusal == "unjustified" and result.context == "insufficient")):
            raise ValueError("inconsistent refusal")
    else:
        if not (data.reference or data.required_facts) and result.correctness != "unverifiable":
            raise ValueError("missing independent basis")
        if not data.required_facts and result.overall_completeness != "unverifiable":
            raise ValueError("missing required facts")
        if result.faithfulness == "confirmed" and (
            not result.evidence or result.unsupported_claims or result.hallucinations
        ):
            raise ValueError("inconsistent support")
    return result


def study(
    prompt: llm.Prompt, answer: str, *,
    reference: str | None = None, required_facts: tuple[str, ...] = (),
) -> Assessment:
    """Only use an isolated transport authorized for the supplied research inputs."""
    if not INSTRUCTION:
        raise ValueError("research instruction unavailable")
    data = StudyInput(**Candidate.build(prompt, answer).model_dump(),
                      reference=reference, required_facts=required_facts)
    messages = (
        llm.Message(role="system", content=INSTRUCTION),
        llm.Message(role="user", content=data.model_dump_json(exclude_none=True)),
    )
    raw = llm.ModelBudget().call("judge", lambda seconds: llm.request_model("judge", messages, seconds))
    return _assess(raw, prompt, data)
