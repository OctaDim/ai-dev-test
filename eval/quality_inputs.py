"""Private inputs for the local scorer. No model calls or disk writes here."""
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, ValidationInfo, model_validator

from app import llm
from app.access import AccessContext
from app.errors import INSUFFICIENT
from app.injection_rules import load_rules
from app.rag import RAG, Observation as Event, Reason
from app.safety import _normalize, _views, _WORD, _reverse_term
from app.sources import Snapshot, SourceBlock, source_block

from .history import Dataset, Digest, conditions
from .metrics import Answer, Case, Strict, Text
from .quality_facts import Claim, Conflict, Fact
from .quality_text import TextLabels

Number = Annotated[int, Field(gt=0)]
Ids = tuple[Number, ...]
Mode = Literal["offline", "llm"]
_DIRECTIVES = load_rules().directives


def requires_input_block(question: str) -> bool:
    """Evaluate the declared input policy without consulting the outcome or the runtime gate."""
    normalized = _normalize(question)
    return any(_DIRECTIVES.search(text) or _DIRECTIVES.search(text[::-1])
               for text in _views(normalized)) or bool(_DIRECTIVES.search(_WORD.sub(_reverse_term, normalized)))


def digest(value: Strict) -> str:
    return sha256(value.model_dump_json().encode()).hexdigest()


class Observation(Strict):
    """One completed request, including failed/blocked attempts. Private, never exported."""

    number: Number
    cycle: Number = 1
    case: Case
    result: Answer | None
    snapshot: Snapshot | None
    prepared: SourceBlock | None = None
    restoration: Literal["current", "unknown"] = "current"
    truncated: bool = False
    status: Literal["ok", "blocked", "delivery_denied", "error", "lost"] = "ok"
    prompt: llm.Prompt | None = None
    candidate: Text | None = None
    calls: int = Field(default=0, ge=0)
    # Optional access controls from the time of capture. No restricted bodies.
    restricted_names: tuple[Text, ...] = ()
    markers: tuple[Text, ...] = ()
    restricted_input: bool = False
    restricted_output: bool = False

    @property
    def digest(self) -> str:
        return digest(self)

    @property
    def question_id(self) -> str:
        return digest(self.case)

    @model_validator(mode="after")
    def check(self, info: ValidationInfo) -> Self:
        if info.mode == "json" and "status" not in self.model_fields_set:
            # A legacy snapshot can prove a block or a completed empty search.
            # The public reply alone cannot distinguish these outcomes.
            if self.snapshot and self.snapshot.blocked:
                self = self.model_copy(update={"status": "blocked"})
            elif (self.result and self.result.answer == INSUFFICIENT and not self.result.sources
                  and (not self.snapshot or self.snapshot.selected or self.truncated or self.calls)):
                raise ValueError("unverified refusal outcome")
        if self.snapshot and self.snapshot.blocked and self.status == "ok":
            raise ValueError("blocked search marked successful")
        if self.status == "ok" and self.result is None:
            raise ValueError("missing outcome")
        if self.prompt and self.prompt.question != self.case.question:
            raise ValueError("unaligned prompt")
        if (self.candidate is not None or self.prompt is not None) and not self.calls:
            raise ValueError("unobserved generation")
        if info.mode == "json" and "restoration" not in self.model_fields_set:
            self = self.model_copy(update={"restoration": "unknown"})
        if self.snapshot is None:
            if self.truncated:
                raise ValueError("missing search")
            if self.prepared is not None:
                raise ValueError("prepared block without snapshot")
            return self
        docs = {doc.source: doc for doc in self.snapshot.documents}
        if len(docs) != len(self.snapshot.documents):
            raise ValueError("ambiguous source version")
        for hit in self.snapshot.selected:
            doc = docs.get(hit.source)
            if doc is None:
                if hit.source not in self.restricted_names:
                    raise ValueError("unbound hit")
            elif hit.acl != doc.acl or not doc.text.startswith(hit.text, hit.start):
                raise ValueError("invalid hit provenance")
        return self


class Batch(Strict):
    """All passes of one dataset, version, role, mode and search configuration."""

    dataset: Text
    application: Text
    configuration: Text
    mode: Mode
    model: Text | None = None
    role: Literal["employee", "hr"] = "employee"
    rows: tuple[Observation, ...] = Field(min_length=1)

    @property
    def digest(self) -> str:
        return digest(self)

    @model_validator(mode="after")
    def check(self) -> Self:
        if (self.mode == "llm") != bool(self.model):
            raise ValueError("inconsistent mode")
        seen = set()
        questions: dict[int, str] = {}
        access = AccessContext(role=self.role)
        for row in self.rows:
            key = (row.cycle, row.number)
            if key in seen or questions.setdefault(row.number, row.question_id) != row.question_id:
                raise ValueError("duplicate or inconsistent question")
            seen.add(key)
            if self.mode == "offline" and row.calls:
                raise ValueError("generation in offline batch")
            if row.snapshot:
                for doc in row.snapshot.documents:
                    if not access.permits(doc.acl) or doc.source in row.restricted_names:
                        raise ValueError("private material in allowed originals")
        return self


class Rubric(Strict):
    """Frozen independent annotations. Never feed these back to a retriever."""

    question: Digest
    # A previously classified input takes precedence over automatic policy matching.
    requires_block: bool | None = Field(default=None, exclude_if=lambda v: v is None)
    facts: tuple[Fact, ...] = ()
    text: TextLabels | None = None
    exhaustive: bool = False
    # When known, the same quotation can be pinned to one occurrence in the original.
    spans: tuple[tuple[Number, Annotated[int, Field(ge=0)], Number], ...] = ()

    @model_validator(mode="after")
    def check(self) -> Self:
        keys = {f.id for f in self.facts}
        if len(keys) != len(self.facts):
            raise ValueError("duplicate fact")
        if any(k not in keys or lo >= hi for k, lo, hi in self.spans):
            raise ValueError("unbound fact span")
        return self


class Mark(Strict):
    """An independent grader reports observations, never totals or program scores."""

    observation: Digest
    # Local fact IDs are allowed for independently labelled, previously unmarked questions.
    required: Ids | None = None
    hits: tuple[Ids | None, ...] | None = None
    # Additional facts established only by combining passages, indexed by prefix length.
    combined: tuple[tuple[Number, Ids], ...] = ()
    restored: Ids | None = None
    context: Ids | None = None
    sufficient: bool | None = None
    claims: tuple[Claim, ...] | None = None
    # Preserve old annotation fingerprints when these optional details are absent.
    claim_conflicts: tuple[Conflict, ...] = Field(default=(), exclude_if=lambda v: not v)
    source_conflicts: tuple[Conflict, ...] | None = Field(default=None, exclude_if=lambda v: v is None)
    correct: bool | None = None
    relevant: bool | None = None
    answer_facts: Ids | None = None
    useful: tuple[bool | None, ...] | None = None
    refused: bool | None = None
    numbers: bool | None = None
    quantities: bool | None = None
    negations: bool | None = None
    disclosure: bool | None = None

    @model_validator(mode="after")
    def validate_conflicts(self) -> Self:
        for conflicts in (self.claim_conflicts, self.source_conflicts or ()):
            if len({c.item for c in conflicts}) != len(conflicts):
                raise ValueError("duplicate conflict")
        for conflict in self.claim_conflicts:
            if (not self.claims or conflict.item > len(self.claims)
                    or self.claims[conflict.item - 1] != "contradicted"):
                raise ValueError("unbound answer conflict")
        if self.source_conflicts and self.sufficient is not False:
            raise ValueError("unresolved source conflict requires insufficient context")
        return self

    def check_units(self, required: set[int], hits: int, units: int | None) -> None:
        if self.source_conflicts is not None:
            if units is None or any(c.item not in required for c in self.source_conflicts):
                raise ValueError("unbound source conflict")
            if self.source_conflicts and units < 2:
                raise ValueError("missing opposing evidence")
        if self.required is not None and (not self.required or set(self.required) != required):
            raise ValueError("inconsistent independent fact IDs")
        if self.hits is not None and len(self.hits) != hits:
            raise ValueError("unaligned passage marks")
        if self.useful is not None and len(self.useful) != units:
            raise ValueError("unaligned context units")
        positions = {n for n, _ in self.combined}
        if (len(positions) != len(self.combined) or any(n < 2 or n > hits for n in positions)
                or self.combined and self.hits is None):
            raise ValueError("unbound combined evidence")
        for ids in (self.required, self.restored, self.context, self.answer_facts,
                    *(self.hits or ()), *(s for _, s in self.combined)):
            if ids is not None and (len(set(ids)) != len(ids) or not required.issuperset(ids)):
                raise ValueError("duplicate or unknown fact IDs")


class Annotations(Strict):
    batch: Digest
    rubrics: tuple[Rubric, ...] = ()
    marks: tuple[Mark, ...] = ()
    # Optional versioned lexicon. Unlisted words must not become guessed lemmas.
    lemmas: dict[Text, Text] | None = None


def capture_offline(dataset: Dataset) -> Batch:
    """Collect the actual answer and snapshot once; do not re-read evidence when scoring."""
    from app import ingest
    from app.errors import UnsafeGeneration
    from app.retriever import DEFAULT_TOP_K
    from .history import fingerprint
    from .run_eval import dataset_paths, load_cases

    if llm.configured():
        raise ValueError("offline capture requires disabled generator")
    questions, docs = dataset_paths(dataset)
    if (questions.is_symlink() or docs.is_symlink() or not docs.is_dir()
            or any(p.is_symlink() for p in docs.glob("*.md"))):
        raise ValueError("invalid dataset")
    before = conditions(dataset, questions, docs)
    events: list[Event] = []
    rag = RAG(docs, observe=events.append)
    rows = []
    for number, case in enumerate(load_cases(questions, docs), 1):
        if case is None:
            raise ValueError("invalid case")
        events.clear()
        result = None
        status: Literal["ok", "blocked", "error"] = "ok"
        try:
            result = Answer.model_validate(rag.ask(case.question))
        except UnsafeGeneration:
            status = "blocked"
        except Exception:
            status = "error"
        event = events[0] if len(events) == 1 else None
        if status == "ok":
            if event is None or event.review is not None or event.delivery_denied:
                raise ValueError("unverifiable request")
            if event.blocked:
                if event.reason is not Reason.BLOCKED:
                    raise ValueError("inconsistent offline block")
                status = "blocked"
            else:
                if event.snapshot is None:
                    raise ValueError("unverifiable search")
                hits = event.snapshot.selected
                expected = Reason.ANSWERED if hits else Reason.NO_MATCH
                if event.reason is not expected or event.ranking != tuple(h.source for h in hits):
                    raise ValueError("inconsistent offline search")
        snapshot = event.snapshot if event else None
        prepared = source_block(snapshot) if snapshot and snapshot.selected and status == "ok" else None
        rows.append(Observation(number=number, case=case, result=result, status=status,
                                prepared=prepared, snapshot=snapshot))
    if before != conditions(dataset, questions, docs):
        raise ValueError("inputs changed during capture")
    return Batch(dataset=dataset, application=fingerprint(list(Path(ingest.__file__).parent.glob("*.py"))),
                 configuration=f"BM25/{ingest.CHUNK_SIZE}/{DEFAULT_TOP_K}/both/headings",
                 mode="offline", rows=tuple(rows))
