"""Publish only validated, anonymous measurements. No detailed mode in this module."""

import os
from pathlib import Path
import tempfile

from pydantic import Field, TypeAdapter

from .history import Digest, Preview, Run
from .measure import Phase
from .metrics import Score


class ExportRow(Score):
    application: Digest
    questions: Digest
    documents: Digest
    evaluator: Digest
    preview: Preview
    index_bytes: int = Field(ge=0)
    resources: Phase | None


_rows = TypeAdapter(list[ExportRow])


def serialize(report: Run) -> bytes:
    report = Run.model_validate(report)
    if report.profile is None or report.previews is None:
        raise ValueError("missing measurements")
    rows = [
        ExportRow(
            **case.model_dump(),
            application=report.application,
            questions=report.conditions.questions,
            documents=report.conditions.documents,
            evaluator=report.conditions.evaluator,
            preview=preview,
            index_bytes=report.profile.index_bytes,
            resources=resources,
        )
        for case, preview, resources in zip(
            report.cases, report.previews, report.profile.requests, strict=True
        )
    ]
    payload = _rows.dump_json(rows)
    if _rows.validate_json(payload, strict=True) != rows:
        raise ValueError("invalid export")
    return payload


def publish(report: Run) -> None:
    """Replace the previous file only after the new payload has been verified."""
    _replace(serialize(report))


def _replace(payload: bytes) -> None:
    target = Path("eval/results.json")
    if target.parent.is_symlink() or target.is_symlink():
        raise ValueError("invalid destination")
    stream = tempfile.NamedTemporaryFile(dir=target.parent, delete=False)
    try:
        with stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stream.name, target)
    except BaseException:
        Path(stream.name).unlink(missing_ok=True)
        raise
