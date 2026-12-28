"""Read installation-specific instructions at startup, without example fallbacks."""

from pathlib import Path
from typing import Annotated

from pydantic import Field, TypeAdapter, ValidationError

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
MAX_INSTRUCTION_BYTES = 1_048_576
Instruction = Annotated[str, Field(strict=True, pattern=r"\S")]
_instruction = TypeAdapter(Instruction)


def load_instruction(path: Path) -> str | None:
    try:
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            return None
        with path.open("rb") as stream:
            data = stream.read(MAX_INSTRUCTION_BYTES + 1)
        if len(data) > MAX_INSTRUCTION_BYTES or b"\x00" in data:
            return None
        return _instruction.validate_python(data.decode("utf-8"))
    except (OSError, UnicodeError, ValidationError):
        return None


# An empty instruction cannot form a valid system message. Offline retrieval
# still works without either model's local files.
RULES = load_instruction(PROMPTS / "generator.md") or ""
