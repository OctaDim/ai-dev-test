"""Prepare fresh, offline copies of a reviewed flat Markdown corpus.

Only use 'access' on a trusted legacy snapshot whose assignments were verified
separately. The application never reads legacy permissions or calls this tool.
"""

import argparse
import re
import stat
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from app.access import Metadata, parse_document

LABEL = re.compile(r"^[^.:]+: ")


def migrate(text: str, newline: str) -> str:
    lines = text.splitlines(keepends=True)
    declarations = [
        i for i, line in enumerate(lines) if re.match(r"\s*доступ\s*:", line, re.I)
    ]
    if len(declarations) != 1:
        raise ValueError("ambiguous legacy permissions")
    position = declarations[0]
    if position and (
        not lines[0].startswith("# ")
        or any(
            not line.strip() or line.startswith(("#", ">", "~~~", "```"))
            for line in lines[1:position]
        )
    ):
        raise ValueError("unverified legacy header")
    label = lines.pop(position).rstrip("\r\n")
    match = re.fullmatch(r"Доступ: ([a-z_]+)", label)
    if not match:
        raise ValueError("invalid legacy label")
    metadata = Metadata.model_validate({"access": match[1]})
    return newline.join(("---", f"access: {metadata.access}", "---", "")) + "".join(
        lines
    )


def structure(body: str, newline: str) -> str:
    """Only split plain paragraph runs. Leave tables and their rows together."""
    if body.startswith(("\r", "\n")):
        return body
    blocks = []
    for block in re.split(r"(?:\r?\n){2,}", body.rstrip("\r\n")):
        lines = block.splitlines()
        if not lines:
            continue
        if lines[0].startswith("# "):
            blocks.append(lines.pop(0))
        if any(
            line.startswith(("|", ">", " ", "-", "#", "~~~", "```")) for line in lines
        ):
            blocks.append(newline.join(lines))
            continue
        all_paragraphs_labeled = len(lines) > 1 and all(
            LABEL.match(line) for line in lines
        )
        for line in lines:
            items = re.split(r"(?<=\.) (?=[^.:]+: )", line)
            if len(items) > 1 and all(LABEL.match(item) for item in items):
                blocks.append(newline.join("- " + item for item in items))
            elif all_paragraphs_labeled:
                title, content = line.split(": ", 1)
                blocks.extend(["## " + title + ":", content])
            else:
                blocks.append(line)
    formatted = newline + (newline * 2).join(blocks)
    return formatted + (newline if body.endswith("\n") else "")


def prepare(source: Path, target: Path, stage: str) -> None:
    if source.is_symlink() or stage not in ("access", "format"):
        raise ValueError("invalid migration")
    prepared = []
    for path in sorted(source.iterdir()):
        if (
            path.is_symlink()
            or not path.is_file()
            or path.suffix != ".md"
            or path.name == "README.human.md"
            or path.name.startswith(".")
        ):
            raise ValueError("unexpected input")
        text = path.read_bytes().decode("utf-8")
        newline = "\r\n" if text.partition("\n")[0].endswith("\r") else "\n"
        if stage == "access":
            result = migrate(text, newline)
        else:
            header, separator, body = text.partition(newline + "---" + newline)
            if not separator:
                raise ValueError("missing header")
            result = header + separator + structure(body, newline)
        if parse_document(result.replace("\r\n", "\n")) is None:
            raise ValueError("invalid output")
        prepared.append(
            (path, result.encode("utf-8"), stat.S_IMODE(path.stat().st_mode))
        )
    if not prepared:
        raise ValueError("empty snapshot")

    if target.exists() or target.is_symlink():
        raise FileExistsError("destination already exists")
    with TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / "prepared"
        staged.mkdir(mode=0o700)
        for path, data, mode in prepared:
            output = staged / path.name
            with output.open("xb") as stream:
                stream.write(data)
            output.chmod(mode & 0o777)
        staged.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("access", "format"))
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    try:
        prepare(args.source, args.target, args.stage)
    except (ValueError, OSError):
        sys.exit(
            "Preparation failed. Verify the snapshot and use a new output directory."
        )
