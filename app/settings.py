"""Local model settings. Read once on startup, never search the working directory."""

from collections.abc import Mapping
from functools import cache
import os
from pathlib import Path
import re
from typing import Self

from pydantic import Field, HttpUrl, SecretStr, ValidationError, field_validator, model_validator

from .access import Contract

ROOT_ENV = Path(__file__).resolve().parents[1] / ".env"
DEFAULT_MODEL = "qwen2.5:7b"


class ModelSettings(Contract):
    base_url: str
    model: str
    api_key: SecretStr = Field(exclude=True, repr=False)

    @field_validator("base_url")
    @classmethod
    def provider(cls, value: str) -> str:
        if not value:
            return ""
        if (not re.match(r"https?://[^/]", value)
                or re.search(r"[\s\\?#\x00-\x1f\x7f]", value)):
            raise ValueError("expected an HTTP(S) API base address")
        url = HttpUrl(value)
        if url.username is not None or url.password is not None:
            raise ValueError("credentials are not permitted in the address")
        return str(url).rstrip("/")

    @field_validator("api_key")
    @classmethod
    def header_value(cls, key: SecretStr) -> SecretStr:
        if not re.fullmatch(r"[!-~]*", key.get_secret_value()):
            raise ValueError("invalid API key format")
        return key

    @model_validator(mode="after")
    def model_name(self) -> Self:
        if (self.base_url and not self.model) or re.search(r"[\s\x00-\x1f\x7f]", self.model):
            raise ValueError("invalid model name")
        return self


class Settings(Contract):
    generator: ModelSettings
    judge: ModelSettings
    judge_enabled: bool = False
    chunk_size: int = Field(default=200, gt=0)

    @field_validator("judge_enabled", mode="before")
    @classmethod
    def review_switch(cls, value: object) -> object:
        if isinstance(value, str):
            value = value.strip().lower()
            if value in ("true", "1"):
                return True
            if value in ("false", "0", ""):
                return False
        return value

    @field_validator("chunk_size", mode="before")
    @classmethod
    def positive_size(cls, value: object) -> object:
        if isinstance(value, str) and value.isascii() and value.isdecimal():
            return int(value)
        return value


def _read_file(path: Path) -> dict[str, str]:
    """Simple UTF-8 KEY=value lines. No interpolation, shell or execution."""
    if path.is_symlink():
        raise ValueError("configuration must be a regular file")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeError):
        raise ValueError("cannot read local model settings") from None
    values: dict[str, str] = {}
    for number, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not re.fullmatch(r"[A-Za-z_]\w*", key) or key in values:
            raise ValueError(f"invalid or repeated setting on line {number}")
        value = value.strip()
        if value.startswith(("'", '"')):
            if len(value) < 2 or value[-1] != value[0]:
                raise ValueError(f"unclosed quote on line {number}")
            value = value[1:-1]
        values[key] = value
    return values


def load_settings(path: Path = ROOT_ENV, env: Mapping[str, str] = os.environ) -> Settings:
    values = _read_file(path)

    def role(prefix: str) -> ModelSettings:
        def get(field: str, default: str = "") -> str:
            name = prefix + "_" + field
            return env.get(name, values.get(name, default))

        try:
            return ModelSettings(
                base_url=get("BASE_URL"), model=get("MODEL", DEFAULT_MODEL),
                api_key=SecretStr(get("API_KEY")),
            )
        except ValidationError as exc:
            field = exc.errors(include_input=False, include_context=False)[0]["loc"]
            name = str(field[0]).upper() if field else "MODEL"
            raise ValueError(f"invalid model setting {prefix}_{name}") from None

    data: dict[str, object] = {"generator": role("LLM"), "judge": role("JUDGE")}
    for key in ("CHUNK_SIZE", "JUDGE_ENABLED"):
        if key in env or key in values:
            data[key.lower()] = env[key] if key in env else values[key]
    try:
        return Settings.model_validate(data)
    except ValidationError as exc:
        field = exc.errors(include_input=False, include_context=False)[0]["loc"]
        if field == ("judge_enabled",):
            raise ValueError("invalid JUDGE_ENABLED: expected true, false, 1 or 0") from None
        raise ValueError("invalid CHUNK_SIZE: expected a positive integer") from None


@cache
def startup_settings() -> Settings:
    """Use one immutable set of effective values across ingestion and model calls."""
    return load_settings()
