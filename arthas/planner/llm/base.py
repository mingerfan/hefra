"""The JSON request and reply types used by both Arthas planning policies."""
from dataclasses import asdict, dataclass, field
import hashlib
import json


class LLMError(Exception):
    """A configuration, transport or response failure. Never log provider response bodies."""


def digest(value):
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Request:
    instructions: str
    input: str
    model: str = ""
    temperature: float | None = 0.0
    max_output_tokens: int = 4096

    @property
    def digest(self):
        # Keep the canonical request fields used by the original Arthas JSON policy.
        return digest(dict(asdict(self), response_format="json_object", schema=None, thinking=False))


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Reply:
    text: str
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    truncated: bool = False

    @property
    def digest(self):
        return digest(self.text)
