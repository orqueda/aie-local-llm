"""The gateway's request formats, plus rendering the reranker's template for batched scoring."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import NoReturn

from jinja2.sandbox import ImmutableSandboxedEnvironment

from app.services.adapters.formats import (
    EMBED_INPUT_TYPES,
    EMBED_PREFIXES,
    PARSE_MAX_TOKENS,
    PARSE_PROMPT,
    PARSE_REPETITION_PENALTY,
    classify_batch_payload,
    classify_payload,
    embed_input,
    embed_payload,
    escape_markers,
    pair_messages,
    parse_payload,
    v2_embed_payload,
)
from app.services.reverse_proxy import root_url

__all__ = [
    "EMBED_INPUT_TYPES",
    "EMBED_PREFIXES",
    "PARSE_MAX_TOKENS",
    "PARSE_PROMPT",
    "PARSE_REPETITION_PENALTY",
    "classify_batch_payload",
    "classify_payload",
    "embed_input",
    "embed_payload",
    "escape_markers",
    "load_pair_renderer",
    "parse_payload",
    "root_url",
    "v2_embed_payload",
]


def _raise_template_error(message: str) -> NoReturn:
    raise ValueError(message)


def load_pair_renderer(template_path: Path) -> Callable[[str, str], str]:
    """Render (query, document) pairs with a chat template, using the server's Jinja settings."""
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = _raise_template_error
    template = env.from_string(template_path.read_text(encoding="utf-8"))

    def render(query: str, document: str) -> str:
        return str(template.render(messages=pair_messages(query, document)))

    return render
