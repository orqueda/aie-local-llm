"""Request formats for the embedder, reranker and parser, as their model cards define them."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn

from jinja2.sandbox import ImmutableSandboxedEnvironment

# From the embedding checkpoint's config_sentence_transformers.json.
EMBED_PREFIXES = {"query": "query: ", "passage": "passage: "}
# The same checkpoint's names for those two prefixes in /v2/embed's ``input_type``.
EMBED_INPUT_TYPES = {"query": "query", "passage": "document"}

PARSE_PROMPT = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
PARSE_MAX_TOKENS = 8744
# The model card suggests 1.1 against looping, which can drop lines that repeat on a page; 1.0 does
# not. vLLM applies the penalty to the output tokens.
PARSE_REPETITION_PENALTY = 1.0

_ZWNJ = "\u200c"


def root_url(base_url: str) -> str:
    """Strip ``/v1``: vLLM serves ``/classify``, ``/v2/embed`` and ``/version`` above it."""
    return base_url[: -len("/v1")] if base_url.endswith("/v1") else base_url


def escape_markers(text: str) -> str:
    """Stop user text from being tokenized as control tokens, as the model templates do."""
    return text.replace("[", "[" + _ZWNJ).replace("<", "<" + _ZWNJ)


def embed_input(text: str, kind: str) -> str:
    """The string to send as ``/v1/embeddings`` ``input`` for a ``query`` or ``passage``."""
    return EMBED_PREFIXES[kind] + escape_markers(text)


def embed_payload(model: str, inputs: list[str]) -> dict[str, Any]:
    return {"model": model, "input": inputs, "add_special_tokens": False}


def v2_embed_payload(model: str, texts: list[str], kind: str) -> dict[str, Any]:
    return {
        "model": model,
        "input_type": EMBED_INPUT_TYPES[kind],
        "inputs": [{"content": [{"type": "text", "text": t}]} for t in texts],
        "embedding_types": ["float"],
    }


def _pair_messages(query: str, document: str) -> list[dict[str, Any]]:
    return [
        {"role": "query", "content": [{"type": "text", "text": query}]},
        {"role": "document", "content": [{"type": "text", "text": document}]},
    ]


def classify_payload(model: str, query: str, document: str) -> dict[str, Any]:
    """One pair; the server renders it with its ``--chat-template``."""
    return {
        "model": model,
        "messages": _pair_messages(query, document),
        "add_special_tokens": False,
        "use_activation": False,
    }


def classify_batch_payload(model: str, prompts: list[str]) -> dict[str, Any]:
    """Several pairs already rendered with the model's template; same flags as a single pair."""
    return {"model": model, "input": prompts, "add_special_tokens": False, "use_activation": False}


def _raise_template_error(message: str) -> NoReturn:
    raise ValueError(message)


def load_pair_renderer(template_path: Path) -> Callable[[str, str], str]:
    """Render (query, document) pairs with a chat template, using the server's Jinja settings."""
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = _raise_template_error
    template = env.from_string(template_path.read_text(encoding="utf-8"))

    def render(query: str, document: str) -> str:
        return str(template.render(messages=_pair_messages(query, document)))

    return render


def parse_payload(
    model: str,
    data_url: str,
    max_tokens: int = PARSE_MAX_TOKENS,
    prompt: str = PARSE_PROMPT,
    repetition_penalty: float = PARSE_REPETITION_PENALTY,
) -> dict[str, Any]:
    """The parser takes a control-token task prompt, placed before the image."""
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_k": 1,
        "repetition_penalty": repetition_penalty,
        "skip_special_tokens": False,
    }
