"""
Shared model factory + helpers for the LangChain Part 1 examples.

Pick a provider with the LC_PROVIDER env var, or the PROVIDER constant at the
top of each example:
    "claude"  -> Claude Sonnet 4.6 (cloud; needs ANTHROPIC_API_KEY)
    "ollama"  -> qwen3.5:4b         (local; no key)

Run the examples from this directory so `import _models` resolves, e.g.:
    python 01_chat_models.py
    LC_PROVIDER=ollama python 01_chat_models.py
"""
from __future__ import annotations

import os

from langchain_anthropic import ChatAnthropic
from langchain_ollama import ChatOllama


def get_model(provider: str = "claude", **overrides):
    """Return a chat model. The downstream interface is identical either way."""
    provider = provider.lower()

    if provider in ("claude", "anthropic"):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Export it, or run with "
                "LC_PROVIDER=ollama to use the local model instead."
            )
        params = dict(
            model="claude-sonnet-4-6",
            max_tokens=4096,
            thinking={"type": "adaptive"},  # Claude decides how much to think
            # "medium thinking" = cap that depth via the effort parameter.
            # If your installed anthropic SDK rejects `output_config`, delete the
            # line below — adaptive thinking still runs without it.
            model_kwargs={"output_config": {"effort": "medium"}},
        )
        params.update(overrides)
        return ChatAnthropic(**params)

    if provider in ("ollama", "qwen", "local"):
        params = dict(model="qwen3.5:4b", temperature=0)
        params.update(overrides)
        return ChatOllama(**params)

    raise ValueError(f"Unknown provider {provider!r}; use 'claude' or 'ollama'.")


def as_text(message) -> str:
    """Return just the answer text, robust across providers and versions.

    Claude with thinking on returns `.content` as a LIST of blocks
    (a thinking block + a text block); Ollama returns a plain string. `.text`
    may be a property or a method depending on version — cover every case, and
    fall back to filtering text blocks out of `.content`.
    """
    t = getattr(message, "text", None)
    if callable(t):
        t = t()
    if isinstance(t, str) and t:
        return t

    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    return "".join(
        b.get("text", "")
        for b in content
        if isinstance(b, dict) and b.get("type") == "text"
    )


def banner(provider: str, model) -> None:
    name = getattr(model, "model", "?")
    print(f"\n{'=' * 60}\nProvider: {provider}   Model: {name}\n{'=' * 60}")
