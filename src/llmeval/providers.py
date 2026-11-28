"""Model providers. A provider is anything with `complete(prompt, *, system, model, temperature) -> str`."""

from __future__ import annotations

import os
from typing import Callable, Protocol


class Provider(Protocol):
    name: str

    def complete(self, prompt: str, *, system: str = "", model: str = "",
                 temperature: float = 0.0) -> str: ...


class FunctionProvider:
    """Wrap any function(prompt) -> str. Handy for tests, local models or other SDKs."""

    def __init__(self, fn: Callable[[str], str], name: str = "function"):
        self.fn = fn
        self.name = name

    def complete(self, prompt: str, *, system: str = "", model: str = "",
                 temperature: float = 0.0) -> str:
        return self.fn(prompt)


class AnthropicProvider:
    """Anthropic models via the official `anthropic` SDK (pip install llm-decision-eval[anthropic])."""

    name = "anthropic"

    def __init__(self, api_key: str | None = None, max_tokens: int = 1024):
        try:
            import anthropic  # noqa: PLC0415
        except ImportError as e:  # pragma: no cover - depends on optional extra
            raise RuntimeError("install the optional dependency: pip install anthropic") from e
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("set ANTHROPIC_API_KEY or pass api_key")
        self._client = anthropic.Anthropic(api_key=key)
        self.max_tokens = max_tokens

    def complete(self, prompt: str, *, system: str = "", model: str = "",
                 temperature: float = 0.0) -> str:  # pragma: no cover - network
        if not model:
            raise ValueError("pass a model name, e.g. --model <your model id>")
        kwargs = dict(model=model, max_tokens=self.max_tokens, temperature=temperature,
                      messages=[{"role": "user", "content": prompt}])
        if system:
            kwargs["system"] = system
        msg = self._client.messages.create(**kwargs)
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
