"""LLM client for a self-hosted OpenAI-compatible endpoint (e.g. Ollama)."""
from __future__ import annotations

import os

def sampling() -> tuple:
    """(temperature, seed) for this run, from ANAAGENTS_LLM_TEMPERATURE / ANAAGENTS_LLM_SEED."""
    t = float(os.environ.get("ANAAGENTS_LLM_TEMPERATURE", "0.0"))
    s = os.environ.get("ANAAGENTS_LLM_SEED")
    return t, (int(s) if s not in (None, "") else None)


def _timeout(default: float = 300.0) -> float:
    """Read timeout, overridable via ANAAGENTS_LLM_TIMEOUT."""
    try:
        return float(os.environ.get("ANAAGENTS_LLM_TIMEOUT", default))
    except (TypeError, ValueError):
        return default


def _max_tokens(default: int = 8000) -> int:
    """Generation cap, overridable via ANAAGENTS_LLM_MAX_TOKENS."""
    try:
        return int(os.environ.get("ANAAGENTS_LLM_MAX_TOKENS", default))
    except (TypeError, ValueError):
        return default


def call_llm(prompt: str, model: str = "oss:gpt-oss:120b",
             max_tokens: int = None, timeout: float = None) -> str:
    """Single non-streaming completion; returns the raw text."""
    model = os.environ.get("ANAAGENTS_LLM_FORCE_MODEL") or model
    timeout = _timeout() if timeout is None else timeout
    max_tokens = _max_tokens() if max_tokens is None else max_tokens
    if model.startswith(("local:", "oss:")):
        return _local(prompt, model.split(":", 1)[1], max_tokens, timeout)
    raise ValueError(f"call_llm: model must be 'local:<name>' or 'oss:<name>', got {model!r}")


def _local(prompt: str, model: str, max_tokens: int, timeout: float) -> str:
    """Self-hosted OpenAI-compatible endpoint (vLLM/TGI/Ollama/LM Studio/...)."""
    import requests
    base = os.environ.get("ANAAGENTS_LOCAL_LLM_BASE_URL", "http://localhost:11434/v1")
    key = os.environ.get("ANAAGENTS_LOCAL_LLM_KEY", "EMPTY")
    temperature, seed = sampling()
    if seed is not None and base.rstrip("/").endswith("/v1"):
        native = base.rstrip("/")[: -len("/v1")] + "/api/chat"
        r = requests.post(
            native,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": model,
                  "messages": [{"role": "user", "content": prompt}],
                  "stream": False,
                  "options": {"temperature": temperature, "seed": int(seed),
                              "num_predict": max_tokens}},
            timeout=timeout,
        )
        r.raise_for_status()
        msg = r.json().get("message") or {}
        text = msg.get("content") or ""
        if not text.strip():
            raise RuntimeError(
                f"local LLM {model!r} returned empty content via {native} "
                f"(done_reason={r.json().get('done_reason')!r}, "
                f"thinking_chars={len(msg.get('thinking') or '')}, "
                f"num_predict={max_tokens}). A reasoning model can spend the "
                f"whole budget before the answer starts."
            )
        return text
    r = requests.post(
        base.rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": model,
              "messages": [{"role": "user", "content": prompt}],
              "max_tokens": max_tokens, "temperature": temperature},
        timeout=timeout,
    )
    r.raise_for_status()
    choice = r.json()["choices"][0]
    text = choice["message"]["content"] or ""
    if choice.get("finish_reason") == "length" and text.strip():
        raise RuntimeError(
            f"local LLM {model!r} hit the token cap mid-answer "
            f"(max_tokens={max_tokens}, returned {len(text)} chars, "
            f"reasoning_chars={len(choice['message'].get('reasoning') or '')}). "
            f"Raise ANAAGENTS_LLM_MAX_TOKENS."
        )
    if not text.strip():
        raise RuntimeError(
            f"local LLM {model!r} returned empty content "
            f"(finish_reason={choice.get('finish_reason')!r}, "
            f"reasoning_chars={len(choice['message'].get('reasoning') or '')}, "
            f"max_tokens={max_tokens}). If finish_reason=='length', the "
            f"reasoning trace consumed the token budget -- raise max_tokens."
        )
    return text
