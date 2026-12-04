"""Provenance-logged LLM access for the cooperative method."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_GIT: Optional[str] = None


def git_sha() -> str:
    global _GIT
    if _GIT is None:
        try:
            _GIT = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        except Exception:
            _GIT = "unknown"
    return _GIT


def sha16(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


_WORD_DIGIT = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
               "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"}


def _repair_numeric_words(text: str) -> str:
    """Repair two things gpt-oss does that make otherwise-valid JSON unparsable."""
    import re as _re
    out = text
    for ch in ("‐", "‑", "‒", "–", "—", "−"):
        out = out.replace(ch, "-")
    out = out.replace(" ", " ")

    def _fix(m):
        word = m.group(2).lower()
        return f"{m.group(1)}{_WORD_DIGIT[word]}" if word in _WORD_DIGIT else m.group(0)

    out = _re.sub(r"(\d+\.)\s*([A-Za-z]+)", _fix, out)
    return out


class LLMLogger:
    """Appends one JSON record per LLM call and keeps them in memory too."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: List[Dict[str, Any]] = []

    def call(self, role: str, prompt: str, *, block: Optional[str] = None,
             phase: str = "", expect_json: bool = True,
             timeout: Optional[float] = None) -> Dict[str, Any]:
        """Make the call, log it, return {"text", "parsed", "record"}."""
        from anaagents.llm.api_client import call_llm
        from anaagents.llm.json_parse import loads_lenient

        model_req = os.environ.get("ANAAGENTS_LLM_FORCE_MODEL", "local:gpt-oss:120b")
        endpoint = os.environ.get("ANAAGENTS_LOCAL_LLM_BASE_URL", "http://localhost:11434/v1")
        t0 = time.time()
        err = None
        text = ""
        try:
            text = call_llm(prompt, model=model_req, timeout=timeout)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        dt = time.time() - t0
        parsed = loads_lenient(text) if (expect_json and text) else None
        if parsed is None and expect_json and text:
            parsed = loads_lenient(_repair_numeric_words(text))

        rec = {
            "idx": len(self.records),
            "phase": phase,
            "role": role,
            "block": block,
            "provider": "self-hosted OpenAI-compatible HTTP (ollama)",
            "model_requested": model_req,
            "model_resolved": model_req.split(":", 1)[-1] if model_req.startswith(
                ("local:", "oss:")) else model_req,
            "endpoint": endpoint,
            "prompt_sha256_16": sha16(prompt),
            "prompt_chars": len(prompt),
            "response_sha256_16": sha16(text),
            "response_chars": len(text),
            "parsed_ok": parsed is not None,
            "latency_s": round(dt, 2),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git_sha": git_sha(),
            "error": err,
        }
        self.records.append(rec)
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        with open(self.path.with_suffix(".texts.jsonl"), "a") as fh:
            fh.write(json.dumps({"idx": rec["idx"], "role": role, "block": block,
                                 "phase": phase, "prompt": prompt, "response": text}) + "\n")
        return {"text": text, "parsed": parsed, "record": rec}

    def summary(self) -> Dict[str, Any]:
        models = sorted({r["model_resolved"] for r in self.records})
        return {"n_calls": len(self.records), "models_used": models,
                "endpoints": sorted({r["endpoint"] for r in self.records}),
                "n_parse_fail": sum(1 for r in self.records if not r["parsed_ok"]),
                "n_errors": sum(1 for r in self.records if r["error"]),
                "total_latency_s": round(sum(r["latency_s"] for r in self.records), 1)}
