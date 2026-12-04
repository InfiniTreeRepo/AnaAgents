"""One tolerant JSON extractor for every LLM call."""
from __future__ import annotations

import json
import re
from typing import Any, Optional

__all__ = ["loads_lenient", "extract_json"]

_FENCE = re.compile(r"```(?:json)?", re.IGNORECASE)


def _strip_fences(s: str) -> str:
    return _FENCE.sub("", s)


def _strip_comments(s: str) -> str:
    """Remove // and /* */ comments that are NOT inside a string literal."""
    out = []
    i, n = 0, len(s)
    in_str = False
    while i < n:
        c = s[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(s[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            out.append(c)
            i += 1
            continue
        if c == "/" and i + 1 < n and s[i + 1] == "/":
            while i < n and s[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and s[i + 1] == "*":
            i += 2
            while i + 1 < n and not (s[i] == "*" and s[i + 1] == "/"):
                i += 1
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _strip_trailing_commas(s: str) -> str:
    """Remove `,` that immediately precedes a } or ], outside string literals."""
    out = []
    i, n = 0, len(s)
    in_str = False
    while i < n:
        c = s[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(s[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            out.append(c)
            i += 1
            continue
        if c == ",":
            j = i + 1
            while j < n and s[j] in " \t\r\n":
                j += 1
            if j < n and s[j] in "}]":
                i += 1
                continue
        out.append(c)
        i += 1
    return "".join(out)


def _first_balanced(s: str) -> Optional[str]:
    """The first balanced {...} block, ignoring braces inside strings."""
    start = None
    depth = 0
    in_str = False
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if in_str:
            if c == "\\":
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            if depth == 0:
                start = i
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0 and start is not None:
                return s[start:i + 1]
        i += 1
    return None


def loads_lenient(text: str) -> Optional[Any]:
    """Parse the top-level JSON object out of an LLM reply, or None."""
    if not text or not text.strip():
        return None
    for candidate in (text, _strip_fences(text)):
        block = _first_balanced(candidate)
        if block is None:
            continue
        for repair in (lambda x: x,
                       _strip_comments,
                       lambda x: _strip_trailing_commas(_strip_comments(x))):
            try:
                return json.loads(repair(block))
            except (json.JSONDecodeError, ValueError):
                continue
    return None


extract_json = loads_lenient
