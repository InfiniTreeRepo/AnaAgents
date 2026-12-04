"""Block decks adapted to the current interface (boundary) values."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional


def _f(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x and abs(x) != float("inf") else None


def _fmt(v: float) -> str:
    return repr(float(v))


def set_param(lines: List[str], name: str, value: float) -> Dict[str, Any]:
    """Rewrite `.param <name>=<...>`."""
    pat = re.compile(r"\b%s\s*=\s*(\S+)" % re.escape(name))
    for i, ln in enumerate(lines):
        if ".param" not in ln:
            continue
        m = pat.search(ln)
        if m:
            old = m.group(1)
            lines[i] = ln[:m.start()] + f"{name}={_fmt(value)}" + ln[m.end():]
            return {"param": name, "matched": True, "old": old,
                    "new": _fmt(value), "line": i + 1}
    return {"param": name, "matched": False, "old": None,
            "new": _fmt(value), "line": None,
            "note": (f"no `.param {name}=` line in this deck; nothing was "
                     f"injected and the deck still uses its own default")}


def drop_uic(lines: List[str]) -> Dict[str, Any]:
    """Remove `uic` from the transient card."""
    pat = re.compile(r"^(\s*tran\b.*?)\s+uic\s*$", re.I)
    for i, ln in enumerate(lines):
        m = pat.match(ln.rstrip())
        if m:
            lines[i] = m.group(1)
            return {"edit": "drop_uic", "applied": True, "line": i + 1,
                    "old": ln.strip(), "new": m.group(1).strip()}
    return {"edit": "drop_uic", "applied": False, "line": None,
            "note": "this deck's transient card carries no `uic`"}


def rel_err(local: Optional[float], full: Optional[float]) -> Optional[float]:
    """Relative difference on a stable denominator."""
    l, f = _f(local), _f(full)
    if l is None or f is None:
        return None
    den = max(abs(f), abs(l), 1e-12)
    return abs(l - f) / den


def replace_internal_source(lines: List[str], node: str, param: str,
                            value: float, driver_element: str,
                            ) -> Dict[str, Any]:
    """Drive `node` from a stiff source so a negotiated value actually applies."""
    out = lines
    dangling = f"{node}_src_disconnected"
    disconnected, skipped_in_subckt, depth = [], [], 0
    for i, ln in enumerate(out):
        s = ln.strip()
        low = s.lower()
        if low.startswith(".subckt"):
            depth += 1
            continue
        if low.startswith(".ends"):
            depth = max(0, depth - 1)
            continue
        if not s or s.startswith("*") or s.startswith("."):
            continue
        tok = s.split()
        if not tok:
            continue
        if tok[0].lower() != driver_element.lower():
            if depth == 0 and node in tok[1:]:
                skipped_in_subckt.append({"line": i + 1, "element": tok[0],
                                          "kept": "not the declared driver"})
            continue
        if depth > 0:
            skipped_in_subckt.append({"line": i + 1, "element": tok[0],
                                      "kept": "inside a .subckt body"})
            continue
        bare = []
        for t in tok[1:]:
            if t.startswith("{") or "=" in t:
                break
            bare.append(t)
        if node not in bare:
            continue
        rebuilt = [tok[0]] + [dangling if t == node else t for t in tok[1:]]
        out[i] = " ".join(rebuilt)
        disconnected.append({"line": i + 1, "element": tok[0], "old": s,
                             "new": out[i]})

    ctrl = next((i for i, l in enumerate(out)
                 if l.strip().lower().startswith(".control")), len(out))
    last_param = max((i for i, l in enumerate(out[:ctrl])
                      if l.strip().lower().startswith(".param")), default=-1)
    src = [f".param {param}={_fmt(value)}",
           f"V{param} {node} 0 dc {{{param}}}"]
    at = last_param + 1 if last_param >= 0 else 0
    out[at:at] = src
    return {"node": node, "param": param, "value": _f(value),
            "driver_element": driver_element, "lines_mutated_in_place": True,
            "disconnected": disconnected,
            "left_connected": skipped_in_subckt,
            "source_added_at_line": at + 1, "source_lines": src,
            "driver_found": bool(disconnected),
            "tradeoff": ("the node is now stiff, so the consumer no longer "
                         "loads the producer; the reverse loading the original "
                         "deck instantiated a real refgen to capture is gone"),
            "note": ("the deck's documented `r_ref_src` hook was never wired "
                     "to an element, so this is the only way an external value "
                     "reaches the simulation")}
