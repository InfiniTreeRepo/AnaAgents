#!/usr/bin/env python3
"""Point the SPICE netlists at this checkout."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TREE = REPO / "layout-aware"
STAMP = TREE / ".netlist_root"
PLACEHOLDER = "@ANAAGENTS_ROOT@"
SUFFIXES = {".cir", ".sp", ".spice", ".yaml", ".yml"}


def files():
    for p in sorted(TREE.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUFFIXES and "tmp" not in p.parts:
            yield p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true",
                    help="report only; exit 1 if any file needs rewriting")
    args = ap.parse_args()

    root = str(REPO)
    olds = [PLACEHOLDER]
    if STAMP.exists():
        prev = STAMP.read_text().strip()
        if prev and prev != root:
            olds.append(prev)

    stale = []
    for p in files():
        text = p.read_text(errors="ignore")
        new = text
        for old in olds:
            new = new.replace(old + "/layout-aware/", root + "/layout-aware/")
        if new != text:
            stale.append(p)
            if not args.check:
                p.write_text(new)

    if args.check:
        for p in stale:
            print(f"stale: {p.relative_to(REPO)}")
        print(f"{len(stale)} file(s) need rewriting" if stale
              else "all netlist paths point at this checkout")
        return 1 if stale else 0
    STAMP.write_text(root + "\n")
    print(f"rewrote {len(stale)} file(s) to {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
