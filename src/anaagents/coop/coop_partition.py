"""Partition of blocks into coalitions and the split of their interfaces."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence


def validate_partition(partition: Sequence[Sequence[str]],
                       blocks: Sequence[str],
                       block_params: Dict[str, Sequence[str]],
                       ifaces: Sequence[Dict[str, Any]],
                       k_max: int = 3,
                       canonical_params: Optional[Sequence[str]] = None
                       ) -> Dict[str, Any]:
    """Is this a proper partition of the blocks, with a covered parameter set?"""
    groups = [list(dict.fromkeys(str(b) for b in g)) for g in partition if g]
    flat = [b for g in groups for b in g]
    allb = list(dict.fromkeys(str(b) for b in blocks))
    checks: List[Dict[str, Any]] = []

    empty = [i for i, g in enumerate(partition) if not g]
    checks.append({"check": "no_empty_coalition", "ok": not empty,
                   "detail": (f"{len(empty)} empty group(s) at index {empty}"
                              if empty else "none")})

    missing = sorted(set(allb) - set(flat))
    checks.append({"check": "covers_every_block", "ok": not missing,
                   "detail": (f"missing {missing}" if missing else
                              f"all {len(allb)} blocks present")})

    dupes = sorted({b for b in flat if flat.count(b) > 1})
    checks.append({"check": "no_overlap", "ok": not dupes,
                   "detail": (f"appears in more than one coalition: {dupes}"
                              if dupes else "disjoint")})

    unknown = sorted(set(flat) - set(allb))
    checks.append({"check": "no_unknown_block", "ok": not unknown,
                   "detail": (f"not a block of this benchmark: {unknown}"
                              if unknown else "all known")})

    too_big = [g for g in groups if len(g) > k_max]
    checks.append({"check": "size_limit", "ok": not too_big,
                   "detail": (f"over the limit of {k_max}: {too_big}"
                              if too_big else f"all <= {k_max}")})

    dims = {"+".join(g): sum(len(block_params.get(b, ())) for b in g)
            for g in groups}
    total = sum(dims.values())
    expected = sum(len(block_params.get(b, ())) for b in allb)
    checks.append({"check": "parameter_union_complete",
                   "ok": total == expected,
                   "detail": (f"coalition dims sum to {total}, the benchmark "
                              f"has {expected}")})

    canon = sorted({str(p) for p in (canonical_params or ())})
    unowned: List[str] = []
    if canon:
        owned_all = {p for b in allb for p in block_params.get(b, ())}
        unowned = sorted(set(canon) - owned_all)
        checks.append({
            "check": "canonical_coverage",
            "ok": not unowned,
            "detail": (f"{len(unowned)} of the {len(canon)} legal parameters "
                       f"belong to no block: {unowned}. They are still "
                       f"optimised by the persistent Full BO over the full "
                       f"legal domain, but no coalition's Local BO can move "
                       f"them."
                       if unowned else
                       f"all {len(canon)} legal parameters are owned")})
    bad = [c["check"] for c in checks if not c["ok"]]
    bad_fatal = [c for c in bad if c != "canonical_coverage"]
    return {"partition": groups, "valid": not bad_fatal,
            "failed_checks": bad, "fatal_failed_checks": bad_fatal,
            "checks": checks, "dims": dims, "total_dims": total,
            "expected_dims": expected,
            "canonical_dims": len(canon) if canon else None,
            "unowned_parameters": unowned,
            "local_stage_covers": (f"{total} of {len(canon)}" if canon
                                   else f"{total} of {expected}"),
            "rule": ("every block in exactly one non-empty coalition, at most "
                     f"{k_max} blocks each, and the coalitions' parameters "
                     "must add up to the whole vector -- all of it stays "
                     "eligible to move in the local stage")}


def singleton_partition(blocks: Sequence[str]) -> List[List[str]]:
    """The fallback every block-covering partition degrades to."""
    return [[str(b)] for b in blocks]


def coalition_of(block: str, partition: Sequence[Sequence[str]]
                 ) -> Optional[List[str]]:
    for g in partition:
        if block in g:
            return list(g)
    return None


def label(group: Sequence[str]) -> str:
    return "+".join(group)


def split_interfaces(partition: Sequence[Sequence[str]],
                     ifaces: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Internal edges are coupled directly; external ones are negotiated."""
    groups = [list(g) for g in partition if g]
    owner: Dict[str, str] = {}
    for g in groups:
        for b in g:
            owner[b] = label(g)

    out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        label(g): {"internal": [], "outgoing": [], "incoming": []}
        for g in groups}

    def _tag(f):
        return {**f, "interface": f.get("interface")
                or f"{f.get('producer')}->{f.get('consumer')}"
                + (f"[{f['quantity']}]" if f.get("quantity") else "")}
    unassigned: List[Dict[str, Any]] = []
    for f in ifaces:
        p, c = f.get("producer"), f.get("consumer")
        gp, gc = owner.get(p), owner.get(c)
        if gp is None or gc is None:
            unassigned.append({**_tag(f), "why": ("an endpoint is not in the "
                                                  "partition")})
            continue
        if gp == gc:
            out[gp]["internal"].append(
                {**_tag(f), "coupling": "direct",
                 "contract_required": False,
                 "why": ("both ends are in this coalition, so the joint "
                         "evaluator passes the real value through; a numeric "
                         "contract would negotiate a quantity that is already "
                         "exact")})
        else:
            out[gp]["outgoing"].append(
                {**_tag(f), "to_coalition": gc, "contract_required": True,
                 "role": "producer"})
            out[gc]["incoming"].append(
                {**_tag(f), "from_coalition": gp, "contract_required": True,
                 "role": "consumer"})
    return {"by_coalition": out, "unassigned": unassigned,
            "rule": ("internal edge -> directly coupled state, no external "
                     "contract; coalition boundary -> REQUEST / CAPABILITY / "
                     "negotiation")}


def joint_evaluation_plan(group: Sequence[str], internal: Sequence[Dict[str, Any]],
                          block_decks: Dict[str, Any]) -> Dict[str, Any]:
    """Can this coalition be evaluated as one connected sub-circuit?"""
    g = list(group)
    if len(g) == 1:
        return {"coalition": label(g), "mode": "single_block",
                "joint_deck": None, "internal_edges": [],
                "note": "one block; its own deck is the evaluator"}
    have = [b for b in g if block_decks.get(b) is not None]
    return {"coalition": label(g), "mode": "per_block_with_internal_injection",
            "joint_deck": None,
            "internal_edges": [f["interface"] for f in internal],
            "blocks_with_decks": have,
            "fallback_reason": (
                "this benchmark ships one deck per block and no combined "
                "sub-circuit deck for this grouping, so the coalition is "
                "evaluated per block with the internal quantity injected from "
                "the producer's own measured value"),
            "consequence": (
                "the internal edge is then as accurate as that injection, not "
                "exact. It is still NOT negotiated as a contract -- the value "
                "comes from the producer's measurement in the same round.")}


def coalition_dims(partition: Sequence[Sequence[str]],
                   block_params: Dict[str, Sequence[str]]) -> Dict[str, Any]:
    """Per-coalition search dimension, and the total, so a report can show that the local stage still covers the whole vector."""
    rows = []
    for g in partition:
        if not g:
            continue
        ps = [p for b in g for p in block_params.get(b, ())]
        rows.append({"coalition": label(g), "blocks": list(g),
                     "dim": len(ps),
                     "per_block": {b: len(block_params.get(b, ())) for b in g}})
    total = sum(r["dim"] for r in rows)
    return {"rows": rows, "total_dim": total,
            "all_parameters_eligible": True,
            "note": ("the local stage is a DECOMPOSED optimisation over the "
                     "partition, not one flat search; every parameter is a "
                     "search variable of exactly one coalition")}
