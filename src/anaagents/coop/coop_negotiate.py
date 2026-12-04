"""Grounded interface characterisation and negotiation."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

AGREED = "AGREED"
PENDING_REQUEST = "PENDING_REQUEST"
PENDING_CAPABILITY = "PENDING_CAPABILITY"
UNRESOLVED_CONFLICT = "UNRESOLVED_CONFLICT"
NO_EVIDENCE = "NO_EVIDENCE"

CONSTRAINABLE = (AGREED,)

INTERP_FRAC = 0.10

K_COMM_MAX = 3


def _f(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x and not math.isinf(x) else None


class Evidence:
    """Every block-local simulation this run performed, addressable by id."""

    def __init__(self):
        self.rows: Dict[str, Dict[str, Any]] = {}
        self._n = 0

    def record(self, block: str, quantity: str, value: Optional[float],
               params: Dict[str, float], note: str = "",
               boundary: Optional[Dict[str, Any]] = None) -> str:
        self._n += 1
        sid = f"sim_{self._n:03d}"
        self.rows[sid] = {"sim_id": sid, "block": block, "quantity": quantity,
                          "value": _f(value), "params": dict(params),
                          "note": note, "boundary": dict(boundary or {})}
        return sid

    def span(self, block: str, quantity: str,
             ids: Optional[Sequence[str]] = None) -> Optional[Dict[str, Any]]:
        """The interval the cited simulations actually covered."""
        sel = [r for r in self.rows.values()
               if r["block"] == block and r["quantity"] == quantity
               and r["value"] is not None
               and (ids is None or r["sim_id"] in ids)]
        if not sel:
            return None
        vals = [r["value"] for r in sel]
        return {"low": min(vals), "high": max(vals), "n": len(sel),
                "sim_ids": sorted(r["sim_id"] for r in sel),
                "values": {r["sim_id"]: r["value"] for r in sel}}

    def known(self, sid: str) -> bool:
        return sid in self.rows

    def summary(self) -> List[Dict[str, Any]]:
        return [self.rows[k] for k in sorted(self.rows)]


def observed_capability(ev: Evidence, block: str, quantity: str,
                        ids: Optional[Sequence[str]] = None
                        ) -> Optional[Dict[str, Any]]:
    """What the producer was OBSERVED to deliver."""
    sp = ev.span(block, quantity, ids)
    if sp is None:
        return None
    return {"block": block, "quantity": quantity,
            "observed_low": sp["low"], "observed_high": sp["high"],
            "n_samples": sp["n"], "evidence_ids": sp["sim_ids"],
            "per_sim": sp["values"],
            "caveat": ("the range these {} simulations covered. NOT a proven "
                       "reachable set -- more targeted perturbations may widen "
                       "it, which is what a later negotiation round is for"
                       .format(sp["n"]))}


def acceptable_range(ev: Evidence, block: str, quantity: str,
                     residual_by_sim: Dict[str, float],
                     threshold: Optional[float],
                     direction: Optional[str],
                     ) -> Optional[Dict[str, Any]]:
    """Consumer side: which INJECTED values let its own spec pass."""
    rows = [r for r in ev.rows.values()
            if r["block"] == block and r["value"] is not None
            and quantity in r["boundary"]]
    if not rows:
        return None
    pts = []
    for r in rows:
        res = residual_by_sim.get(r["sim_id"])
        inj = _f(r["boundary"].get(quantity))
        if res is None or inj is None:
            continue
        met = None if threshold is None or direction not in ("min", "max") else (
            res >= threshold if direction == "min" else res <= threshold)
        pts.append({"sim_id": r["sim_id"], "injected": inj,
                    "residual": _f(res), "meets": met})
    if not pts:
        return None
    pts.sort(key=lambda p: p["injected"])
    good = [p for p in pts if p["meets"]]
    if good:
        lo, hi = min(p["injected"] for p in good), max(p["injected"] for p in good)
        why = (f"the {len(good)} of {len(pts)} injected values whose measured "
               f"residual met the threshold")
    else:
        best = min(pts, key=lambda p: abs(_f(p["residual"]) or 1e30)
                   if direction == "max" else -(_f(p["residual"]) or -1e30))
        lo = hi = best["injected"]
        why = ("no injected value met the threshold; the single best-residual "
               "point is reported so the direction is still grounded")
    return {"block": block, "quantity": quantity, "low": lo, "high": hi,
            "evidence_ids": [p["sim_id"] for p in pts],
            "residual_curve": pts, "n_meeting": len(good),
            "basis": why,
            "direction_evidence": ("derived from the measured residual, not "
                                   "from response magnitude")}


def reconcile(interface: str, quantity: str,
              cap: Optional[Dict[str, Any]],
              req: Optional[Dict[str, Any]],
              round_no: int = 1) -> Dict[str, Any]:
    """One negotiation round's outcome."""
    base = {"interface": interface, "quantity": quantity, "round": round_no,
            "observed_capability": cap, "acceptable_range": req}
    cl, ch = (None, None) if not cap else (_f(cap.get("observed_low")),
                                           _f(cap.get("observed_high")))
    rl, rh = (None, None) if not req else (_f(req.get("low")), _f(req.get("high")))
    ids = sorted(set((cap or {}).get("evidence_ids", []))
                 | set((req or {}).get("evidence_ids", [])))

    if cl is None and rl is None:
        return {**base, "status": NO_EVIDENCE, "low": None, "high": None,
                "gap": None, "constrainable": False, "evidence_ids": ids,
                "basis": "neither side produced a grounded number",
                "next_action": ("characterise this interface before "
                                "negotiating it")}
    if cl is not None and rl is None:
        return {**base, "status": PENDING_CAPABILITY, "low": cl, "high": ch,
                "gap": None, "constrainable": False, "evidence_ids": ids,
                "basis": "only the producer measured a range",
                "next_action": ("characterise the consumer: inject low / "
                                "current / high and measure its residual")}
    if cl is None and rl is not None:
        return {**base, "status": PENDING_REQUEST, "low": rl, "high": rh,
                "gap": None, "constrainable": False, "evidence_ids": ids,
                "basis": ("only the consumer measured a range. This is NOT a "
                          "contract: no producer has been observed to deliver "
                          "it, so it must not become a Local BO constraint"),
                "next_action": ("characterise the producer: perturb its own "
                                "parameters and measure what it can deliver")}
    lo, hi = max(cl, rl), min(ch, rh)
    if lo <= hi:
        return {**base, "status": AGREED, "low": lo, "high": hi, "gap": 0.0,
                "constrainable": True, "evidence_ids": ids,
                "basis": ("overlap of the observed capability and the measured "
                          "acceptable range"),
                "next_action": None}
    gap = (rl - ch) if rl > ch else (cl - rh)
    return {**base, "status": UNRESOLVED_CONFLICT,
            "low": cl, "high": ch, "gap": abs(gap),
            "producer_region": [cl, ch], "consumer_region": [rl, rh],
            "constrainable": False, "evidence_ids": ids,
            "basis": ("both sides are grounded but the regions do not overlap. "
                      "Carried as a conflict; not deleted, and not forced on "
                      "the optimiser"),
            "next_action": ("either the producer widens its region with more "
                            "targeted perturbations, or the consumer re-sizes "
                            "to tolerate the observed region")}


def round_plan(state: Dict[str, Any], round_no: int) -> Dict[str, Any]:
    """What the next round should measure, given this round's status."""
    st = state.get("status")
    if st == AGREED or round_no >= K_COMM_MAX:
        return {"continue": False, "reason": (
            "agreed" if st == AGREED else
            f"K_comm_max = {K_COMM_MAX} rounds reached; the status is carried "
            f"forward as evidence for the coalition revision")}
    if st == PENDING_REQUEST:
        return {"continue": True, "measure": "producer_capability",
                "reason": "the producer has not been characterised yet"}
    if st == PENDING_CAPABILITY:
        return {"continue": True, "measure": "consumer_acceptable_range",
                "reason": "the consumer has not been characterised yet"}
    if st == UNRESOLVED_CONFLICT:
        return {"continue": True, "measure": "both_widen",
                "reason": ("a new numeric range may only come from NEW "
                           "simulations: the producer perturbs further toward "
                           "the requested side, the consumer re-sizes toward "
                           "the observed side")}
    return {"continue": True, "measure": "both",
            "reason": "no grounded evidence on either side"}
