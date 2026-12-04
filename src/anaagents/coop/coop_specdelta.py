"""Per-spec before/after record of each coalition patch (reporting only)."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

SPEC_TOL = 1e-12

NOT_AVAILABLE = "NOT_AVAILABLE"

IMPROVED, DEGRADED, UNCHANGED = "IMPROVED", "DEGRADED", "UNCHANGED"
NONE, FAIL_TO_PASS, PASS_TO_FAIL = "NONE", "FAIL_TO_PASS", "PASS_TO_FAIL"

VERIFIED_LOCAL_SYSTEM_PAIRS: Dict[str, Dict[str, str]] = {
    "bgr_ldo_sar": {
        "cdac.dnl": "dnl_residue_max",
    },
}


def _f(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x and not math.isinf(x) else None


def verified_pair(benchmark: str, local_metric: str) -> Optional[str]:
    return (VERIFIED_LOCAL_SYSTEM_PAIRS.get(benchmark) or {}).get(local_metric)


def met(value, threshold, direction) -> Optional[bool]:
    v, t = _f(value), _f(threshold)
    if v is None or t is None or direction not in ("min", "max"):
        return None
    return v >= t if direction == "min" else v <= t


def normalized_violation(value, threshold, direction) -> Optional[float]:
    """The same expression the objective uses: max(0, viol)/(|v|+|t|)."""
    v, t = _f(value), _f(threshold)
    if v is None or t is None or direction not in ("min", "max"):
        return None
    viol = (v - t) if direction == "max" else (t - v)
    den = abs(v) + abs(t)
    return 0.0 if den < 1e-30 else max(0.0, viol) / den


def spec_effect(before, after, threshold, direction,
                tol: float = SPEC_TOL) -> Dict[str, Any]:
    """One spec's before/after record."""
    b, a, t = _f(before), _f(after), _f(threshold)
    mb, ma = met(b, t, direction), met(a, t, direction)
    row: Dict[str, Any] = {
        "before": b if b is not None else NOT_AVAILABLE,
        "after": a if a is not None else NOT_AVAILABLE,
        "raw_delta": (a - b) if (a is not None and b is not None)
        else NOT_AVAILABLE,
        "threshold": t if t is not None else NOT_AVAILABLE,
        "direction": direction,
        "met_before": mb, "met_after": ma,
        "normalized_violation_before": normalized_violation(b, t, direction),
        "normalized_violation_after": normalized_violation(a, t, direction),
        "tolerance": float(tol),
    }
    if a is None or b is None:
        row["effect"] = NOT_AVAILABLE
        row["threshold_event"] = NOT_AVAILABLE
        return row
    d = a - b
    if abs(d) <= tol:
        row["effect"] = UNCHANGED
    elif direction == "max":
        row["effect"] = IMPROVED if d < 0 else DEGRADED
    elif direction == "min":
        row["effect"] = IMPROVED if d > 0 else DEGRADED
    else:
        row["effect"] = NOT_AVAILABLE
    if mb is False and ma is True:
        row["threshold_event"] = FAIL_TO_PASS
    elif mb is True and ma is False:
        row["threshold_event"] = PASS_TO_FAIL
    else:
        row["threshold_event"] = NONE
    return row


def system_snapshot(row: Optional[Dict[str, Any]], thr: Dict[str, float],
                    j_credit: Optional[float] = None) -> Dict[str, Any]:
    """`{specs, n_met, mean_violation, j_credit}` from an observation row."""
    if row is None:
        return {"specs": NOT_AVAILABLE, "x": NOT_AVAILABLE,
                "n_met": NOT_AVAILABLE, "mean_violation": NOT_AVAILABLE,
                "j_credit": NOT_AVAILABLE, "eval_index": NOT_AVAILABLE}
    sp = row.get("specs") or {}
    return {"specs": {s: (_f(sp.get(s)) if _f(sp.get(s)) is not None
                          else NOT_AVAILABLE) for s in thr},
            "x": {k: float(v) for k, v in (row.get("x") or {}).items()},
            "n_met": row.get("n_met"),
            "mean_violation": row.get("mean_violation"),
            "j_credit": j_credit if j_credit is not None else NOT_AVAILABLE,
            "eval_index": row.get("eval_index"),
            "cache_hit": row.get("cache_hit")}


def spec_effects(before: Optional[Dict[str, Any]],
                 after: Optional[Dict[str, Any]], thr: Dict[str, float],
                 direc: Dict[str, str], tol: float = SPEC_TOL
                 ) -> Dict[str, Any]:
    """Per-spec effects between two observation rows."""
    if before is None or after is None:
        return {s: {"effect": NOT_AVAILABLE, "threshold_event": NOT_AVAILABLE}
                for s in thr}
    b, a = before.get("specs") or {}, after.get("specs") or {}
    return {s: spec_effect(b.get(s), a.get(s), thr[s], direc.get(s), tol)
            for s in thr}


def local_effects(active_metrics: Sequence[Dict[str, Any]],
                  terms_before: Sequence[Dict[str, Any]],
                  terms_after: Sequence[Dict[str, Any]],
                  tol: float = SPEC_TOL) -> Dict[str, Any]:
    """Per-active-metric before/after, from the term rows already computed."""
    def by_name(terms):
        return {t.get("metric"): t for t in (terms or []) if t.get("metric")}
    tb, ta = by_name(terms_before), by_name(terms_after)
    out: Dict[str, Any] = {}
    for m in active_metrics:
        n = m["name"] if isinstance(m, dict) else str(m)
        d = m.get("direction") if isinstance(m, dict) else None
        b = _f((tb.get(n) or {}).get("value"))
        a = _f((ta.get(n) or {}).get("value"))
        row = {"before": b if b is not None else NOT_AVAILABLE,
               "after": a if a is not None else NOT_AVAILABLE,
               "direction": d,
               "raw_delta": (a - b) if (a is not None and b is not None)
               else NOT_AVAILABLE}
        if a is None or b is None or d not in ("min", "max"):
            row["improved"] = NOT_AVAILABLE
        elif abs(a - b) <= tol:
            row["improved"] = False
        else:
            row["improved"] = (a < b) if d == "max" else (a > b)
        out[n] = row
    return out


def case_a_diagnostic(benchmark: str, local_improved: Optional[bool],
                      V_standalone: Any, effects: Dict[str, Any],
                      local_eff: Dict[str, Any]) -> Dict[str, Any]:
    """Observation only: how one coalition patch moved each spec."""
    v = _f(V_standalone)
    is_a = bool(local_improved) and v is not None and v <= 0
    imp = [s for s, e in effects.items() if e.get("effect") == IMPROVED]
    deg = [s for s, e in effects.items() if e.get("effect") == DEGRADED]
    f2p = [s for s, e in effects.items()
           if e.get("threshold_event") == FAIL_TO_PASS]
    p2f = [s for s, e in effects.items()
           if e.get("threshold_event") == PASS_TO_FAIL]
    pairs: List[Dict[str, Any]] = []
    for lm, le in (local_eff or {}).items():
        sp = verified_pair(benchmark, lm)
        if not sp or sp not in effects:
            continue
        e = effects[sp]
        pairs.append({"local_metric": lm, "system_spec": sp,
                      "local_before": le.get("before"),
                      "local_after": le.get("after"),
                      "local_improved": le.get("improved"),
                      "system_before": e.get("before"),
                      "system_after": e.get("after"),
                      "system_effect": e.get("effect"),
                      "system_improved": (e.get("effect") == IMPROVED
                                          if e.get("effect") in
                                          (IMPROVED, DEGRADED, UNCHANGED)
                                          else NOT_AVAILABLE),
                      "threshold_event": e.get("threshold_event")})
    return {"is_case_a": is_a,
            "improved_system_specs": sorted(imp),
            "degraded_system_specs": sorted(deg),
            "fail_to_pass_specs": sorted(f2p),
            "pass_to_fail_specs": sorted(p2f),
            "verified_local_system_pairs": pairs,
            "note": ("observation only; no optimization decision reads this. "
                     "An ambiguous local-metric/system-spec correspondence is "
                     "deliberately absent from verified_local_system_pairs.")}


POSITIVE = "POSITIVE"
LOCAL_SYSTEM_MISMATCH = "LOCAL_SYSTEM_MISMATCH"
CROSS_SPEC_TRADEOFF = "CROSS_SPEC_TRADEOFF"
UNRESOLVED = "UNRESOLVED"

DIAGNOSTIC_CASES = (POSITIVE, LOCAL_SYSTEM_MISMATCH, CROSS_SPEC_TRADEOFF,
                    UNRESOLVED)

POLICY_OBJECTIVE: Dict[str, str] = {
    POSITIVE: (
        "the intervention already helped the full circuit; keep the direction "
        "that produced it"),
    LOCAL_SYSTEM_MISMATCH: (
        "RESTORE LOCAL-TO-SYSTEM FIDELITY. The coalition improved its own "
        "local metric, but the full-system spec that is the SAME quantity by "
        "construction did not improve. This local search direction is NOT yet "
        "trustworthy as a system-useful direction: the local evaluator, its "
        "boundary context or the decomposition does not reproduce the intended "
        "system behaviour. Fidelity first -- re-characterise the boundary that "
        "is suspected of causing it, change the active local metric, retry only "
        "under a materially changed full-circuit context, or internalise the "
        "suspect boundary by putting its producer and consumer in one coalition "
        "-- and only when physical interface/topology evidence supports it."),
    CROSS_SPEC_TRADEOFF: (
        "PRESERVE THE VERIFIED SYSTEM IMPROVEMENT AND COMPENSATE THE DEGRADED "
        "SPECS. The local direction HAS a demonstrated system-level effect: the "
        "corresponding full-system spec really improved. The credit went "
        "negative through collateral damage to OTHER specs, so this direction "
        "must not be discarded. Add or change a measurable local metric related "
        "to the degraded behaviour, re-characterise the boundary related to it, "
        "or bring in a block that can compensate it -- justified by the "
        "improved/degraded spec vector, the topology and the interface "
        "history."),
    UNRESOLVED: (
        "no verified local-system correspondence exists for this coalition's "
        "active metric, so mismatch and trade-off cannot be told apart from the "
        "measurements. Reason only from the measured per-spec effects, the "
        "threshold crossings and the topology. UNRESOLVED is not useless "
        "evidence: a spec vector that turned two failing specs into passing "
        "ones while breaking a third is actionable on its own."),
}


def diagnostic_case(benchmark: str, local_improved: Optional[bool],
                    V_standalone: Any, effects: Dict[str, Any],
                    local_eff: Dict[str, Any]) -> Dict[str, Any]:
    """Classify one coalition's measured intervention."""
    v = _f(V_standalone)
    base = case_a_diagnostic(benchmark, local_improved, V_standalone, effects,
                             local_eff)
    pairs = base["verified_local_system_pairs"]
    deg = base["degraded_system_specs"]
    improved_pairs = [p for p in pairs if p.get("local_improved") is True]
    if v is not None and v > 0:
        case, why = POSITIVE, f"V_standalone = {v:+.7g} > 0"
    elif v is None:
        case, why = UNRESOLVED, "V_standalone was not measurable"
    elif local_improved is not True:
        case, why = UNRESOLVED, ("the local search did not improve its own "
                                 "objective, so there is no local direction to "
                                 "judge against the system")
    elif not improved_pairs:
        case, why = UNRESOLVED, (
            "no VERIFIED local-system correspondence exists for an active "
            "metric that improved; mismatch and trade-off are "
            "indistinguishable from these measurements")
    elif any(p.get("system_effect") != IMPROVED for p in improved_pairs):
        bad = [p for p in improved_pairs if p.get("system_effect") != IMPROVED]
        case = LOCAL_SYSTEM_MISMATCH
        why = ("; ".join(f"{p['local_metric']} improved but {p['system_spec']} "
                         f"is {p.get('system_effect')}" for p in bad))
    elif deg:
        case = CROSS_SPEC_TRADEOFF
        why = ("; ".join(f"{p['local_metric']} improved and {p['system_spec']} "
                         f"IMPROVED" for p in improved_pairs)
               + f"; degraded elsewhere: {deg}")
    else:
        case, why = UNRESOLVED, (
            "the verified pair improved and no other spec degraded, so "
            f"V_standalone = {v:+.7g} <= 0 is not explained by a cross-spec "
            "trade-off")
    return {**base, "diagnostic_case": case, "diagnostic_basis": why,
            "policy_objective": POLICY_OBJECTIVE[case],
            "rule": ("POSITIVE iff V_standalone > 0. The two negative cases "
                     "require a VERIFIED local-system pair; without one the "
                     "case is UNRESOLVED and the raw measured effects are "
                     "passed through instead of a guess."),
            "never_affects": ("patch acceptance, composition order and the "
                              "conditional accept test do not read this field")}


def intervention_summary(coalition: Sequence[str],
                         active_metrics: Sequence[str],
                         local_eff: Dict[str, Any],
                         V_standalone: Any,
                         diag: Dict[str, Any]) -> Dict[str, Any]:
    """The per-intervention record the next-round Coordinator reasons over."""
    return {"coalition": list(coalition),
            "active_metrics": list(active_metrics),
            "local_effects": dict(local_eff or {}),
            "V_standalone": V_standalone,
            "improved_system_specs": diag.get("improved_system_specs"),
            "degraded_system_specs": diag.get("degraded_system_specs"),
            "fail_to_pass_specs": diag.get("fail_to_pass_specs"),
            "pass_to_fail_specs": diag.get("pass_to_fail_specs"),
            "verified_local_system_pairs":
                diag.get("verified_local_system_pairs"),
            "diagnostic_case": diag.get("diagnostic_case")}


def _num(v) -> str:
    f = _f(v)
    return f"{f:.6g}" if f is not None else str(v)


def render_intervention(label: str, summary: Dict[str, Any],
                        effects: Dict[str, Any],
                        interfaces: Sequence[Dict[str, Any]] = (),
                        max_specs: int = 8) -> str:
    """The prompt block for ONE coalition's measured intervention."""
    lines = [f"[Coalition {label}]", "  Local:"]
    for m, r in (summary.get("local_effects") or {}).items():
        imp = r.get("improved")
        lines.append(f"    {m}  {_num(r.get('before'))} -> "
                     f"{_num(r.get('after'))}   "
                     f"{'IMPROVED' if imp is True else 'NOT IMPROVED' if imp is False else str(imp)}")
    if not (summary.get("local_effects") or {}):
        lines.append("    (no active metric measured)")
    moved = [(s, e) for s, e in (effects or {}).items()
             if e.get("effect") in (IMPROVED, DEGRADED)
             or e.get("threshold_event") in (FAIL_TO_PASS, PASS_TO_FAIL)]

    def _key(item):
        e = item[1]
        ev = e.get("threshold_event")
        rank = 0 if ev in (FAIL_TO_PASS, PASS_TO_FAIL) else 1
        d = _f(e.get("normalized_violation_after"))
        return (rank, -(d if d is not None else 0.0))
    moved.sort(key=_key)
    lines.append("  Standalone full-system effect (measured, one evaluation "
                 "of x_t with ONLY this coalition patched):")
    if not moved:
        lines.append("    (no spec moved)")
    for s, e in moved[:max_specs]:
        ev = e.get("threshold_event")
        lines.append(f"    {s}  {_num(e.get('before'))} -> "
                     f"{_num(e.get('after'))}  {e.get('effect')}"
                     + (f"  {ev}" if ev in (FAIL_TO_PASS, PASS_TO_FAIL) else ""))
    if len(moved) > max_specs:
        lines.append(f"    ... {len(moved) - max_specs} more spec(s) moved")
    for p in (summary.get("verified_local_system_pairs") or []):
        lines.append(f"  VERIFIED pair {p['local_metric']} -> "
                     f"{p['system_spec']}: local "
                     f"{_num(p.get('local_before'))} -> "
                     f"{_num(p.get('local_after'))}, system "
                     f"{_num(p.get('system_before'))} -> "
                     f"{_num(p.get('system_after'))} "
                     f"({p.get('system_effect')})")
    lines.append(f"  V_standalone = {_num(summary.get('V_standalone'))}")
    lines.append(f"  diagnostic_case = {summary.get('diagnostic_case')}")
    if interfaces:
        lines.append("  Relevant interfaces:")
        for i in interfaces:
            lines.append(f"    {i.get('producer')} -> {i.get('consumer')}"
                         f"   {i.get('quantity')}   {i.get('status')}"
                         + ("   OBSERVATION_ONLY (no consumer injection "
                            "parameter exists)"
                            if i.get("negotiability") ==
                            "OBSERVATION_ONLY_NON_INJECTABLE" else ""))
    return "\n".join(lines)


def dnl_context(boundary: Optional[Dict[str, Any]],
                local_raws: Optional[Dict[str, Any]],
                before_row: Optional[Dict[str, Any]],
                after_row: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The cdac-DNL context, assembled from values already in hand."""
    def iface(row, key):
        if not row:
            return NOT_AVAILABLE
        v = _f((row.get("iface") or {}).get(f"_iface_{key}"))
        return v if v is not None else NOT_AVAILABLE

    def spec(row, key):
        if not row:
            return NOT_AVAILABLE
        v = _f((row.get("specs") or {}).get(key))
        return v if v is not None else NOT_AVAILABLE
    b = boundary or {}
    lr = local_raws or {}
    return {
        "injected_vreg": _f(b.get("vreg")) if _f(b.get("vreg")) is not None
        else NOT_AVAILABLE,
        "injected_vref": _f(b.get("vref")) if _f(b.get("vref")) is not None
        else NOT_AVAILABLE,
        "local_residue": _f(lr.get("res")) if _f(lr.get("res")) is not None
        else NOT_AVAILABLE,
        "local_dnl_raw": _f(lr.get("dnl")) if _f(lr.get("dnl")) is not None
        else NOT_AVAILABLE,
        "full_vreg_before": iface(before_row, "vreg"),
        "full_vref_before": iface(before_row, "vref"),
        "full_residue_before": iface(before_row, "residue"),
        "full_dnl_residue_before": spec(before_row, "dnl_residue_max"),
        "full_vreg_after": iface(after_row, "vreg"),
        "full_vref_after": iface(after_row, "vref"),
        "full_residue_after": iface(after_row, "residue"),
        "full_dnl_residue_after": spec(after_row, "dnl_residue_max"),
        "note": ("every field comes from a value the run already had; "
                 "NOT_AVAILABLE means the current simulator result does not "
                 "contain it and no new measurement was made to get it"),
    }


def diagnostic_summary(rounds: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Run-level counts of the four cases plus what the Coordinator did next."""
    counts = {c: 0 for c in DIAGNOSTIC_CASES}
    rows: List[Dict[str, Any]] = []
    for r in rounds or []:
        act = ((r.get("revision_llm") or {}).get("parsed") or {})
        for lbl, case in (r.get("diagnostic_cases") or {}).items():
            if case in counts:
                counts[case] += 1
            rows.append({
                "round": r.get("round"), "coalition": lbl,
                "diagnostic_case": case,
                "partition": r.get("partition"),
                "next_partition": r.get("next_partition"),
                "coordinator_action": act.get("action"),
                "coordinator_reason": act.get("reason"),
                "metric_hint": (act.get("metric_hints") or {}).get(lbl),
                "recharacterise": act.get("recharacterise"),
                "coalition_changed": (r.get("partition") !=
                                      r.get("next_partition")),
                "accepted": lbl in (r.get("accepted_patches") or [])})
    def _rev(case):
        sel = [x for x in rows if x["diagnostic_case"] == case]
        return {"n": len(sel),
                "n_coalition_changed": sum(1 for x in sel
                                           if x["coalition_changed"]),
                "n_metric_hint": sum(1 for x in sel if x["metric_hint"]),
                "n_recharacterise": sum(1 for x in sel
                                        if x["recharacterise"])}
    return {"counts": counts, "rows": rows,
            "revision_after_case": {c: _rev(c) for c in DIAGNOSTIC_CASES},
            "note": ("counts are per coalition per round. "
                     "`revision_after_case` is what the Coordinator did in the "
                     "round the case was reported, not a proven cause.")}


def case_a_summary(rounds: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Run-level summary of the per-patch diagnostics (data only)."""
    rows: List[Dict[str, Any]] = []
    for r in rounds or []:
        for lbl, d in (r.get("case_a_diagnostics") or {}).items():
            if not d.get("is_case_a"):
                continue
            sb = (r.get("system_before") or {}).get(lbl) or {}
            sa = (r.get("system_after_standalone") or {}).get(lbl) or {}
            rows.append({
                "round": r.get("round"), "coalition": lbl,
                "active_metrics": sorted((r.get("local_effects") or {})
                                         .get(lbl, {}).keys()),
                "V_standalone": (r.get("standalone_values") or {}).get(lbl),
                "n_met_before": sb.get("n_met"), "n_met_after": sa.get("n_met"),
                "mean_violation_before": sb.get("mean_violation"),
                "mean_violation_after": sa.get("mean_violation"),
                "pass_to_fail_specs": d.get("pass_to_fail_specs"),
                "fail_to_pass_specs": d.get("fail_to_pass_specs"),
                "degraded_system_specs": d.get("degraded_system_specs"),
                "improved_system_specs": d.get("improved_system_specs"),
                "verified_local_system_pairs":
                    d.get("verified_local_system_pairs")})
    return {"case_a_count": len(rows), "rows": rows,
            "rule": ("CASE A = the coalition improved its own J_local AND the "
                     "measured V_standalone <= 0"),
            "note": ("data only. No TYPE-1 / TYPE-2 cause is assigned here; "
                     "typing requires the verified correspondence, which "
                     "exists for very few metrics.")}
