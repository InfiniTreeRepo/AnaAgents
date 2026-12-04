"""Selective Local BO: RUN/SKIP per coalition, from round 2 on."""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Sequence

RUN = "RUN"
SKIP = "SKIP"
DECISIONS = (RUN, SKIP)

BANNED_REASONS = ("not promising", "low priority", "negative before",
                  "unpromising", "not worth", "no benefit", "seems bad",
                  "likely useless", "probably not")


def planned_local_aes(blocks: Sequence[str], *,
                      price_of: Callable[[str], float],
                      is_restricted: Callable[[str], bool],
                      has_deck: Callable[[str], bool],
                      local_evals: int,
                      restricted_calls: int = 8,
                      standalone_aes: float = 1.0) -> Dict[str, Any]:
    """What a Local BO for `blocks` plus its standalone patch eval would cost."""
    n_evals = int(local_evals) + 1
    per_block: Dict[str, float] = {}
    total_local = 0.0
    for b in blocks:
        if is_restricted(b):
            calls = min(n_evals, int(restricted_calls))
            per_block[b] = 1.0 * calls
        elif has_deck(b):
            per_block[b] = float(price_of(b)) * n_evals
        else:
            continue
        total_local += per_block[b]
    return {"n_evals": n_evals, "per_block": per_block,
            "local_aes": round(total_local, 6),
            "standalone_aes": float(standalone_aes),
            "total_aes": round(total_local + float(standalone_aes), 6)}


def coalition_history(rounds: Iterable[Dict[str, Any]],
                      blocks: Sequence[str],
                      current_boundary: Dict[str, float] | None = None,
                      rel_tol: float = 0.05) -> Dict[str, Any]:
    """Everything measured so far about a coalition and its member blocks."""
    want = set(blocks)
    rows: List[Dict[str, Any]] = []
    for r in rounds or ():
        vals = r.get("standalone_values") or {}
        cases = r.get("diagnostic_cases") or {}
        bos = r.get("local_bo") or {}
        eff = r.get("system_spec_effects") or {}
        bnd = r.get("boundary") or {}
        decisions = r.get("local_bo_decisions") or {}
        for lbl in set(vals) | set(decisions):
            members = set(str(lbl).split("+"))
            if not (members & want):
                continue
            b0 = bos.get(lbl) or {}
            e = eff.get(lbl) or {}
            improved = [s.get("spec") for s in (e.get("improved") or [])]
            degraded = [s.get("spec") for s in (e.get("degraded") or [])]
            rows.append({
                "round": r.get("round"), "coalition": lbl,
                "members": sorted(members),
                "exact": members == want,
                "overlap": bool(members & want) and members != want,
                "decision": (decisions.get(lbl) or {}).get("local_bo_decision"),
                "V_standalone": vals.get(lbl),
                "diagnostic_case": cases.get(lbl),
                "local_improved": (b0.get("status") or {}).get("improved"),
                "n_params_changed": b0.get("n_params_changed"),
                "active_metrics": b0.get("active_metric_names") or [],
                "improved_specs": [s for s in improved if s],
                "degraded_specs": [s for s in degraded if s],
                "accepted": lbl in (r.get("accepted_patches") or []),
                "boundary": {k: v for k, v in bnd.items()},
            })
    pos = [r for r in rows if isinstance(r["V_standalone"], (int, float))
           and r["V_standalone"] > 0]
    neg = [r for r in rows if isinstance(r["V_standalone"], (int, float))
           and r["V_standalone"] <= 0]
    same_ctx = [r for r in rows if r["exact"]]
    moved0 = [r for r in same_ctx if r.get("n_params_changed") == 0]
    b_changed, b_delta = None, {}
    last_b = next((r["boundary"] for r in reversed(rows) if r["boundary"]), None)
    if last_b and current_boundary:
        b_changed = False
        for q, v in current_boundary.items():
            old = last_b.get(q)
            if old is None:
                continue
            den = max(abs(float(old)), 1e-30)
            d = abs(float(v) - float(old)) / den
            b_delta[q] = round(d, 6)
            if d > rel_tol:
                b_changed = True
    return {"rows": rows, "n_rows": len(rows),
            "evaluated_before": bool(rows),
            "new_grouping": not any(r["exact"] for r in rows),
            "n_positive": len(pos), "n_nonpositive": len(neg),
            "best_V": max([r["V_standalone"] for r in pos], default=None),
            "cases": [r["diagnostic_case"] for r in rows if r["diagnostic_case"]],
            "ever_positive": bool(pos),
            "ever_tradeoff": any(r["diagnostic_case"] == "CROSS_SPEC_TRADEOFF"
                                 for r in rows),
            "ever_mismatch": any(r["diagnostic_case"] == "LOCAL_SYSTEM_MISMATCH"
                                 for r in rows),
            "repeated_nonpositive_same_grouping":
                len([r for r in same_ctx
                     if isinstance(r["V_standalone"], (int, float))
                     and r["V_standalone"] <= 0]),
            "no_parameter_movement_last_time": bool(moved0),
            "boundary_changed": b_changed, "boundary_rel_delta": b_delta}


def evidence_tokens(hist: Dict[str, Any], failing: Sequence[str],
                    active_metrics: Sequence[str]) -> List[str]:
    """The strings a SKIP reason is allowed to lean on for THIS coalition."""
    toks: List[str] = []
    for r in hist.get("rows") or ():
        if r.get("diagnostic_case"):
            toks.append(str(r["diagnostic_case"]))
        if r.get("round") is not None:
            toks += [f"round {r['round']}", f"r{r['round']}"]
        toks += [str(m) for m in (r.get("active_metrics") or [])]
        toks += [str(s) for s in (r.get("improved_specs") or [])]
        toks += [str(s) for s in (r.get("degraded_specs") or [])]
        if isinstance(r.get("V_standalone"), (int, float)):
            toks += ["V_standalone", "V standalone"]
        if r.get("n_params_changed") == 0:
            toks += ["n_params_changed", "parameter movement", "no parameter"]
        toks += list((r.get("boundary") or {}).keys())
    toks += [str(s) for s in failing] + [str(m) for m in active_metrics]
    if hist.get("boundary_changed") is False:
        toks += ["boundary", "unchanged context", "same context"]
    return sorted({t for t in toks if t and len(str(t)) > 2})


def cites_measured_evidence(texts: Sequence[str], tokens: Sequence[str]
                            ) -> Dict[str, Any]:
    """Does the reply point at something the run actually measured?"""
    blob = " ".join(str(t) for t in texts if t).strip()
    low = blob.lower()
    hits = [t for t in tokens if str(t).lower() in low]
    banned = [b for b in BANNED_REASONS if b in low]
    return {"ok": bool(blob) and bool(hits),
            "hits": hits[:6], "banned_phrases": banned,
            "why": ("" if hits else
                    "no measured quantity from this coalition's history is "
                    "named in the evidence")}


def sanitize_decisions(parsed: Any, labels: Sequence[str],
                       hists: Dict[str, Dict[str, Any]],
                       failing: Sequence[str],
                       active: Dict[str, Sequence[str]],
                       llm_failed: bool = False) -> Dict[str, Dict[str, Any]]:
    """Coordinator reply -> one validated decision per coalition."""
    out: Dict[str, Dict[str, Any]] = {}
    rows = []
    if isinstance(parsed, dict):
        rows = parsed.get("decisions") or parsed.get("coalitions") or []
    elif isinstance(parsed, list):
        rows = parsed
    by_label: Dict[str, Dict[str, Any]] = {}
    for row in rows if isinstance(rows, list) else ():
        if not isinstance(row, dict):
            continue
        c = row.get("coalition")
        if isinstance(c, (list, tuple)):
            lbl = "+".join(sorted(str(x) for x in c))
        else:
            lbl = "+".join(sorted(str(c or "").split("+")))
        by_label[lbl] = row
    for lbl in labels:
        key = "+".join(sorted(str(lbl).split("+")))
        row = by_label.get(key) or by_label.get(lbl) or {}
        hist = hists.get(lbl) or {}
        toks = evidence_tokens(hist, failing, active.get(lbl, ()))
        want = str(row.get("local_bo_decision") or row.get("decision")
                   or "").strip().upper()
        ev = row.get("evidence")
        ev = [ev] if isinstance(ev, str) else list(ev or ())
        reason = str(row.get("reason") or "")
        cite = cites_measured_evidence(list(ev) + [reason], toks)
        if llm_failed:
            out[lbl] = {"local_bo_decision": RUN, "evidence": [],
                        "reason": "LLM call failed or returned nothing; the "
                                  "fallback is RUN so a needed Local BO is "
                                  "never lost to an infrastructure fault",
                        "source": "fallback_llm_failed"}
            continue
        if want not in DECISIONS:
            out[lbl] = {"local_bo_decision": RUN, "evidence": ev,
                        "reason": reason or "no decision returned for this "
                                            "coalition; default RUN",
                        "source": "fallback_no_decision"}
            continue
        if want == SKIP and not hist.get("evaluated_before"):
            out[lbl] = {"local_bo_decision": RUN, "evidence": ev,
                        "reason": "SKIP refused: this coalition has never been "
                                  "evaluated, so there is no measured evidence "
                                  "to skip on",
                        "source": "refused_no_history",
                        "llm_reason": reason}
            continue
        if want == SKIP and not cite["ok"]:
            out[lbl] = {"local_bo_decision": RUN, "evidence": ev,
                        "reason": f"SKIP refused: {cite['why']}",
                        "source": "refused_ungrounded",
                        "llm_reason": reason,
                        "banned_phrases": cite["banned_phrases"]}
            continue
        out[lbl] = {"local_bo_decision": want, "evidence": ev,
                    "reason": reason, "source": "coordinator",
                    "evidence_hits": cite["hits"]}
    return out


def all_run(labels: Sequence[str], why: str) -> Dict[str, Dict[str, Any]]:
    return {lbl: {"local_bo_decision": RUN, "evidence": [], "reason": why,
                  "source": "unconditional"} for lbl in labels}


def decision_summary(rounds: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    n_run = n_skip = 0
    saved = returned = planned = actual = 0.0
    per_source: Dict[str, int] = {}
    for r in rounds or ():
        for lbl, d in (r.get("local_bo_decisions") or {}).items():
            if d.get("local_bo_decision") == SKIP:
                n_skip += 1
            else:
                n_run += 1
            s = d.get("source") or "?"
            per_source[s] = per_source.get(s, 0) + 1
        b = r.get("selective_budget") or {}
        saved += float(b.get("skipped_local_AES") or 0.0)
        returned += float(b.get("returned_to_full_bo_AES") or 0.0)
        planned += float(b.get("planned_local_AES") or 0.0)
        actual += float(b.get("actual_local_AES") or 0.0)
    return {"n_run": n_run, "n_skip": n_skip,
            "decision_sources": per_source,
            "planned_local_AES": round(planned, 3),
            "actual_local_AES": round(actual, 3),
            "skipped_local_AES": round(saved, 3),
            "returned_to_full_bo_AES": round(returned, 3)}
