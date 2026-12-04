"""Coalition-level MULTI-CONDITION Local BO objective (`--coalition-multicond`)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

LOCAL_METRIC = "LOCAL_METRIC"
MEASURED_EFFECT = "MEASURED_EFFECT"
NO_EVIDENCE = "NO_EVIDENCE"
NOT_A_SPEC = "NOT_A_SPEC"


def _f(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else f


def local_links(prof, blocks: Sequence[str]) -> Dict[str, List[Dict[str, Any]]]:
    """spec -> the member blocks that can measure it locally, with the measured quality of that link."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for b in blocks:
        try:
            m = prof.spec_to_local(b)
        except Exception:
            m = {}
        for spec, (metric, conv) in m.items():
            link = next((l for l in prof.spec_links
                         if getattr(l, "_block", None) == b and l.spec == spec
                         and l.local_metric == metric), None)
            out.setdefault(spec, []).append({
                "block": b, "local_metric": metric, "conversion": conv,
                "rel_err": getattr(link, "rel_err", None),
                "grade": getattr(link, "grade", None)})
    return out


def measured_effects(rounds: Sequence[Dict[str, Any]],
                     blocks: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """spec -> evidence that a patch by these blocks moved it in the ASSEMBLED circuit, taken from what earlier rounds already simulated."""
    want = set(blocks)
    out: Dict[str, Dict[str, Any]] = {}
    for r in rounds or ():
        for lbl, eff in (r.get("system_spec_effects") or {}).items():
            if not isinstance(eff, dict):
                continue
            if not (set(str(lbl).split("+")) & want):
                continue
            for spec, e in eff.items():
                if not isinstance(e, dict):
                    continue
                if e.get("effect") in ("IMPROVED", "DEGRADED"):
                    row = out.setdefault(spec, {"n": 0, "rounds": [],
                                                "coalitions": [], "effects": []})
                    row["n"] += 1
                    row["rounds"].append(r.get("round"))
                    row["coalitions"].append(lbl)
                    row["effects"].append(e.get("effect"))
    return out


def validate(proposed: Sequence[str], *, prof, blocks: Sequence[str],
             rounds: Sequence[Dict[str, Any]], target_specs: Dict[str, float]
             ) -> Dict[str, Any]:
    """Keep only the proposed specs this coalition can be shown to affect."""
    links = local_links(prof, blocks)
    eff = measured_effects(rounds, blocks)
    kept, rejected = [], []
    for spec in dict.fromkeys(str(s) for s in (proposed or ())):
        if spec not in target_specs:
            rejected.append({"spec": spec, "rule": NOT_A_SPEC,
                             "reason": f"{spec!r} is not one of the benchmark's "
                                       f"{len(target_specs)} scored specs"})
            continue
        if spec in links:
            src = links[spec]
            kept.append({"spec": spec, "evidence": LOCAL_METRIC,
                         "measured_by": src,
                         "reason": (f"member {src[0]['block']} measures it "
                                    f"locally as {src[0]['local_metric']} "
                                    f"(conversion {src[0]['conversion']}, "
                                    f"measured rel_err {src[0]['rel_err']}, "
                                    f"grade {src[0]['grade']})")})
            continue
        if spec in eff:
            e = eff[spec]
            rejected.append({
                "spec": spec, "rule": MEASURED_EFFECT,
                "evidence": e,
                "reason": (f"this coalition's blocks moved {spec} in the "
                           f"assembled circuit {e['n']} time(s) (rounds "
                           f"{e['rounds']}), but no member measures it locally, "
                           f"so it cannot be evaluated inside a Local BO")})
            continue
        rejected.append({"spec": spec, "rule": NO_EVIDENCE,
                         "reason": ("no member block measures this spec "
                                    "locally and no earlier round showed these "
                                    "blocks moving it")})
    return {"validated": kept, "rejected": rejected,
            "available_local": sorted(links),
            "moved_before": sorted(eff)}


def conditions(validated: Sequence[Dict[str, Any]], *,
               target_specs: Dict[str, float], spec_dir: Dict[str, str]
               ) -> List[Dict[str, Any]]:
    """One Local BO condition per validated spec, carrying the GLOBAL threshold."""
    out = []
    for row in validated:
        s = row["spec"]
        t, d = _f(target_specs.get(s)), spec_dir.get(s)
        if t is None or d not in ("min", "max"):
            continue
        src = (row.get("measured_by") or [{}])[0]
        keys = [src.get("local_metric"), s]
        out.append({
            "spec": s, "threshold": t, "direction": d,
            "lower": t if d == "min" else None,
            "upper": t if d == "max" else None,
            "block": src.get("block"), "local_metric": src.get("local_metric"),
            "local_keys": [k for k in dict.fromkeys(keys) if k],
            "conversion": src.get("conversion", "identity"),
            "rel_err": src.get("rel_err"), "grade": src.get("grade"),
            "role": row.get("role", "responsibility"),
            "source": f"spec:{s}"})
    return out


def guard_conditions(prof, blocks: Sequence[str], *,
                     target_specs: Dict[str, float], spec_dir: Dict[str, str],
                     assembled: Dict[str, Any],
                     exclude: Sequence[str] = (),
                     include_failing: bool = False) -> List[Dict[str, Any]]:
    """Conditions for the specs this coalition must not BREAK."""
    links = local_links(prof, blocks)
    status = spec_status(target_specs, spec_dir, assembled)
    skip = set(exclude)
    rows = []
    for spec, srcs in links.items():
        if spec in skip or spec not in target_specs:
            continue
        met = (status.get(spec) or {}).get("met")
        if met is None:
            continue
        if met is not True and not include_failing:
            continue
        rows.append({"spec": spec, "measured_by": srcs, "role": "guard",
                     "currently_met": bool(met),
                     "assembled_value": status[spec]["value"],
                     "reason": (f"{spec} PASSES now "
                                f"({status[spec]['value']} vs "
                                f"{status[spec]['threshold']}); kept in J_C as "
                                f"a 0-capped guard so the search cannot break "
                                f"it for free")})
    return conditions(rows, target_specs=target_specs, spec_dir=spec_dir)


def condition_term(value, threshold, direction) -> Dict[str, Any]:
    """The system objective's own normalisation, applied to a local reading."""
    v, t = _f(value), _f(threshold)
    if v is None or t is None:
        return {"value": v, "term": 1.0, "met": False,
                "why": "no finite local value for this condition"}
    viol = (v - t) if direction == "max" else (t - v)
    den = abs(v) + abs(t)
    term = 0.0 if den < 1e-30 else max(0.0, viol) / den
    return {"value": v, "term": term, "met": viol <= 0.0}


def summarise(rounds: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Run-level roll-up for the report."""
    n_prop = n_val = n_rej = 0
    per_rule: Dict[str, int] = {}
    sizes: List[int] = []
    for r in rounds or ():
        for lbl, m in (r.get("responsibility") or {}).items():
            n_prop += len(m.get("proposed") or ())
            v = m.get("validated") or []
            n_val += len(v)
            sizes.append(len(v))
            for x in m.get("rejected") or ():
                n_rej += 1
                per_rule[x.get("rule", "?")] = per_rule.get(x.get("rule", "?"), 0) + 1
    return {"n_proposed": n_prop, "n_validated": n_val, "n_rejected": n_rej,
            "rejection_rules": per_rule,
            "mean_conditions_per_coalition":
                (sum(sizes) / len(sizes)) if sizes else 0.0,
            "max_conditions_per_coalition": max(sizes) if sizes else 0}


def tradeoff_report(resp_specs: Sequence[str], effects: Dict[str, Any]
                    ) -> Dict[str, Any]:
    """A globally non-positive patch that still moved a responsibility spec the right way is evidence, not noise."""
    resp = set(resp_specs or ())
    imp_resp, imp_other, deg = [], [], []
    for s, e in (effects or {}).items():
        if not isinstance(e, dict):
            continue
        if e.get("effect") == "IMPROVED":
            (imp_resp if s in resp else imp_other).append(s)
        elif e.get("effect") == "DEGRADED":
            deg.append(s)
    return {"responsibility_specs_improved": sorted(imp_resp),
            "other_specs_improved": sorted(imp_other),
            "specs_degraded": sorted(deg),
            "compensation_needed": sorted(deg),
            "is_tradeoff": bool(imp_resp) and bool(deg)}


DIRECT = "DIRECT"
CURRENT_BOTTLENECK = "CURRENT_BOTTLENECK"
MEASURED_SYSTEM_EFFECT = "MEASURED_SYSTEM_EFFECT"
NON_BOTTLENECK = "NON_BOTTLENECK"
CURRENTLY_SATISFIED = "CURRENTLY_SATISFIED"
NO_CURRENT_SYSTEM_EVIDENCE = "NO_CURRENT_SYSTEM_EVIDENCE"

AGG_WORST_OF_BLOCKS = "worst_of_blocks"
AGG_DIRECT = "direct"


def aggregation(spec: str, prof, blocks_all: Sequence[str]) -> Dict[str, Any]:
    """Which blocks measure `spec`, and how the global value follows."""
    owners = []
    for b in blocks_all:
        try:
            if spec in (prof.spec_to_local(b) or {}):
                owners.append(b)
        except Exception:
            pass
    kind = AGG_WORST_OF_BLOCKS if len(owners) > 1 else AGG_DIRECT
    return {"spec": spec, "owners": owners, "kind": kind}


def bottleneck(spec: str, direction: str, local_values: Dict[str, Dict[str, Any]],
               prof, blocks_all: Sequence[str]) -> Dict[str, Any]:
    """The block currently limiting `spec`, from measurements already taken."""
    agg = aggregation(spec, prof, blocks_all)
    vals = {}
    for b in agg["owners"]:
        metric = (prof.spec_to_local(b) or {}).get(spec, (None, None))[0]
        v = _f((local_values.get(b) or {}).get(metric))
        if v is None and metric is not None:
            v = _f((local_values.get(b) or {}).get(spec))
        if v is not None:
            vals[b] = v
    if not vals:
        return {**agg, "values": {}, "bottleneck": [], "known": False}
    worst = (min(vals.values()) if direction == "min" else max(vals.values()))
    lim = sorted(b for b, v in vals.items() if v == worst)
    return {**agg, "values": vals, "bottleneck": lim, "known": True,
            "worst_value": worst}


def spec_status(target_specs: Dict[str, float], spec_dir: Dict[str, str],
                assembled: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """PASS / FAIL per global spec at the current assembled point."""
    out = {}
    for s, t in target_specs.items():
        v = _f((assembled or {}).get(s))
        d = spec_dir.get(s)
        if v is None or d not in ("min", "max"):
            out[s] = {"value": v, "threshold": t, "direction": d,
                      "met": None, "status": "UNKNOWN"}
            continue
        met = (v <= t) if d == "max" else (v >= t)
        out[s] = {"value": v, "threshold": t, "direction": d, "met": met,
                  "status": "PASS" if met else "FAIL"}
    return out


def validate_responsibility(proposed: Sequence[str], *, prof,
                            blocks: Sequence[str], blocks_all: Sequence[str],
                            rounds: Sequence[Dict[str, Any]],
                            target_specs: Dict[str, float],
                            spec_dir: Dict[str, str],
                            assembled: Dict[str, Any],
                            local_values: Dict[str, Dict[str, Any]]
                            ) -> Dict[str, Any]:
    """Capability -> CURRENT responsibility."""
    links = local_links(prof, blocks)
    eff = measured_effects(rounds, blocks)
    status = spec_status(target_specs, spec_dir, assembled)
    kept, rejected = [], []
    for spec in dict.fromkeys(str(s) for s in (proposed or ())):
        if spec not in target_specs:
            rejected.append({"spec": spec, "rule": NOT_A_SPEC,
                             "reason": "not one of the benchmark's scored specs"})
            continue
        st = status.get(spec) or {}
        if st.get("met") is True:
            rejected.append({"spec": spec, "rule": CURRENTLY_SATISFIED,
                             "reason": (f"{spec} already passes at the current "
                                        f"point ({st.get('value')} vs "
                                        f"{st.get('threshold')})")})
            continue
        if spec not in links:
            if spec in eff:
                rejected.append({"spec": spec, "rule": MEASURED_EFFECT,
                                 "evidence": eff[spec],
                                 "reason": ("moved it in the assembled circuit "
                                            "before, but no member measures it "
                                            "locally")})
            else:
                rejected.append({"spec": spec, "rule": NO_EVIDENCE,
                                 "reason": "no member measures it locally"})
            continue
        bn = bottleneck(spec, st.get("direction"), local_values, prof, blocks_all)
        mine = set(blocks)
        improved_before = any(
            e == "IMPROVED" for sp, row in eff.items() if sp == spec
            for e in row.get("effects", []))
        if bn["kind"] == AGG_DIRECT:
            why, detail = DIRECT, {"owners": bn["owners"]}
        elif bn["known"] and (set(bn["bottleneck"]) & mine):
            why, detail = CURRENT_BOTTLENECK, {
                "bottleneck": bn["bottleneck"], "values": bn["values"],
                "worst_value": bn.get("worst_value")}
        elif improved_before:
            why, detail = MEASURED_SYSTEM_EFFECT, {"evidence": eff.get(spec)}
        elif not bn["known"]:
            why, detail = DIRECT, {"note": "no local values measured yet for "
                                           "the other owners; capability alone"}
        else:
            rejected.append({
                "spec": spec, "rule": NON_BOTTLENECK,
                "reason": (f"{spec} is aggregated over {bn['owners']}; the "
                           f"current limiter is {bn['bottleneck']} "
                           f"(values {bn['values']}), not this coalition"),
                "bottleneck": bn["bottleneck"], "values": bn["values"]})
            continue
        src = links[spec]
        kept.append({"spec": spec, "evidence": LOCAL_METRIC, "why": why,
                     "why_detail": detail, "measured_by": src,
                     "assembled_value": st.get("value"),
                     "aggregation": bn["kind"],
                     "reason": (f"{spec} FAILS now ({st.get('value')} vs "
                                f"{st.get('threshold')}); {why}; measured by "
                                f"{src[0]['block']}.{src[0]['local_metric']} "
                                f"(rel_err {src[0]['rel_err']})")})
    return {"validated": kept, "rejected": rejected,
            "available_local": sorted(links), "moved_before": sorted(eff),
            "spec_status": status}
