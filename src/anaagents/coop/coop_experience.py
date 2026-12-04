"""Persistent experience ledger: every coalition intervention and its measured outcome."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

NOT_MEASURED = "NOT_MEASURED"
NOT_MEASURED_BUDGET = "NOT_MEASURED_BUDGET"

BOUNDARY_RTOL = 1e-9

INTERACTION_ZERO = 1e-12


def _f(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x and not math.isinf(x) else None


def same_boundary(a: Optional[Dict[str, Any]], b: Optional[Dict[str, Any]],
                  rtol: float = BOUNDARY_RTOL) -> bool:
    """Is this the same injected operating point?"""
    a, b = a or {}, b or {}
    if set(a) != set(b):
        return False
    for k in a:
        va, vb = _f(a[k]), _f(b[k])
        if va is None or vb is None:
            if a[k] != b[k]:
                return False
            continue
        if abs(va - vb) > rtol * max(1.0, abs(va), abs(vb)):
            return False
    return True


def coalition_id(members: Sequence[str]) -> Tuple[str, ...]:
    """Canonical key so `{ldo, refgen}` and `{refgen, ldo}` are one coalition."""
    return tuple(sorted(str(m) for m in members))


class ExperienceLedger:
    """Append-only."""

    def __init__(self, outdir=None):
        self.local_samples: List[Dict[str, Any]] = []
        self.intervention_history: List[Dict[str, Any]] = []
        self.interface_history: List[Dict[str, Any]] = []
        self.coordinator_history: List[Dict[str, Any]] = []
        self.interactions: List[Dict[str, Any]] = []
        self._order = 0
        self.outdir = Path(outdir) / "experience" if outdir else None
        if self.outdir:
            self.outdir.mkdir(parents=True, exist_ok=True)

    def record_local_sample(self, *, round: int, members: Sequence[str],
                            block: str, partition: Sequence[Sequence[str]],
                            simulation_id: Optional[str],
                            x_local: Dict[str, float],
                            boundary_context: Dict[str, Any],
                            active_metrics: Sequence[str],
                            raw_local_metrics: Dict[str, Any],
                            local_objective_terms: Sequence[Dict[str, Any]],
                            J_local: Optional[float], source: str,
                            accepted_as_local_best: bool = False
                            ) -> Dict[str, Any]:
        self._order += 1
        row = {"order": self._order, "round": int(round),
               "coalition_id": list(coalition_id(members)),
               "coalition_members": list(members), "block": str(block),
               "partition": [list(g) for g in partition],
               "simulation_id": simulation_id,
               "x_local": {k: float(v) for k, v in (x_local or {}).items()},
               "boundary_context": dict(boundary_context or {}),
               "active_metrics": list(active_metrics or []),
               "raw_local_metrics": dict(raw_local_metrics or {}),
               "local_objective_terms": [dict(t) for t in
                                         (local_objective_terms or [])],
               "J_local": _f(J_local), "source": str(source),
               "accepted_as_local_best": bool(accepted_as_local_best)}
        self.local_samples.append(row)
        return row

    def mark_local_best(self, round: int, members: Sequence[str],
                        x_local: Dict[str, float]) -> int:
        """Flag the samples of this round/coalition that ARE the chosen best."""
        cid, n = list(coalition_id(members)), 0
        for r in self.local_samples:
            if r["round"] != round or r["coalition_id"] != cid:
                continue
            if all(abs(float(r["x_local"].get(p, float("nan"))) - float(v))
                   <= 0.0 for p, v in (x_local or {}).items()
                   if p in r["x_local"]) and r["x_local"]:
                r["accepted_as_local_best"] = True
                n += 1
        return n

    def record_intervention(self, **row) -> Dict[str, Any]:
        """One coalition, one round."""
        self._order += 1
        r = {"order": self._order}
        r.update(row)
        r["coalition_id"] = list(coalition_id(row.get("coalition_members")
                                              or []))
        self.intervention_history.append(r)
        return r

    def record_interface(self, **row) -> Dict[str, Any]:
        self._order += 1
        r = {"order": self._order}
        r.update(row)
        self.interface_history.append(r)
        return r

    def record_coordinator(self, **row) -> Dict[str, Any]:
        self._order += 1
        r = {"order": self._order}
        r.update(row)
        self.coordinator_history.append(r)
        return r

    def record_interaction(self, *, round: int, affected_coalition: str,
                           conditioning_coalitions: Sequence[str],
                           standalone_V: Optional[float],
                           conditional_V: Optional[float]) -> Dict[str, Any]:
        """Interaction is the CHANGE in measured credit, not a sign change."""
        sa, cv = _f(standalone_V), _f(conditional_V)
        delta = None if (sa is None or cv is None) else cv - sa
        flip = (sa is not None and cv is not None and
                ((sa > 0 > cv) or (sa < 0 < cv)))
        if delta is None:
            reading = ("one of the two values was not measured; no interaction "
                       "can be computed and none must be assumed")
        elif abs(delta) <= INTERACTION_ZERO:
            reading = ("interaction_delta is effectively zero: the conditional "
                       "credit equals the standalone credit, so there is no "
                       "interaction evidence here")
        elif delta > 0:
            reading = (f"positive synergy: applying it after "
                       f"{list(conditioning_coalitions)} is worth "
                       f"{delta:+.6g} MORE than alone"
                       + (" (and the sign flipped)" if flip else ""))
        else:
            reading = (f"antagonistic: applying it after "
                       f"{list(conditioning_coalitions)} is worth "
                       f"{delta:+.6g} relative to alone"
                       + (", and the sign flipped -- the coalition is not bad "
                          "in itself, it is coupled to what was already "
                          "accepted" if flip else ""))
        self._order += 1
        r = {"order": self._order, "round": int(round),
             "coalition": affected_coalition,
             "affected_coalition": affected_coalition,
             "conditioning_coalitions": list(conditioning_coalitions),
             "standalone_V": sa, "conditional_V": cv,
             "interaction_delta": delta, "sign_flip": bool(flip),
             "reading": reading}
        self.interactions.append(r)
        return r

    def block_history(self, block: str) -> List[Dict[str, Any]]:
        """Every intervention this block took part in, across ALL coalitions."""
        return [r for r in self.intervention_history
                if block in (r.get("coalition_members") or [])]

    def coalition_history(self, members: Sequence[str]) -> List[Dict[str, Any]]:
        cid = list(coalition_id(members))
        return [r for r in self.intervention_history
                if r.get("coalition_id") == cid]

    def interface_rows(self, producer=None, consumer=None, quantity=None
                       ) -> List[Dict[str, Any]]:
        out = []
        for r in self.interface_history:
            if producer and r.get("producer") != producer:
                continue
            if consumer and r.get("consumer") != consumer:
                continue
            if quantity and r.get("quantity") != quantity:
                continue
            out.append(r)
        return out

    def block_samples(self, block: str) -> List[Dict[str, Any]]:
        return [r for r in self.local_samples if r["block"] == block]

    def reusable_local_samples(self, block: str,
                               boundary_context: Dict[str, Any],
                               rtol: float = BOUNDARY_RTOL
                               ) -> List[Dict[str, Any]]:
        """Samples of `block` taken at the SAME injected boundary."""
        return [r for r in self.local_samples
                if r["block"] == block
                and same_boundary(r["boundary_context"], boundary_context, rtol)]

    def relevant_summary(self, *, round: int,
                         partition: Sequence[Sequence[str]],
                         interfaces: Sequence[Dict[str, Any]] = (),
                         max_rows_per_block: int = 3) -> str:
        """A compact digest of the history that touches THIS round."""
        blocks = [b for g in partition for b in g]
        lines: List[str] = []
        for b in blocks:
            rows = [r for r in self.block_history(b) if r.get("round") != round]
            if not rows:
                continue
            lines.append(f"  {b}:")
            for r in rows[-max_rows_per_block:]:
                lbl = "+".join(r.get("coalition_members") or [])
                am = ", ".join(r.get("active_metrics") or []) or "-"
                dj = r.get("delta_J_local")
                djs = (f"J_local {r.get('J_local_before'):.6g} -> "
                       f"{r.get('J_local_after'):.6g}"
                       if isinstance(r.get("J_local_before"), (int, float))
                       and isinstance(r.get("J_local_after"), (int, float))
                       else "J_local n/a")
                vs = r.get("V_standalone")
                vss = f"{vs:+.6g}" if isinstance(vs, (int, float)) else str(vs)
                vc = r.get("conditional_V")
                vcs = (f"{vc:+.6g}" if isinstance(vc, (int, float))
                       else str(vc))
                lines.append(
                    f"    r{r.get('round')} in [{lbl}] metric {am}: {djs}"
                    f"{'' if dj is None else f' (delta {dj:+.3g})'}, "
                    f"V_standalone={vss}, V_conditional={vcs}, "
                    f"{'accepted' if r.get('accepted_into_round_candidate') else 'rejected'}"
                    f"{'' if not r.get('rejection_reason') else ' -- ' + str(r['rejection_reason'])}")
        for f in interfaces:
            rows = [r for r in self.interface_rows(f.get("producer"),
                                                   f.get("consumer"),
                                                   f.get("quantity"))
                    if r.get("round") != round]
            if not rows:
                continue
            last = rows[-1]
            lines.append(
                f"  interface {last.get('producer')}->{last.get('consumer')}"
                f"[{last.get('quantity')}]: r{last.get('round')} "
                f"{last.get('status')}"
                + (f", gap={last['gap']:.4g}"
                   if isinstance(last.get("gap"), (int, float)) else ""))
        inter = [r for r in self.interactions
                 if r.get("round") != round
                 and isinstance(r.get("interaction_delta"), (int, float))
                 and abs(r["interaction_delta"]) > INTERACTION_ZERO]
        for r in inter[-3:]:
            lines.append(
                f"  interaction r{r['round']}: {r['coalition']} "
                f"V_standalone={r['standalone_V']:+.6g} -> "
                f"V_conditional={r['conditional_V']:+.6g} after "
                f"{r['conditioning_coalitions']}, "
                f"interaction_delta={r['interaction_delta']:+.6g}"
                f"{', sign_flip' if r.get('sign_flip') else ''}")
        rep = self.repeated_negative(exclude_round=round)
        for k, v in rep.items():
            lines.append(f"  repeated: [{k}] has produced V_standalone <= 0 in "
                         f"{v} separate rounds")
        return "\n".join(lines)

    def system_effect_digest(self, *, round: int,
                             partition: Sequence[Sequence[str]] = (),
                             max_rounds: int = 2,
                             max_specs: int = 4) -> str:
        """Earlier rounds' MEASURED system-level intervention effects."""
        blocks = {b for g in (partition or ()) for b in g}
        rows = [r for r in self.intervention_history
                if isinstance(r.get("round"), int) and r["round"] < round
                and (not blocks
                     or blocks & set(r.get("coalition_members") or ()))]
        rnds = sorted({r["round"] for r in rows})[-int(max_rounds):]
        out: List[str] = []
        for r in rows:
            if r["round"] not in rnds:
                continue
            lbl = "+".join(r.get("coalition_members") or [])
            am = ", ".join(r.get("active_metrics") or []) or "-"
            v = r.get("V_standalone")
            vs = f"{v:+.6g}" if isinstance(v, (int, float)) else str(v)
            out.append(f"  r{r['round']} [{lbl}] metric {am}: V_standalone="
                       f"{vs}, case={r.get('diagnostic_case', '-')}")
            eff = r.get("system_spec_effects") or {}
            moved = [(s, e) for s, e in eff.items()
                     if isinstance(e, dict)
                     and (e.get("effect") in ("IMPROVED", "DEGRADED")
                          or e.get("threshold_event") in ("FAIL_TO_PASS",
                                                          "PASS_TO_FAIL"))]
            moved.sort(key=lambda it: 0 if it[1].get("threshold_event") in
                       ("FAIL_TO_PASS", "PASS_TO_FAIL") else 1)
            for s, e in moved[:int(max_specs)]:
                ev = e.get("threshold_event")
                out.append(f"      {s}: {e.get('effect')}"
                           + (f" {ev}" if ev in ("FAIL_TO_PASS",
                                                 "PASS_TO_FAIL") else ""))
            for p in (r.get("case_a_diagnostic") or {}
                      ).get("verified_local_system_pairs") or []:
                out.append(f"      VERIFIED {p.get('local_metric')} -> "
                           f"{p.get('system_spec')}: local improved="
                           f"{p.get('local_improved')}, system "
                           f"{p.get('system_effect')}")
        return "\n".join(out)

    def repeated_negative(self, exclude_round: Optional[int] = None
                          ) -> Dict[str, int]:
        """CASE E input: which coalition keeps coming back negative."""
        out: Dict[str, int] = {}
        for r in self.intervention_history:
            if exclude_round is not None and r.get("round") == exclude_round:
                continue
            v = r.get("V_standalone")
            if isinstance(v, (int, float)) and v <= 0:
                k = "+".join(r.get("coalition_members") or [])
                out[k] = out.get(k, 0) + 1
        return {k: v for k, v in out.items() if v >= 2}

    def counts(self) -> Dict[str, int]:
        return {"local_samples": len(self.local_samples),
                "intervention_history": len(self.intervention_history),
                "interface_history": len(self.interface_history),
                "coordinator_history": len(self.coordinator_history),
                "interactions": len(self.interactions),
                "sign_flips": sum(1 for r in self.interactions
                                  if r.get("sign_flip"))}

    def flush(self) -> Optional[Dict[str, str]]:
        """Write the raw streams to disk."""
        if not self.outdir:
            return None
        paths = {}
        for name in ("local_samples", "intervention_history",
                     "interface_history", "coordinator_history",
                     "interactions"):
            p = self.outdir / f"{name}.jsonl"
            with p.open("w") as fh:
                for row in getattr(self, name):
                    fh.write(json.dumps(row, default=str) + "\n")
            paths[name] = str(p)
        return paths


def mismatch_case(local_improved: Optional[bool],
                  V_standalone: Any,
                  V_conditional: Any = NOT_MEASURED,
                  repeated_negative: int = 0) -> Dict[str, str]:
    """Classify one coalition's round outcome."""
    vs = _f(V_standalone)
    vc = _f(V_conditional)
    if vs is None:
        return {"case": "UNKNOWN",
                "reading": (f"V_standalone is {V_standalone}; it was not "
                            f"measured and must not be read as zero or "
                            f"negative")}
    if repeated_negative >= 2 and vs <= 0:
        return {"case": "E",
                "reading": ("this coalition has come back with V_standalone "
                            f"<= 0 in {repeated_negative} separate rounds; "
                            "repeating the same local strategy is not "
                            "informative -- change the active metric, regroup, "
                            "or focus on the interface")}
    if vs > 0 and vc is not None and vc < 0:
        return {"case": "D",
                "reading": ("positive alone, negative once another accepted "
                            "coalition was applied: cross-coalition "
                            "interaction, not a bad coalition")}
    if vs > 0 and (vc is None or vc > 0):
        return {"case": "C",
                "reading": "robust positive intervention"}
    if local_improved and vs < 0:
        return {"case": "A",
                "reading": ("local J_local improved while the full circuit got "
                            "worse: local-global mismatch -- the active metric "
                            "is not the right proxy here")}
    if not local_improved and vs <= 0:
        return {"case": "B",
                "reading": ("the local search did not improve its own "
                            "objective either: the metric or the search was "
                            "ineffective, not the sizing")}
    return {"case": "A" if vs < 0 else "C",
            "reading": "see V_standalone sign"}


def composition_order(values: Dict[str, Any]) -> List[str]:
    """Positive `V_standalone` only, descending, deterministic label tie-break."""
    rows = [(k, _f(v)) for k, v in values.items()]
    pos = [(k, v) for k, v in rows if v is not None and v > 0]
    return [k for k, _ in sorted(pos, key=lambda kv: (-kv[1], kv[0]))]
