"""Stage primitives of the cooperative loop."""
from __future__ import annotations

import math
import re
from typing import Any, Dict, Optional, Sequence

TRUSTED = "TRUSTED"
APPROXIMATE = "APPROXIMATE"
UNRELIABLE = "UNRELIABLE"
OBSERVABLE_MISSING = "OBSERVABLE_MISSING"

_NUMERIC_OK = (TRUSTED, APPROXIMATE)

OBSERVABLE_AVAILABLE = "OBSERVABLE_AVAILABLE"
UNASSESSED = "UNASSESSED"
_STAGE1_STATUSES = (OBSERVABLE_AVAILABLE, OBSERVABLE_MISSING, UNASSESSED)


USABLE_REL = 0.10
APPROX_REL = 0.25


def _f(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x and not math.isinf(x) else None


_ELEM = re.compile(r"^([A-Za-z][\w]*)\s+(.*)$")
_GROUND = {"0", "gnd", "vss", "gnd!"}


def observed_capability(samples: Sequence[float]) -> Optional[Dict[str, Any]]:
    """The interval a few experiments HAPPENED to cover."""
    vals = [v for v in (_f(s) for s in samples) if v is not None]
    if not vals:
        return None
    return {"observed_low": min(vals), "observed_high": max(vals),
            "n_samples": len(vals),
            "caveat": ("this is the range these {} experiments covered, NOT a "
                       "proven reachable set; more targeted experiments may "
                       "widen it".format(len(vals)))}


OPTIMIZED = "OPTIMIZED"
NO_ACTIVE_CONDITIONS = "NO_ACTIVE_CONDITIONS"
NOT_OPTIMIZED = "NOT_OPTIMIZED"
ALREADY_SATISFIED = "ALREADY_SATISFIED"


def local_bo_run_status(block: str, n_constraints: int,
                        j_before: Optional[float], j_after: Optional[float],
                        n_bo: int, n_params_changed: int,
                        has_semantic_interface: bool,
                        feasible_tol: float = 0.0) -> Dict[str, Any]:
    """"The optimiser ran" and "the optimiser succeeded" are reported separately."""
    jb, ja = _f(j_before), _f(j_after)
    n = int(n_constraints)
    improved = None if (jb is None or ja is None) else bool(ja < jb)
    feasible = None if ja is None else bool(ja <= feasible_tol)
    if n <= 0:
        return {"block": block, "run_status": NO_ACTIVE_CONDITIONS,
                "active_local_constraints": 0, "improved": None,
                "feasible": None, "n_bo": int(n_bo),
                "n_params_changed": int(n_params_changed),
                "upstream_bug": bool(has_semantic_interface),
                "j_before": jb, "j_after": ja,
                "reason": ("no local constraint could be built"
                           + (", although this block DOES have a semantic "
                              "interface -- the interface/contract/local-"
                              "objective mapping upstream is at fault"
                              if has_semantic_interface else
                              ", and this block has no semantic interface"))}
    if int(n_bo) <= 0:
        return {"block": block, "run_status": NOT_OPTIMIZED,
                "active_local_constraints": n, "improved": improved,
                "feasible": feasible, "n_bo": 0,
                "n_params_changed": int(n_params_changed),
                "upstream_bug": False, "j_before": jb, "j_after": ja,
                "reason": ("constraints were active but no search iteration "
                           "ran (already satisfied at the seed, or the budget "
                           "or ledger stopped it)")}
    return {"block": block, "run_status": OPTIMIZED,
            "active_local_constraints": n, "improved": improved,
            "feasible": feasible, "n_bo": int(n_bo),
            "n_params_changed": int(n_params_changed), "upstream_bug": False,
            "j_before": jb, "j_after": ja,
            "reason": ("" if improved else
                       "the optimiser completed but did not improve J_block")}


def j_credit(n_specs: int, n_met: int, mean_violation: float) -> float:
    """A credit-only scalar whose ORDERING equals the incumbent rule."""
    m = _f(mean_violation)
    m = 0.0 if m is None or m < 0 else m
    return float(int(n_specs) - int(n_met)) + m / (1.0 + m)


NEG_FOM, LEXICOGRAPHIC = "neg_fom", "lexicographic"


def j_credit_neg_fom(n_specs: int, n_met: int, mean_violation: float) -> float:
    """J = -FoM."""
    m = _f(mean_violation)
    return float(0.0 if m is None or m < 0 else m)


def credit_fn(scalar: str):
    if scalar == NEG_FOM:
        return j_credit_neg_fom
    if scalar == LEXICOGRAPHIC:
        return j_credit
    raise ValueError(f"unknown credit scalar {scalar!r}; use "
                     f"{LEXICOGRAPHIC!r} or {NEG_FOM!r}")


def neg_fom_improved(before: Dict[str, Any], after: Dict[str, Any]
                     ) -> Dict[str, Any]:
    """`improved` iff mean_violation fell."""
    n = int(before.get("n_specs") or after.get("n_specs") or 0)
    nb, na = int(before.get("n_met", 0)), int(after.get("n_met", 0))
    mb = _f(before.get("mean_violation")) or 0.0
    ma = _f(after.get("mean_violation")) or 0.0
    imp = ma < mb
    why = (f"mean_violation fell {mb:.6g} -> {ma:.6g} (n_met {nb} -> {na})"
           if imp else
           f"mean_violation did not fall ({mb:.6g} -> {ma:.6g}), "
           f"n_met {nb} -> {na}")
    return {"improved": imp, "reason": why,
            "delta_n_met": na - nb,
            "delta_mean_violation": ma - mb,
            "coalition_value": mb - ma,
            "j_credit_before": mb, "j_credit_after": ma,
            "n_met_before": nb, "n_met_after": na,
            "mean_violation_before": mb, "mean_violation_after": ma,
            "credit_scalar": NEG_FOM,
            "rule": ("J = -FoM = mean_violation; a candidate is better iff "
                     "mean_violation falls, whatever n_met does. "
                     "coalition_value = J(before) - J(after), positive = better."),
            "note": ("this is the ABLATION arm. The default arm orders by "
                     "max n_met with mean_violation as the tie-break.")}


def improved_fn(scalar: str):
    if scalar == NEG_FOM:
        return neg_fom_improved
    if scalar == LEXICOGRAPHIC:
        return lexicographic_improved
    raise ValueError(f"unknown credit scalar {scalar!r}; use "
                     f"{LEXICOGRAPHIC!r} or {NEG_FOM!r}")


def lexicographic_improved(before: Dict[str, Any], after: Dict[str, Any]
                           ) -> Dict[str, Any]:
    """`improved` by the incumbent rule, with all three numbers logged."""
    n = int(before.get("n_specs") or after.get("n_specs") or 0)
    nb, na = int(before.get("n_met", 0)), int(after.get("n_met", 0))
    mb = _f(before.get("mean_violation")) or 0.0
    ma = _f(after.get("mean_violation")) or 0.0
    if na > nb:
        imp, why = True, f"n_met rose {nb} -> {na}"
    elif na == nb and ma < mb:
        imp, why = True, (f"n_met unchanged at {na}, mean_violation fell "
                          f"{mb:.6g} -> {ma:.6g}")
    elif na < nb:
        imp, why = False, f"n_met fell {nb} -> {na}"
    else:
        imp, why = False, (f"n_met unchanged at {na} and mean_violation did not "
                           f"fall ({mb:.6g} -> {ma:.6g})")
    jb, ja = j_credit(n, nb, mb), j_credit(n, na, ma)
    return {"improved": imp, "reason": why,
            "delta_n_met": na - nb,
            "delta_mean_violation": ma - mb,
            "coalition_value": jb - ja,
            "j_credit_before": jb, "j_credit_after": ja,
            "n_met_before": nb, "n_met_after": na,
            "mean_violation_before": mb, "mean_violation_after": ma,
            "rule": ("lexicographic, identical to the Full BO incumbent rule: "
                     "more specs met wins; on a tie, lower mean_violation. "
                     "coalition_value = J_credit(before) - J_credit(after), "
                     "positive = better."),
            "note": ("coalition_value is a DERIVED credit scalar. The BO "
                     "objective is unchanged and still minimises "
                     "mean_violation.")}


CREDIT_NEAR_ZERO = 1e-6


NOT_MEASURED = "NOT_MEASURED"


def contribution_record(block: str, contribution: Optional[float],
                        params_moved: int, loo_ran: bool) -> Dict[str, Any]:
    """Distinguish "measured zero" from "never measured"."""
    if int(params_moved) == 0:
        return {"block": block, "contribution": 0.0, "measured": True,
                "status": "MEASURED_ZERO_NO_CHANGE", "verdict": "no_effect",
                "next_coalition_action": ("this block's parameters never moved, "
                                          "so it cannot have contributed; "
                                          "deprioritise for the next round"),
                "simulation_spent": False, "permanent_blacklist": False,
                "still_optimised_by_full_bo": True,
                "budget_multiplier_applied": False}
    if not loo_ran or contribution is None:
        return {"block": block, "contribution": None, "measured": False,
                "status": NOT_MEASURED, "verdict": NOT_MEASURED,
                "next_coalition_action": ("no leave-one-out simulation was run "
                                          "for this block, so nothing can be "
                                          "concluded. Do NOT read this as zero "
                                          "or negative."),
                "simulation_spent": False, "permanent_blacklist": False,
                "still_optimised_by_full_bo": True,
                "budget_multiplier_applied": False}
    c = _f(contribution)
    if c is None:
        return contribution_record(block, None, params_moved, False)
    if c > CREDIT_NEAR_ZERO:
        v, act = "helped", "keep in the coalition"
    elif c < -CREDIT_NEAR_ZERO:
        v, act = ("hurt", "reject this local change and deprioritise the block "
                          "in the next coalition")
    else:
        v, act = ("no_effect", "freeze / deprioritise in the next cooperative "
                              "local repair")
    return {"block": block, "contribution": c, "measured": True,
            "status": "MEASURED", "verdict": v, "next_coalition_action": act,
            "simulation_spent": True, "permanent_blacklist": False,
            "still_optimised_by_full_bo": True,
            "budget_multiplier_applied": False}


K_COALITION_MAX = 3
