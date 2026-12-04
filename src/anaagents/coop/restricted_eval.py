"""A block evaluator built from the ASSEMBLED simulator, for blocks that have no standalone testbench."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence


def _finite(v) -> bool:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return False
    return f == f and not math.isinf(f)


class RestrictedAssembledEvaluator:
    """Assembled simulator restricted to one block's parameters."""

    def __init__(self, block: str, ev, owned: Sequence[str],
                 frozen: Dict[str, float], ledger,
                 expose_specs: Sequence[str] = (),
                 max_calls: int = 8, tag: str = "characterization",
                 observe=None, say=print):
        self.block = block
        self.ev = ev
        self.observe = observe
        self.owned = list(owned)
        self.frozen = {k: float(v) for k, v in frozen.items()}
        self.ledger = ledger
        self.expose_specs = list(expose_specs)
        self.default_stage_cap = int(max_calls)
        self.stage = str(tag)
        self.stage_cap: Dict[str, int] = {self.stage: int(max_calls)}
        self.calls_by_stage: Dict[str, int] = {}
        self.say = say
        self.refused: List[Dict[str, Any]] = []
        self.history: List[Dict[str, Any]] = []
        self.in_dataset = 0

    @property
    def n_calls(self) -> int:
        """Total across the run -- for reporting only; it caps nothing."""
        return sum(self.calls_by_stage.values())

    @property
    def deck(self) -> str:
        return f"<assembled simulator restricted to {self.block}>"

    def report(self) -> Dict[str, Any]:
        """Evidence for the report: how many assembled sims this cost, and exactly which parameters were allowed to move."""
        return {"block": self.block,
                "kind": "restricted assembled evaluator",
                "reason": "no standalone local testbench exists for this block; "
                          "writing one is forbidden by the no-new-testbench rule",
                "varied_parameters": self.owned,
                "frozen_parameter_count": len(
                    [p for p in self.frozen if p not in self.owned]),
                "charged_as": "full assembled simulation (1.0 AES each)",
                "cap_scope": "per stage / per repair episode (NOT run-global)",
                "default_stage_cap": self.default_stage_cap,
                "stage_caps": dict(self.stage_cap),
                "calls_by_stage": dict(self.calls_by_stage),
                "calls_used_total": self.n_calls,
                "authoritative_budget": "the AES ledger",
                "routed_through_persistent_dataset": self.observe is not None,
                "calls_stored_in_dataset": self.in_dataset,
                "refused": self.refused}

    def evaluate(self, params: Dict[str, float],
                 iface: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        """Run the assembled circuit with `params` applied to THIS block only."""
        if iface:
            self.refused.append(
                {"request": dict(iface),
                 "reason": "this block has no incoming interface condition "
                           "(it is the shared source); nothing was injected"})

        st = self.stage
        cap = self.stage_cap.get(st, self.default_stage_cap)
        used = self.calls_by_stage.get(st, 0)
        if used >= cap:
            self.refused.append(
                {"request": "evaluate", "stage": st,
                 "reason": f"per-stage allowance {cap} reached for stage {st!r} "
                           f"(earlier stages are NOT charged against it)"})
            return {}
        x = dict(self.frozen)
        applied, ignored = {}, {}
        for p, v in (params or {}).items():
            if p in self.owned:
                x[p] = float(v)
                applied[p] = float(v)
            else:
                ignored[p] = v
        if ignored:
            self.refused.append(
                {"request": ignored,
                 "reason": f"parameters not owned by {self.block}; held at the "
                           f"full-circuit operating point"})

        if self.observe is not None:
            o = self.observe(x, st)
            if o is None:
                self.refused.append({"request": "evaluate", "stage": st,
                                     "reason": "AES budget exhausted"})
                return {}
            spec = o["spec"]
            self.in_dataset = self.in_dataset + 1
        else:
            if not self.ledger.charge_assembled(st):
                self.refused.append({"request": "evaluate", "stage": st,
                                     "reason": "AES budget exhausted"})
                return {}
            spec = self.ev.evaluate(x)
        self.calls_by_stage[st] = self.calls_by_stage.get(st, 0) + 1

        out: Dict[str, float] = {}
        for k, v in (spec or {}).items():
            if not _finite(v):
                continue
            if k.startswith("_iface_"):
                out[k[len("_iface_"):]] = float(v)
            elif k in self.expose_specs:
                out[k] = float(v)
        self.history.append({"x_owned": applied, "metrics": dict(out),
                             "stage": st, "call_in_stage": self.calls_by_stage[st],
                             "call": self.n_calls})
        return out
