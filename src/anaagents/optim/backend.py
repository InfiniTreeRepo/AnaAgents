"""OptimizerBackend — TuRBO by default, SCBO only when constrained."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from anaagents.optim.scbo import run_scbo

Bounds = Dict[str, Tuple[float, float]]


def _no_constraints(_x: Dict[str, float]) -> Dict[str, float]:
    """Empty constraint set → run_scbo runs in unconstrained (TuRBO) mode."""
    return {}


def turbo_optimize(
    objective: Callable[[Dict[str, float]], float],
    base_bounds: Bounds,
    budget: int,
    seed: int = 0,
    *,
    soft_prior: Optional[Dict[str, Dict[str, float]]] = None,
    log_params: Optional[Set[str]] = None,
    int_params: Optional[Set[str]] = None,
    prior_evals: Optional[List[Dict[str, Any]]] = None,
    n_init: Optional[int] = None,
    allow_expansion: bool = True,
    resume_state: Optional[Any] = None,
    constraints: Optional[Callable[[Dict[str, float]], Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Minimise ``objective`` over ``base_bounds`` with ``run_scbo``."""
    return run_scbo(
        objective=objective,
        constraints=constraints or _no_constraints,
        base_bounds=base_bounds,
        soft_prior=soft_prior,
        log_params=log_params,
        int_params=int_params,
        budget=int(budget),
        allow_expansion=allow_expansion,
        n_init=n_init,
        seed=seed,
        prior_evals=prior_evals,
        resume_state=resume_state,
    )
