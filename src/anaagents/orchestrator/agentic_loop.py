"""Agentic closed-loop driver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from anaagents.contracts import BehavioralContract, Metric


_BLOCK_DECK_ATTRS: Dict[str, List[Tuple[str, str]]] = {
}


def contracts_from_allocation(
    allocation: Dict[str, Dict[str, Any]],
    related_top_spec: Optional[Dict[str, str]] = None,
) -> Dict[str, BehavioralContract]:
    """Convert the glue allocator output ``{block: {metric: {target, dir}}}`` into per-block :class:`BehavioralContract`s (the deterministic contracts)."""
    out: Dict[str, BehavioralContract] = {}
    rel = related_top_spec or {}
    for block, tgts in allocation.items():
        if block == "__all__" or not isinstance(tgts, dict):
            continue
        metrics: List[Metric] = []
        for metric, spec in tgts.items():
            try:
                target = float(spec["target"])
            except (TypeError, ValueError, KeyError):
                continue
            direction = str(spec.get("dir", "min"))
            if direction == "min":
                m = Metric(metric, direction="decrease", aspiration_high=target,
                           related_top_spec=rel.get(metric))
            else:
                m = Metric(metric, direction="increase", aspiration_low=target,
                           related_top_spec=rel.get(metric))
            metrics.append(m)
        out[block] = BehavioralContract(group=block, metrics=metrics)
    return out


@dataclass
class LoopContext:
    benchmark: str
    ev: Any
    base_bounds: Dict[str, Tuple[float, float]]
    target_specs: Dict[str, float]
    log_params: Set[str]
    int_params: Set[str]
    blocks_order: List[str]
    block_params: Dict[str, List[str]]
    block_evals: Dict[str, Callable]
    aes_weights: Dict[str, float]
    aes_mean: float
    det_contracts: Dict[str, BehavioralContract]
    related_top_spec: Dict[str, str]
    block_owned_specs: Dict[str, List[str]]


def _setup(benchmark: str, spec_target: str, weights_path: str) -> LoopContext:
    from pathlib import Path
    from anaagents.eval.composed import ComposedEvaluator
    from anaagents.orchestrator import glue
    from anaagents.experiments import run_ours

    ev = ComposedEvaluator(benchmark, spec_target=spec_target)
    blocks = glue.make_blocks(benchmark)
    blocks_order = list(blocks.keys())
    block_params = {b: list(v["params"]) for b, v in blocks.items()}
    block_evals = dict(run_ours._BLOCK_EVALUATORS[benchmark])

    weights = run_ours._load_block_aes_weights(benchmark, Path(weights_path))
    aes_mean = (sum(weights.values()) / len(weights)) if weights else 1.0
    if not weights:
        raise FileNotFoundError(
            f"no block AES weights for {benchmark!r} in {weights_path}; "
            f"measure them with scripts/measure_aes_weights.py")

    alloc = glue.allocate_fn(ev.target_specs, blocks)
    related: Dict[str, str] = {}
    owned: Dict[str, List[str]] = {}
    ownership = getattr(glue, "_OWNERSHIP", {}).get(benchmark, {})
    for spec, entry in ownership.items():
        try:
            kind, payload = entry
            if kind == "loop" or payload is None:
                continue
            metric = payload[1]
            related[str(metric)] = spec
            owner_blocks = ([payload[0]] if kind == "single"
                            else list(payload[0]))
            for ob in owner_blocks:
                owned.setdefault(ob, []).append(spec)
        except Exception:
            continue
    det_contracts = contracts_from_allocation(alloc, related)

    return LoopContext(
        benchmark=benchmark, ev=ev, base_bounds=ev.base_bounds,
        target_specs=ev.target_specs, log_params=set(ev.log_params),
        int_params=set(ev.int_params), blocks_order=blocks_order,
        block_params=block_params, block_evals=block_evals,
        aes_weights=weights, aes_mean=aes_mean, det_contracts=det_contracts,
        related_top_spec=related, block_owned_specs=owned,
    )


_RHO_SYS = 0.1
