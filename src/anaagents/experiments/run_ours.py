"""Staged-pipeline runner (real components, end-to-end)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from anaagents.subblocks import afe_chain as afe_chain_blocks
from anaagents.subblocks import bgr_ldo as bgr_ldo_blocks
from anaagents.subblocks import ctdsm as ctdsm_blocks
from anaagents.subblocks import multirail as multirail_blocks
from anaagents.subblocks import refdac_big as refdac_big_blocks
from anaagents.subblocks import sar as sar_blocks


_BLOCK_EVALUATORS: Dict[str, Dict[str, Any]] = {
    "bgr_ldo": {
        "bandgap": bgr_ldo_blocks.eval_bandgap,
        "ldo": bgr_ldo_blocks.eval_ldo,
    },
    "sar": {
        "refgen": sar_blocks.eval_refgen,
        "cdac": sar_blocks.eval_cdac,
        "comparator": sar_blocks.eval_comparator,
    },
    "ctdsm": {
        "gm": ctdsm_blocks.eval_gm,
        "integrator": ctdsm_blocks.eval_integrator,
        "quantizer": ctdsm_blocks.eval_quantizer,
        "dac": ctdsm_blocks.eval_dac,
    },
    "bgr_ldo_sar": {
        "bandgap": bgr_ldo_blocks.eval_bandgap,
        "ldo": bgr_ldo_blocks.eval_ldo,
        "refgen": sar_blocks.eval_refgen,
        "cdac": sar_blocks.eval_cdac,
        "comparator": sar_blocks.eval_comparator,
    },
    "multirail": {
        "bandgap": multirail_blocks.eval_bandgap_mr,
        "bias": multirail_blocks.eval_bias,
        "rail_a": multirail_blocks.eval_rail_a,
        "rail_d": multirail_blocks.eval_rail_d,
    },
    "afe_chain": {
        "lna": afe_chain_blocks.eval_lna,
        "pga1": afe_chain_blocks.eval_pga1,
        "pga2": afe_chain_blocks.eval_pga2,
        "filt": afe_chain_blocks.eval_filt,
        "comp": afe_chain_blocks.eval_comp,
    },
    "refdac_big": {
        "reference": refdac_big_blocks.eval_ref,
        "channel_a": refdac_big_blocks.eval_channel_a,
        "channel_b": refdac_big_blocks.eval_channel_b,
        "channel_c": refdac_big_blocks.eval_channel_c,
    },
}

try:
    from anaagents.subblocks import pll as _pll_blocks

    _pll_evals = {
        "pfd": getattr(_pll_blocks, "eval_pfd", None),
        "cp": getattr(_pll_blocks, "eval_cp", None),
        "vco": getattr(_pll_blocks, "eval_vco", None),
        "divider": getattr(_pll_blocks, "eval_divider", None),
        "loop_filter": getattr(_pll_blocks, "eval_loopfilter", None),
    }
    if all(fn is not None for fn in _pll_evals.values()):
        _BLOCK_EVALUATORS["pll"] = _pll_evals
except Exception:
    pass


_RESULTS_ROOT = Path(__file__).resolve().parents[3] / "results"

_LOCKED_TOTAL_BUDGET: Dict[str, int] = {
    "bgr_ldo_sar": 420,
    "multirail": 336,
    "refdac_big": 420,
}


def _load_block_aes_weights(benchmark: str, weights_path: Path) -> Dict[str, float]:
    """Measured block-alone AES costs for ``benchmark``."""
    try:
        payload = json.loads(weights_path.read_text())
        entry = payload["W_BLOCK_per_benchmark"][benchmark]
    except Exception:
        return {}
    per = {str(k): float(v) for k, v in (entry.get("per_block") or {}).items()}
    mean = float(entry.get("mean", 1.0))
    out: Dict[str, float] = {}
    for block in _BLOCK_EVALUATORS.get(benchmark, {}):
        if block in per:
            out[block] = per[block]
        elif benchmark == "refdac_big" and block == "reference":
            out[block] = per.get("ref", mean)
        elif benchmark == "refdac_big" and block.startswith("channel_"):
            out[block] = per.get("dac_channel", mean)
        else:
            out[block] = mean
    return out
