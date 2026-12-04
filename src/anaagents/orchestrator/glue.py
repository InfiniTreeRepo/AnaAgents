"""Real-component wiring ("glue") for the staged AnaAgents pipeline."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from scipy.optimize import linprog


_REPO = Path(__file__).resolve().parents[3]


INTERFACE_PARAMS: Dict[str, Dict[str, List[str]]] = {
    "bgr_ldo": {
        "bandgap": ["M_MP_CORE", "M_MN_CORE"],
        "ldo": ["M_pass", "CL", "RFB", "Vb"],
    },
    "sar": {
        "refgen": ["c_ref"],
        "cdac": ["c_unit", "c_msb"],
    },
    "ctdsm": {
        "integrator": ["r_int", "c_int"],
        "dac": ["wn_dac_unit"],
    },
    "pll": {
        "loop_filter": ["lf_r1", "lf_c1", "lf_c2"],
        "cp": ["w_cp_bias"],
    },
    "bgr_ldo_sar": {
        "bandgap": ["M_MP_CORE", "M_MN_CORE"],
        "ldo": ["M_pass", "CL", "RFB", "Vb"],
        "refgen": ["c_ref"],
        "cdac": ["c_unit", "c_msb"],
    },
    "multirail": {
        "bandgap": ["M_CBG", "L_RPTAT"],
        "bias": ["L_RL_TOP", "L_RL_MID", "L_RL_BOT", "M_IBP_A", "M_IBP_D"],
        "rail_a": ["M_CC_A", "CL_A", "L_RFB1_A", "L_RFB2_A"],
        "rail_d": ["M_CC_D", "CL_D", "L_RFB1_D", "L_RFB2_D"],
    },
    "afe_chain": {
        "lna": ["cc_lna"],
        "pga1": ["cc_pga1"],
        "pga2": ["cc_pga2"],
        "filt": ["cc_filt", "rlpf", "clpf"],
        "comp": ["cc_comp"],
    },
    "refdac_big": {
        "reference": ["r_casc", "w_ch", "l_ch", "w_cl", "l_cl", "r_top"],
        "channel_a": [],
        "channel_b": [],
        "channel_c": [],
    },
}


def _run_team_module():
    """Per-benchmark block definitions (``BLOCKS``) and their prompt helpers."""
    from anaagents.benchdefs import blocks
    return blocks


def make_blocks(benchmark: str) -> Dict[str, Dict[str, Any]]:
    """Build the ``blocks`` dict ``run_staged`` expects for ``benchmark``."""
    rt = _run_team_module()
    if benchmark not in rt.BLOCKS:
        raise ValueError(f"no BLOCKS entry for benchmark {benchmark!r}")
    iface = INTERFACE_PARAMS.get(benchmark, {})
    blocks: Dict[str, Dict[str, Any]] = {}
    for name, info in rt.BLOCKS[benchmark].items():
        if name == "interfaces":
            continue
        blocks[name] = {
            "params": list(info["params"]),
            "role": info["role"],
            "interface_params": list(iface.get(name, [])),
        }
    return blocks


_BGR_LDO_SPEC_MAP: Dict[str, Tuple[str, str]] = {
    "line_reg_mV_max": ("line_reg_mV", "min"),
    "load_reg_mV_max": ("load_reg_mV", "min"),
    "psrr_1kHz_dB_min": ("psrr_1kHz_dB", "max"),
    "tstartup_ms_max": ("tstartup_ms", "min"),
}

_BGR_LDO_FLOORS = {
    "line_reg_mV": 0.5,
    "load_reg_mV": 1.0,
    "psrr_1kHz_dB": 5.0,
    "tstartup_ms": 0.02,
}


_SAR_OWNERSHIP: Dict[str, Tuple[str, Any]] = {
    "dnl_residue_max": ("single", ("cdac", "dnl_residue_V", "min")),
    "t_decision_max": ("single", ("comparator", "t_decision_s", "min")),
    "t_settle_max": ("single", ("cdac", "t_settle_s", "min")),
    "vref_dev_max": ("single", ("refgen", "vref_dev_V", "min")),
    "vmargin_diff_min": ("single", ("comparator", "vmargin_V", "max")),
    "pavg_max": ("additive", (["refgen", "cdac", "comparator"], "pavg_W", "min")),
}

_CTDSM_OWNERSHIP: Dict[str, Tuple[str, Any]] = {
    "dac_step_min": ("single", ("dac", "dac_step_V", "max")),
    "gain_gm_min": ("single", ("gm", "gain_gm_VpV", "max")),
    "int_slope_min": ("single", ("integrator", "int_slope_VpS", "max")),
    "t_dec_max": ("single", ("quantizer", "t_dec_s", "min")),
    "vmargin_q_min": ("single", ("quantizer", "vmargin_V", "max")),
    "pavg_max": (
        "additive",
        (["gm", "integrator", "quantizer", "dac"], "pavg_W", "min"),
    ),
}

_PLL_OWNERSHIP: Dict[str, Tuple[str, Any]] = {
    "pavg_max": ("loop", None),
    "vco_amp_min": ("single", ("vco", "vco_amp_V", "max")),
    "freq_err_max": ("loop", None),
    "phase_imb_max": ("loop", None),
    "verr_dev_max": ("loop", None),
}

_BGR_LDO_SAR_OWNERSHIP: Dict[str, Tuple[str, Any]] = {
    "line_reg_mV_max": ("additive", (["bandgap", "ldo"], "line_reg_mV", "min")),
    "load_reg_mV_max": ("single", ("ldo", "load_reg_mV", "min")),
    "psrr_1kHz_dB_min": ("each", (["bandgap", "ldo"], "psrr_1kHz_dB", "max")),
    "tstartup_ms_max": ("each", (["bandgap", "ldo"], "tstartup_ms", "min")),
    "vreg_sar_dev_mV_max": ("loop", None),
    "vref_dev_max": ("single", ("refgen", "vref_dev_V", "min")),
    "dnl_residue_max": ("single", ("cdac", "dnl_residue_V", "min")),
    "t_settle_max": ("single", ("cdac", "t_settle_s", "min")),
    "t_decision_max": ("single", ("comparator", "t_decision_s", "min")),
    "vmargin_diff_min": ("single", ("comparator", "vmargin_V", "max")),
    "pavg_max": ("loop", None),
}

_MULTIRAIL_OWNERSHIP: Dict[str, Tuple[str, Any]] = {
    "vout_a_err_mV_max": ("single", ("rail_a", "vout_a_err_mV", "min")),
    "vout_d_err_mV_max": ("single", ("rail_d", "vout_d_err_mV", "min")),
    "load_reg_a_mV_max": ("single", ("rail_a", "load_reg_a_mV", "min")),
    "load_reg_d_mV_max": ("single", ("rail_d", "load_reg_d_mV", "min")),
    "psrr_a_1kHz_dB_min": ("single", ("rail_a", "psrr_a_1kHz_dB", "max")),
    "psrr_d_1kHz_dB_min": ("single", ("rail_d", "psrr_d_1kHz_dB", "max")),
    "vbg_dev_mV_max": ("single", ("bandgap", "vbg_dev_mV", "min")),
    "tstartup_ms_max": ("each", (["rail_a", "rail_d"], "tstartup_ms", "min")),
    "pavg_mW_max": ("additive",
                    (["bandgap", "bias", "rail_a", "rail_d"],
                     "pavg_mW", "min")),
}

_AFE_CHAIN_OWNERSHIP: Dict[str, Tuple[str, Any]] = {
    "gain_total_dB_min": ("additive",
                          (["lna", "pga1", "pga2", "filt"], "gain_dB", "max")),
    "bw_total_kHz_min": ("each",
                         (["lna", "pga1", "pga2", "filt"], "bw_kHz", "max")),
    "noise_lna_uV_max": ("single", ("lna", "noise_uV", "min")),
    "swing_pga2_V_min": ("single", ("pga2", "swing_V", "max")),
    "atten_filt_dB_min": ("single", ("filt", "atten_dB", "max")),
    "t_decision_ns_max": ("single", ("comp", "t_decision_ns", "min")),
    "vmargin_V_min": ("single", ("comp", "vmargin_V", "max")),
    "pavg_uW_max": ("additive",
                    (["lna", "pga1", "pga2", "filt", "comp"], "pavg_uW", "min")),
    "settle_us_max": ("loop", None),
}

_REFDAC_BIG_OWNERSHIP: Dict[str, Tuple[str, Any]] = {
    "vref_mV_min": ("single", ("reference", "vref_mV", "max")),
    "vref_mV_max": ("single", ("reference", "vref_hi_mV", "min")),
    "line_mV_max": ("single", ("reference", "line_mV", "min")),
    "psrr_dB_min": ("single", ("reference", "psrr_dB", "max")),
    "tstart_us_max": ("single", ("reference", "tstart_us", "min")),
    "inl_lsb_max": ("each",
                    (["channel_a", "channel_b", "channel_c"], "inl_lsb", "min")),
    "dnl_lsb_max": ("each",
                    (["channel_a", "channel_b", "channel_c"], "dnl_lsb", "min")),
    "span_mV_min": ("each",
                    (["channel_a", "channel_b", "channel_c"], "span_mV", "max")),
    "vout_fs_V_min": ("each",
                      (["channel_a", "channel_b", "channel_c"], "vout_fs_V",
                       "max")),
    "match_mV_max": ("loop", None),
    "pwr_uW_max": ("additive",
                   (["reference", "channel_a", "channel_b", "channel_c"],
                    "pwr_uW", "min")),
}

_ADDITIVE_OPTS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "bgr_ldo_sar": {
        "line_reg_mV_max": {"floor": 0.5, "dominant": "bandgap"},
    },
}

_PAVG_FLOORS: Dict[str, float] = {
    "sar": 1e-7,
    "ctdsm": 1e-6,
    "pll": 1e-6,
    "bgr_ldo_sar": 1e-7,
    "multirail": 0.01,
    "afe_chain": 0.1,
    "refdac_big": 1.0,
}

_OWNERSHIP: Dict[str, Dict[str, Tuple[str, Any]]] = {
    "sar": _SAR_OWNERSHIP,
    "ctdsm": _CTDSM_OWNERSHIP,
    "pll": _PLL_OWNERSHIP,
    "bgr_ldo_sar": _BGR_LDO_SAR_OWNERSHIP,
    "multirail": _MULTIRAIL_OWNERSHIP,
    "afe_chain": _AFE_CHAIN_OWNERSHIP,
    "refdac_big": _REFDAC_BIG_OWNERSHIP,
}


def _system_target(system_specs: Dict[str, Any], key: str) -> float:
    """Read a scalar system threshold from ``system_specs``."""
    v = system_specs[key]
    if isinstance(v, (tuple, list)) and len(v) == 2:
        return 0.5 * (float(v[0]) + float(v[1]))
    return float(v)


def _shortfall_bias(
    block: str, metric: str, block_reports: Optional[Dict[str, Dict[str, Any]]]
) -> float:
    """A [0, 1] pressure factor to tighten ``block``'s ``metric`` more."""
    if not block_reports:
        return 0.0
    rep = block_reports.get(block)
    if not rep or rep.get("feasible", False):
        return 0.0
    obj = float(rep.get("best_obj", 0.0))
    if not math.isfinite(obj) or obj <= 0.0:
        return 0.0
    return min(1.0, obj)


def _split_additive_linprog(
    system_total: float,
    floors: Tuple[float, float],
    bias_first: float,
) -> Tuple[float, float]:
    """Split ``system_total`` between two blocks under a SUM constraint."""
    f_bgr, f_ldo = floors
    if system_total <= f_bgr + f_ldo:
        return f_bgr, f_ldo
    c = [-(1.0 + bias_first), -1.0]
    A_ub = [[1.0, 1.0]]
    b_ub = [system_total]
    bounds = [(f_bgr, None), (f_ldo, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        rem = system_total - (f_bgr + f_ldo)
        return f_bgr + 0.5 * rem, f_ldo + 0.5 * rem
    return float(res.x[0]), float(res.x[1])


def _split_additive_nway(
    system_total: float,
    block_names: List[str],
    floor: float,
    biases: Dict[str, float],
) -> Dict[str, float]:
    """Split ``system_total`` across N blocks under a SUM constraint (linprog)."""
    n = len(block_names)
    if n == 0:
        return {}
    if system_total <= n * floor:
        return {b: floor for b in block_names}

    weights = [1.0 + min(1.0, biases.get(b, 0.0)) for b in block_names]
    c = [0.0] * n + [1.0]
    A_ub = []
    for i in range(n):
        row = [0.0] * (n + 1)
        row[i] = 1.0
        row[n] = -weights[i]
        A_ub.append(row)
    b_ub = [0.0] * n
    A_eq = [[1.0] * n + [0.0]]
    b_eq = [system_total]
    bounds = [(floor, None)] * n + [(0.0, None)]
    res = linprog(
        c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
        method="highs",
    )
    if not res.success:
        rem = system_total - n * floor
        return {b: floor + rem / n for b in block_names}
    return {b: float(res.x[i]) for i, b in enumerate(block_names)}


def _allocate_generic(
    benchmark: str,
    system_specs: Dict[str, Any],
    blocks: Dict[str, Dict[str, Any]],
    block_reports: Optional[Dict[str, Dict[str, Any]]],
) -> Dict[str, Dict[str, Any]]:
    """Neuro-symbolic spec allocation for sar / ctdsm / pll / bgr_ldo_sar / multirail (every benchmark with an ``_OWNERSHIP`` table)."""
    table = _OWNERSHIP[benchmark]
    pavg_floor = _PAVG_FLOORS.get(benchmark, 0.0)

    per_block: Dict[str, Dict[str, Any]] = {b: {} for b in blocks}
    all_specs: Dict[str, Dict[str, Any]] = {}

    for sys_key, (kind, payload) in table.items():
        if sys_key not in system_specs:
            continue
        sys_val = _system_target(system_specs, sys_key)

        if kind == "single":
            block, metric, direction = payload
            if block in per_block:
                per_block[block][metric] = {
                    "target": sys_val, "dir": direction,
                    "sys_key": sys_key, "kind": kind,
                }
            all_specs[metric] = {"target": sys_val, "dir": direction}

        elif kind == "additive":
            owners, metric, direction = payload
            owners = [b for b in owners if b in per_block]
            biases = {
                b: _shortfall_bias(b, metric, block_reports) for b in owners
            }
            opts = _ADDITIVE_OPTS.get(benchmark, {}).get(sys_key, {})
            floor = float(opts.get("floor", pavg_floor))
            dominant = opts.get("dominant")
            if dominant in owners and len(owners) == 2:
                other = next(b for b in owners if b != dominant)
                t_dom, t_oth = _split_additive_linprog(
                    sys_val, (floor, floor),
                    bias_first=1.0 + biases.get(dominant, 0.0),
                )
                split = {dominant: t_dom, other: t_oth}
            else:
                split = _split_additive_nway(sys_val, owners, floor, biases)
            for b, tgt in split.items():
                per_block[b][metric] = {
                    "target": tgt, "dir": direction,
                    "sys_key": sys_key, "kind": kind,
                }
            all_specs[metric] = {"target": sys_val, "dir": direction}

        elif kind == "each":
            owners, metric, direction = payload
            for b in owners:
                if b not in per_block:
                    continue
                m = metric[b] if isinstance(metric, dict) else metric
                per_block[b][m] = {
                    "target": sys_val, "dir": direction,
                    "sys_key": sys_key, "kind": kind,
                }
            m_all = (next(iter(metric.values()))
                     if isinstance(metric, dict) else metric)
            all_specs[m_all] = {"target": sys_val, "dir": direction}

        elif kind == "loop":
            all_specs[sys_key] = {"target": sys_val, "dir": "loop"}

    out: Dict[str, Dict[str, Any]] = dict(per_block)
    out["__all__"] = all_specs
    return out


def _allocate_bgr_ldo(
    system_specs: Dict[str, Any],
    blocks: Dict[str, Dict[str, Any]],
    block_reports: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Neuro-symbolic spec allocation for BGR+LDO (structure + linprog numbers)."""
    line_sys = _system_target(system_specs, "line_reg_mV_max")
    load_sys = _system_target(system_specs, "load_reg_mV_max")
    psrr_sys = _system_target(system_specs, "psrr_1kHz_dB_min")
    tsu_sys = _system_target(system_specs, "tstartup_ms_max")

    bgr_bias = _shortfall_bias("bandgap", "line_reg_mV", block_reports)
    tsu_bias = _shortfall_bias("bandgap", "tstartup_ms", block_reports)

    bgr_line, ldo_line = _split_additive_linprog(
        line_sys,
        (_BGR_LDO_FLOORS["line_reg_mV"], _BGR_LDO_FLOORS["line_reg_mV"]),
        bias_first=1.0 + bgr_bias,
    )

    bgr_tsu, ldo_tsu = _split_additive_linprog(
        tsu_sys,
        (_BGR_LDO_FLOORS["tstartup_ms"], _BGR_LDO_FLOORS["tstartup_ms"]),
        bias_first=1.0 + tsu_bias,
    )

    bandgap: Dict[str, Dict[str, Any]] = {
        "line_reg_mV": {"target": bgr_line, "dir": "min",
                        "sys_key": "line_reg_mV_max", "kind": "additive"},
        "psrr_1kHz_dB": {"target": psrr_sys, "dir": "max",
                         "sys_key": "psrr_1kHz_dB_min", "kind": "single"},
        "tstartup_ms": {"target": bgr_tsu, "dir": "min",
                        "sys_key": "tstartup_ms_max", "kind": "additive"},
    }
    ldo: Dict[str, Dict[str, Any]] = {
        "load_reg_mV": {"target": load_sys, "dir": "min",
                        "sys_key": "load_reg_mV_max", "kind": "single"},
        "line_reg_mV": {"target": ldo_line, "dir": "min",
                        "sys_key": "line_reg_mV_max", "kind": "additive"},
        "psrr_1kHz_dB": {"target": psrr_sys, "dir": "max",
                         "sys_key": "psrr_1kHz_dB_min", "kind": "single"},
        "tstartup_ms": {"target": ldo_tsu, "dir": "min",
                        "sys_key": "tstartup_ms_max", "kind": "additive"},
    }

    all_specs: Dict[str, Dict[str, Any]] = {
        "line_reg_mV": {"target": line_sys, "dir": "min"},
        "load_reg_mV": {"target": load_sys, "dir": "min"},
        "psrr_1kHz_dB": {"target": psrr_sys, "dir": "max"},
        "tstartup_ms": {"target": tsu_sys, "dir": "min"},
    }

    return {"bandgap": bandgap, "ldo": ldo, "__all__": all_specs}


_BLOCKS_SIGNATURE: Dict[frozenset, str] = {
    frozenset({"bandgap", "ldo"}): "bgr_ldo",
    frozenset({"refgen", "cdac", "comparator"}): "sar",
    frozenset({"gm", "integrator", "quantizer", "dac"}): "ctdsm",
    frozenset({"pfd", "cp", "vco", "divider", "loop_filter"}): "pll",
    frozenset({"bandgap", "ldo", "refgen", "cdac", "comparator"}): "bgr_ldo_sar",
    frozenset({"bandgap", "bias", "rail_a", "rail_d"}): "multirail",
    frozenset({"lna", "pga1", "pga2", "filt", "comp"}): "afe_chain",
    frozenset({"reference", "channel_a", "channel_b", "channel_c"}): "refdac_big",
}


def _detect_benchmark(blocks: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """Identify the benchmark from its block-name set (see _BLOCKS_SIGNATURE)."""
    return _BLOCKS_SIGNATURE.get(frozenset(blocks.keys()))


def allocate_fn(
    system_specs: Dict[str, Any],
    blocks: Dict[str, Dict[str, Any]],
    block_reports: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Neuro-symbolic spec allocation — dispatch by benchmark (block-name set)."""
    benchmark = _detect_benchmark(blocks)
    if benchmark == "bgr_ldo":
        alloc = _allocate_bgr_ldo(system_specs, blocks, block_reports)
    elif benchmark in _OWNERSHIP:
        alloc = _allocate_generic(benchmark, system_specs, blocks, block_reports)
    else:
        raise ValueError(
            f"allocate_fn: unrecognized block set {sorted(blocks)!r}; "
            f"no allocator wired for it"
        )
    return _apply_calibration(alloc, block_reports)


def _apply_calibration(
    allocation: Dict[str, Dict[str, Any]],
    block_reports: Optional[Dict[str, Dict[str, Any]]],
) -> Dict[str, Dict[str, Any]]:
    """Transfer-bias calibration of the allocated sub-spec targets."""
    if not CALIBRATION_ENABLED or not block_reports:
        return allocation
    for block, rep in block_reports.items():
        offs = (rep or {}).get("calibration_offsets") or {}
        tgts = allocation.get(block)
        if not offs or not tgts:
            continue
        for metric, off in offs.items():
            if metric not in tgts:
                continue
            try:
                off = float(off)
            except (TypeError, ValueError):
                continue
            entry = tgts[metric]
            t = float(entry["target"])
            if not math.isfinite(off) or t == 0.0:
                continue
            shared = entry.get("kind", "additive") in ("additive", "each")
            if shared and abs(off) > abs(t):
                continue
            direction = entry.get("dir", "min")
            if direction == "min" and off > 0.0:
                new_t = max(t - off, 0.1 * abs(t))
            elif direction == "max" and off < 0.0:
                new_t = t - off
            else:
                continue
            tgts[metric] = {
                **entry,
                "target": new_t,
                "calibrated_from": t,
                "calibration_offset": off,
            }
    return allocation


PROPOSAL_SOURCES: List[Dict[str, Any]] = []

LLM_TRANSCRIPT: List[Dict[str, Any]] = []

BLACKBOARD: Dict[str, Any] = {}

SPEC_TARGET: str = "hard"

RAG_ENABLED: bool = True

CRITIC_ENABLED: bool = True

CALIBRATION_ENABLED: bool = True

INTERFACE_INJECTION_ENABLED: bool = True

EVIDENCE_ENABLED: bool = True

SENSITIVITY_ENABLED: bool = True
_RAG_TOP_K = 2
_RAG_CHUNK_CHARS = 1200
