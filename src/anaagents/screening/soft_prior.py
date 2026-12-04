"""Convert a block agent's bound proposal into a SCBO soft prior."""
from __future__ import annotations

from typing import Set


def _is_int(param: str) -> bool:
    """Integer device-multiplicity params (linear)."""
    return param.startswith(("M_", "mp_", "mn_", "m_diff"))


def _is_log(param: str) -> bool:
    """True for log-scaled params: lengths, caps, resistors."""
    if _is_int(param) or param == "Vb":
        return False
    if param == "RFB" or param.startswith(("r_", "lf_r", "R", "rf_", "rlpf")):
        return True
    if param in ("CFB", "CL") or param.startswith(("c_", "lf_c", "C", "cc_", "clpf")):
        return True
    if param.startswith(("W_", "L_", "w_", "l_", "wp", "wn", "lp_", "ln_")):
        return True
    return False


def log_params_for(param_names) -> Set[str]:
    """Subset of names that are log-scaled (lengths, caps, resistors)."""
    return {p for p in param_names if _is_log(p)}


def int_params_for(param_names) -> Set[str]:
    """Subset of names that are integer multiplicities (M_*)."""
    return {p for p in param_names if _is_int(p)}
