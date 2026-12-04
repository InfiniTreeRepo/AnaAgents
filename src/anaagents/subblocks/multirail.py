"""Block-alone (sub-circuit-extracted) testbenches for the N=4 multirail benchmark."""
from __future__ import annotations

import copy
import logging
import math
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

log = logging.getLogger(__name__)


_REPO = Path(__file__).resolve().parents[3]
_BLOCKS_DIR = (
    _REPO
    / "layout-aware"
    / "eval_engines"
    / "ngspice"
    / "ngspice_inputs"
    / "netlist"
    / "multirail"
    / "blocks"
)
_BANDGAP_TB = _BLOCKS_DIR / "bandgap_tt.cir"
_BIAS_TB = _BLOCKS_DIR / "bias_tt.cir"
_RAIL_A_TB = _BLOCKS_DIR / "rail_a_tt.cir"
_RAIL_D_TB = _BLOCKS_DIR / "rail_d_tt.cir"

_NGSPICE = "ngspice"
_TIMEOUT_SEC = 180


BANDGAP_MR_DEFAULTS: Dict[str, float] = {
    "W_BGP": 4.0,
    "L_BGP": 1.0,
    "M_BGP": 2.0,
    "N_Q2": 8.0,
    "L_RA": 130.0,
    "L_RB": 130.0,
    "L_RPTAT": 16.3,
    "M_AMP_IN": 8.0,
    "M_AMP_TAIL": 16.0,
    "M_AMP_OUT": 8.0,
    "M_CBG": 8.0,
}

BIAS_DEFAULTS: Dict[str, float] = {
    "W_MPB": 1.0,
    "L_MPB": 1.0,
    "W_MNB": 1.0,
    "L_MNB": 0.5,
    "L_RBIAS": 14.0,
    "W_MSRC": 2.0,
    "L_MSRC": 1.0,
    "L_RL_TOP": 39.0,
    "L_RL_MID": 13.0,
    "L_RL_BOT": 52.0,
    "M_IBP_A": 2.0,
    "M_IBP_D": 2.0,
}

RAIL_A_DEFAULTS: Dict[str, float] = {
    "M_EA_A": 8.0,
    "M_MIR_A": 4.0,
    "W_PASS_A": 8.0,
    "L_PASS_A": 0.5,
    "M_PASS_A": 32.0,
    "M_CC_A": 8.0,
    "L_RFB1_A": 34.0,
    "L_RFB2_A": 34.0,
    "CL_A": 200e-12,
}

RAIL_D_DEFAULTS: Dict[str, float] = {
    "M_EA_D": 8.0,
    "M_MIR_D": 4.0,
    "W_PASS_D": 8.0,
    "L_PASS_D": 0.5,
    "M_PASS_D": 32.0,
    "M_CC_D": 8.0,
    "L_RFB1_D": 34.0,
    "L_RFB2_D": 34.0,
    "CL_D": 200e-12,
}

_BANDGAP_PARAMS = list(BANDGAP_MR_DEFAULTS.keys())
_BIAS_PARAMS = list(BIAS_DEFAULTS.keys())
_RAIL_A_PARAMS = list(RAIL_A_DEFAULTS.keys())
_RAIL_D_PARAMS = list(RAIL_D_DEFAULTS.keys())


def _format_value(v: float) -> str:
    """Render a param value for a ``.param`` line (repr handles farads fine)."""
    return repr(float(v))


def _patch_and_run(
    template_path: Path,
    params: Dict[str, float],
    known_params: List[str],
) -> Dict[str, Optional[float]]:
    """Copy the block testbench template, patch its ``.param`` lines with ``params``, redirect ``wrdata meas.csv`` into a temp dir, run ngspice, and parse the single meas.csv row."""
    if not template_path.exists():
        raise FileNotFoundError(f"block testbench not found: {template_path}")

    unknown = set(params) - set(known_params)
    if unknown:
        log.warning(
            "eval: ignoring params not in %s testbench: %s",
            template_path.name, sorted(unknown),
        )

    lines = template_path.read_text().splitlines(keepends=True)
    patched = copy.deepcopy(lines)
    for i, line in enumerate(patched):
        if ".param" not in line:
            continue
        for key, value in params.items():
            if key not in known_params:
                continue
            regex = re.compile(r"\b%s=(\S+)" % re.escape(key))
            m = regex.search(patched[i])
            if m:
                patched[i] = patched[i].replace(
                    m.group(0), f"{key}={_format_value(value)}"
                )

    work = Path(tempfile.mkdtemp(prefix="anaagents_subblock_mr_"))
    try:
        meas_path = work / "meas.csv"
        deck_text = "".join(patched).replace(
            "wrdata meas.csv", f"wrdata {meas_path}"
        )
        deck_path = work / template_path.name
        deck_path.write_text(deck_text)

        proc = subprocess.run(
            [_NGSPICE, "-b", str(deck_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=_TIMEOUT_SEC,
        )
        if proc.returncode != 0:
            log.warning(
                "ngspice returned %d on %s", proc.returncode, template_path.name
            )
        return _parse_meas(meas_path)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _parse_meas(meas_path: Path) -> Dict[str, Optional[float]]:
    """Parse the first data row of a block meas.csv (idx/val column pairs)."""
    out: Dict[str, Optional[float]] = {}
    if not meas_path.exists():
        return out
    try:
        with meas_path.open() as fh:
            first = fh.readline().strip()
    except OSError:
        return out
    if not first:
        return out
    toks = first.split()
    for col in range(1, len(toks), 2):
        try:
            v = float(toks[col])
        except (ValueError, IndexError):
            v = None
        out[f"col{col}"] = v
    return out


def _f(v: Optional[float]) -> float:
    return float(v) if v is not None and math.isfinite(v) else float("nan")


def _psrr_lin_to_db(psrr_lin: Optional[float]) -> float:
    """Linear |Vout/Vsupply| ratio -> POSITIVE PSRR dB (higher = better)."""
    if psrr_lin is None or not math.isfinite(psrr_lin) or psrr_lin <= 0:
        return float("nan")
    psrr_lin = max(psrr_lin, 1e-12)
    return -20.0 * math.log10(psrr_lin)


def eval_bandgap_mr(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate the multirail bandgap alone (bias sink + load idealized)."""
    merged = dict(BANDGAP_MR_DEFAULTS)
    if params:
        merged.update({k: float(v) for k, v in params.items()})
    raw = _patch_and_run(_BANDGAP_TB, merged, _BANDGAP_PARAMS)
    return {
        "vbg_dev_mV": _f(raw.get("col1")) * 1e3,
        "pavg_mW": _f(raw.get("col3")) * 1e3,
        "tstartup_ms": _f(raw.get("col5")) * 1e3,
        "vbg_V": _f(raw.get("col7")),
    }


def eval_bias(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate the bias block (master + dist) alone (vbg + loads idealized)."""
    merged = dict(BIAS_DEFAULTS)
    if params:
        merged.update({k: float(v) for k, v in params.items()})
    raw = _patch_and_run(_BIAS_TB, merged, _BIAS_PARAMS)
    return {
        "vb_a_V": _f(raw.get("col1")),
        "vb_d_V": _f(raw.get("col3")),
        "pavg_mW": _f(raw.get("col5")) * 1e3,
    }


def _eval_rail(
    tb: Path,
    defaults: Dict[str, float],
    known: List[str],
    suffix: str,
    params: Optional[Dict[str, float]],
) -> Dict[str, float]:
    merged = dict(defaults)
    if params:
        merged.update({k: float(v) for k, v in params.items()})
    raw = _patch_and_run(tb, merged, known)
    return {
        f"vout_{suffix}_err_mV": _f(raw.get("col1")) * 1e3,
        f"load_reg_{suffix}_mV": _f(raw.get("col3")) * 1e3,
        f"psrr_{suffix}_1kHz_dB": _psrr_lin_to_db(raw.get("col5")),
        "tstartup_ms": _f(raw.get("col7")) * 1e3,
        "pavg_mW": _f(raw.get("col9")) * 1e3,
    }


def eval_rail_a(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate the rail-A (avdd 1.5 V) regulator alone (vref + bias ideal)."""
    return _eval_rail(_RAIL_A_TB, RAIL_A_DEFAULTS, _RAIL_A_PARAMS, "a", params)


def eval_rail_d(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate the rail-D (dvdd 1.2 V) regulator alone (vref + bias ideal)."""
    return _eval_rail(_RAIL_D_TB, RAIL_D_DEFAULTS, _RAIL_D_PARAMS, "d", params)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    t0 = time.perf_counter()
    bg = eval_bandgap_mr()
    t1 = time.perf_counter()
    bi = eval_bias()
    t2 = time.perf_counter()
    ra = eval_rail_a()
    t3 = time.perf_counter()
    rd = eval_rail_d()
    t4 = time.perf_counter()
    print(f"eval_bandgap_mr() = {bg}   [{t1 - t0:.2f} s]")
    print(f"eval_bias()       = {bi}   [{t2 - t1:.2f} s]")
    print(f"eval_rail_a()     = {ra}   [{t3 - t2:.2f} s]")
    print(f"eval_rail_d()     = {rd}   [{t4 - t3:.2f} s]")
