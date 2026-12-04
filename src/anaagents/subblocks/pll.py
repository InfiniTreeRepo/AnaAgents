"""Block-alone (sub-circuit-extracted) testbenches for the N=5 charge-pump PLL."""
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
_PLL_DIR = (
    _REPO
    / "layout-aware"
    / "eval_engines"
    / "ngspice"
    / "ngspice_inputs"
    / "netlist"
    / "pll5block"
)
_PFD_TB = _PLL_DIR / "pll5block_pfd_tt.cir"
_CP_TB = _PLL_DIR / "pll5block_cp_tt.cir"
_VCO_TB = _PLL_DIR / "blocks" / "pll5block_vco_tt.cir"
_DIVIDER_TB = _PLL_DIR / "pll5block_fd_tt.cir"
_LOOPFILTER_TB = _PLL_DIR / "blocks" / "pll5block_loopfilter_tt.cir"

_NGSPICE = "ngspice"
_TIMEOUT_SEC = 180


PFD_DEFAULTS: Dict[str, float] = {
    "w_pfd_n": 1.8,
    "w_pfd_out": 0.96,
}

CP_DEFAULTS: Dict[str, float] = {
    "w_cp_mirr": 5.4,
    "w_cp_sw": 0.42,
    "w_cp_bias": 5.4,
}

VCO_DEFAULTS: Dict[str, float] = {
    "w_vco_inv": 0.42,
    "w_vco_out": 2.4,
    "w_vco_starve": 0.84,
}

DIVIDER_DEFAULTS: Dict[str, float] = {
    "w_fd_p": 0.72,
    "w_fd_n": 0.36,
}

LOOPFILTER_DEFAULTS: Dict[str, float] = {
    "lf_r1": 490.0,
    "lf_c1": 355.0e-15,
    "lf_c2": 350.0e-15,
}

_PFD_PARAMS = list(PFD_DEFAULTS.keys())
_CP_PARAMS = list(CP_DEFAULTS.keys())
_VCO_PARAMS = list(VCO_DEFAULTS.keys())
_DIVIDER_PARAMS = list(DIVIDER_DEFAULTS.keys())
_LOOPFILTER_PARAMS = list(LOOPFILTER_DEFAULTS.keys())


def _format_value(v: float) -> str:
    """Render a param value for a ``.param`` line (scientific notation OK)."""
    return repr(float(v))


def _patch_and_run(
    template_path: Path,
    params: Dict[str, float],
    known_params: List[str],
) -> Dict[str, Optional[float]]:
    """Copy the block testbench, patch its ``.param`` lines, redirect ``wrdata meas.csv`` into a temp dir, run ngspice, and parse the meas.csv row."""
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

    work = Path(tempfile.mkdtemp(prefix="anaagents_subblock_pll_"))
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
    """Parse the first data row of a block meas.csv."""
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


def _period_to_freq(period_s: Optional[float], n_periods: float) -> float:
    """Convert an N-period span [s] to a frequency [Hz]; NaN on bad input."""
    p = _f(period_s)
    if not math.isfinite(p) or p <= 0:
        return float("nan")
    return n_periods / p


def eval_pfd(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate the PLL phase-frequency detector alone (ideal clks + cap load)."""
    merged = dict(PFD_DEFAULTS)
    if params:
        merged.update({k: float(v) for k, v in params.items()})
    raw = _patch_and_run(_PFD_TB, merged, _PFD_PARAMS)
    up = _f(raw.get("col1"))
    dn = _f(raw.get("col3"))
    pd_gain = up - dn if math.isfinite(up) and math.isfinite(dn) else float("nan")
    return {
        "pd_gain_V": pd_gain,
        "up_avg_V": up,
        "dn_avg_V": dn,
    }


def eval_cp(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate the PLL charge pump alone (ideal equal up/down pulses, ideal 0.9 V output-node sink)."""
    merged = dict(CP_DEFAULTS)
    if params:
        merged.update({k: float(v) for k, v in params.items()})
    raw = _patch_and_run(_CP_TB, merged, _CP_PARAMS)
    return {
        "i_mismatch_A": _f(raw.get("col1")),
        "i_peak_A": _f(raw.get("col3")),
    }


def eval_vco(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate the PLL current-starved ring VCO alone (ideal control PWL + cap)."""
    merged = dict(VCO_DEFAULTS)
    if params:
        merged.update({k: float(v) for k, v in params.items()})
    raw = _patch_and_run(_VCO_TB, merged, _VCO_PARAMS)
    per_lo = raw.get("col1")
    per_hi = raw.get("col3")
    f_lo = _period_to_freq(per_lo, 5.0)
    f_hi = _period_to_freq(per_hi, 5.0)
    kvco = (
        (f_hi - f_lo) / 0.2
        if math.isfinite(f_lo) and math.isfinite(f_hi)
        else float("nan")
    )
    return {
        "f_lo_Hz": f_lo,
        "f_hi_Hz": f_hi,
        "kvco_HzpV": kvco,
        "vco_amp_V": _f(raw.get("col5")),
    }


def eval_divider(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate one PLL TSPC divide-by-2 stage alone (ideal 100 MHz clk + cap)."""
    merged = dict(DIVIDER_DEFAULTS)
    if params:
        merged.update({k: float(v) for k, v in params.items()})
    raw = _patch_and_run(_DIVIDER_TB, merged, _DIVIDER_PARAMS)
    t_in = _f(raw.get("col1"))
    t_out = _f(raw.get("col3"))
    ratio = (
        t_out / t_in
        if math.isfinite(t_in) and t_in > 0 and math.isfinite(t_out)
        else float("nan")
    )
    return {
        "divide_ratio": ratio,
        "t_in_s": t_in,
        "t_out_s": t_out,
    }


def eval_loopfilter(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Evaluate the passive 2nd-order RC loop filter alone."""
    merged = dict(LOOPFILTER_DEFAULTS)
    if params:
        merged.update({k: float(v) for k, v in params.items()})
    raw = _patch_and_run(_LOOPFILTER_TB, merged, _LOOPFILTER_PARAMS)
    r1 = merged["lf_r1"]
    c1 = merged["lf_c1"]
    c2 = merged["lf_c2"]
    if r1 > 0 and c1 > 0:
        fz = 1.0 / (2.0 * math.pi * r1 * c1)
    else:
        fz = float("nan")
    if r1 > 0 and c1 > 0 and c2 > 0:
        ceq = (c1 * c2) / (c1 + c2)
        fp = 1.0 / (2.0 * math.pi * r1 * ceq)
    else:
        fp = float("nan")
    return {
        "fz_Hz": fz,
        "fp_Hz": fp,
        "z_lo_ohm": _f(raw.get("col1")),
        "z_hi_ohm": _f(raw.get("col3")),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    t0 = time.perf_counter()
    pfd = eval_pfd()
    t1 = time.perf_counter()
    cp = eval_cp()
    t2 = time.perf_counter()
    vco = eval_vco()
    t3 = time.perf_counter()
    div = eval_divider()
    t4 = time.perf_counter()
    lf = eval_loopfilter()
    t5 = time.perf_counter()
    print(f"eval_pfd()        = {pfd}   [{t1 - t0:.2f} s]")
    print(f"eval_cp()         = {cp}    [{t2 - t1:.2f} s]")
    print(f"eval_vco()        = {vco}   [{t3 - t2:.2f} s]")
    print(f"eval_divider()    = {div}   [{t4 - t3:.2f} s]")
    print(f"eval_loopfilter() = {lf}    [{t5 - t4:.2f} s]")
