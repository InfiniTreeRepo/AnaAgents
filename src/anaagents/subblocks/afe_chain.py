"""Block-alone (sub-circuit-extracted) testbenches for the N=5 AFE signal chain."""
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
    _REPO / "layout-aware" / "eval_engines" / "ngspice" / "ngspice_inputs"
    / "netlist" / "afe_chain" / "blocks"
)
_LNA_TB = _BLOCKS_DIR / "lna_tt.cir"
_PGA1_TB = _BLOCKS_DIR / "pga1_tt.cir"
_PGA2_TB = _BLOCKS_DIR / "pga2_tt.cir"
_FILT_TB = _BLOCKS_DIR / "filt_tt.cir"
_COMP_TB = _BLOCKS_DIR / "comp_tt.cir"

_NGSPICE = "ngspice"
_TIMEOUT_SEC = 180

LNA_DEFAULTS: Dict[str, float] = {
    "wp_lna": 8.0, "lp_lna": 0.15, "wn_lna": 4.0, "ln_lna": 0.15,
    "mp_lna": 2.0, "mn_lna": 2.0, "rf_lna": 100e6, "cc_lna": 20e-12,
}
PGA1_DEFAULTS: Dict[str, float] = {
    "wp_pga1": 6.0, "lp_pga1": 0.15, "wn_pga1": 3.0, "ln_pga1": 0.15,
    "mp_pga1": 1.0, "mn_pga1": 1.0, "rf_pga1": 100e6, "cc_pga1": 20e-12,
}
PGA2_DEFAULTS: Dict[str, float] = {
    "wp_pga2": 6.0, "lp_pga2": 0.15, "wn_pga2": 3.0, "ln_pga2": 0.15,
    "mp_pga2": 1.0, "mn_pga2": 1.0, "rf_pga2": 100e6, "cc_pga2": 20e-12,
}
FILT_DEFAULTS: Dict[str, float] = {
    "wp_filt": 6.0, "lp_filt": 0.15, "wn_filt": 3.0, "ln_filt": 0.15,
    "mp_filt": 1.0, "mn_filt": 1.0, "rf_filt": 100e6, "cc_filt": 20e-12,
    "rlpf": 100e3, "clpf": 20e-12,
}
COMP_DEFAULTS: Dict[str, float] = {
    "wp_load_c": 4.0, "wn_diff_c": 8.0, "wn_tail_c": 4.0, "l_diff_c": 0.15,
    "l_load_c": 0.15, "m_diff_c": 4.0, "rf_comp": 100e6, "cc_comp": 2e-12,
}

_LNA_PARAMS = list(LNA_DEFAULTS.keys())
_PGA1_PARAMS = list(PGA1_DEFAULTS.keys())
_PGA2_PARAMS = list(PGA2_DEFAULTS.keys())
_FILT_PARAMS = list(FILT_DEFAULTS.keys())
_COMP_PARAMS = list(COMP_DEFAULTS.keys())


def _format_value(v: float) -> str:
    """Render a param value for a ``.param`` line (ngspice reads sci notation)."""
    return repr(float(v))


def _patch_and_run(
    template_path: Path,
    params: Dict[str, float],
    known_params: List[str],
) -> Dict[str, Optional[float]]:
    """Copy the block testbench, patch its ``.param`` lines with ``params``, redirect ``wrdata meas.csv`` into a temp dir, run ngspice, parse the row."""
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

    work = Path(tempfile.mkdtemp(prefix="anaagents_subblock_afe_"))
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
    """Parse the first data row (idx,val pairs) -> odd columns col1, col3, ..."""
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


def _merged(defaults: Dict[str, float],
            params: Optional[Dict[str, float]]) -> Dict[str, float]:
    merged = dict(defaults)
    if params:
        merged.update({k: float(v) for k, v in params.items()})
    return merged


def eval_lna(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate the LNA alone (downstream idealized)."""
    raw = _patch_and_run(_LNA_TB, _merged(LNA_DEFAULTS, params), _LNA_PARAMS)
    return {
        "gain_dB": _f(raw.get("col1")),
        "bw_kHz": _f(raw.get("col3")),
        "noise_uV": _f(raw.get("col5")),
        "pavg_uW": _f(raw.get("col7")),
    }


def eval_pga1(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate PGA1 alone."""
    raw = _patch_and_run(_PGA1_TB, _merged(PGA1_DEFAULTS, params), _PGA1_PARAMS)
    return {
        "gain_dB": _f(raw.get("col1")),
        "bw_kHz": _f(raw.get("col3")),
        "pavg_uW": _f(raw.get("col5")),
    }


def eval_pga2(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate PGA2 alone."""
    raw = _patch_and_run(_PGA2_TB, _merged(PGA2_DEFAULTS, params), _PGA2_PARAMS)
    return {
        "gain_dB": _f(raw.get("col1")),
        "bw_kHz": _f(raw.get("col3")),
        "swing_V": _f(raw.get("col5")),
        "pavg_uW": _f(raw.get("col7")),
    }


def eval_filt(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate the FILTER alone."""
    raw = _patch_and_run(_FILT_TB, _merged(FILT_DEFAULTS, params), _FILT_PARAMS)
    return {
        "gain_dB": _f(raw.get("col1")),
        "bw_kHz": _f(raw.get("col3")),
        "atten_dB": _f(raw.get("col5")),
        "pavg_uW": _f(raw.get("col7")),
    }


def eval_comp(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate the comparator/slicer alone."""
    raw = _patch_and_run(_COMP_TB, _merged(COMP_DEFAULTS, params), _COMP_PARAMS)
    return {
        "t_decision_ns": _f(raw.get("col1")),
        "vmargin_V": _f(raw.get("col3")),
        "pavg_uW": _f(raw.get("col5")),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    for name, fn in [("lna", eval_lna), ("pga1", eval_pga1),
                     ("pga2", eval_pga2), ("filt", eval_filt),
                     ("comp", eval_comp)]:
        t0 = time.perf_counter()
        r = fn()
        print(f"eval_{name}() = {r}   [{time.perf_counter() - t0:.2f} s]")
