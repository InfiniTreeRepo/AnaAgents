"""Block-alone (sub-circuit-extracted) testbenches for the N=4 CT delta-sigma modulator benchmark."""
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
    / "ctdsm"
    / "blocks"
)
_GM_TB = _BLOCKS_DIR / "gm_tt.cir"
_INTEGRATOR_TB = _BLOCKS_DIR / "integrator_tt.cir"
_QUANTIZER_TB = _BLOCKS_DIR / "quantizer_tt.cir"
_DAC_TB = _BLOCKS_DIR / "dac_tt.cir"

_NGSPICE = "ngspice"
_TIMEOUT_SEC = 180


GM_DEFAULTS: Dict[str, float] = {
    "wn_gm_in": 8.0,
    "l_gm_in": 0.5,
    "wp_gm_load": 8.0,
    "wn_gm_tail": 8.0,
}

INTEGRATOR_DEFAULTS: Dict[str, float] = {
    "wn_int_in": 8.0,
    "wp_int_load": 8.0,
    "r_int": 100.0e3,
    "c_int": 1.0e-12,
}

QUANTIZER_DEFAULTS: Dict[str, float] = {
    "wn_q_diff": 8.0,
    "wn_q_tail": 4.0,
    "wp_q_load": 4.0,
}

DAC_DEFAULTS: Dict[str, float] = {
    "wn_dac_unit": 4.0,
    "wn_dac_sw": 2.0,
}

_GM_PARAMS = list(GM_DEFAULTS.keys())
_INTEGRATOR_PARAMS = list(INTEGRATOR_DEFAULTS.keys())
_QUANTIZER_PARAMS = list(QUANTIZER_DEFAULTS.keys())
_DAC_PARAMS = list(DAC_DEFAULTS.keys())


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

    work = Path(tempfile.mkdtemp(prefix="anaagents_subblock_ctdsm_"))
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


def eval_gm(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate the CT-DSM Gm / input OTA alone (input step + idealized load)."""
    merged = dict(GM_DEFAULTS)
    if params:
        merged.update({k: float(v) for k, v in params.items()})
    raw = _patch_and_run(_GM_TB, merged, _GM_PARAMS)
    return {
        "gain_gm_VpV": _f(raw.get("col1")),
        "pavg_W": _f(raw.get("col3")),
    }


def eval_integrator(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate the CT-DSM active-RC integrator alone (Gm output idealized)."""
    merged = dict(INTEGRATOR_DEFAULTS)
    if params:
        merged.update({k: float(v) for k, v in params.items()})
    raw = _patch_and_run(_INTEGRATOR_TB, merged, _INTEGRATOR_PARAMS)
    return {
        "int_slope_VpS": _f(raw.get("col1")),
        "pavg_W": _f(raw.get("col3")),
    }


def eval_quantizer(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate the CT-DSM quantizer (dynamic comparator) alone (input idealized)."""
    merged = dict(QUANTIZER_DEFAULTS)
    if params:
        merged.update({k: float(v) for k, v in params.items()})
    raw = _patch_and_run(_QUANTIZER_TB, merged, _QUANTIZER_PARAMS)
    return {
        "t_dec_s": _f(raw.get("col1")),
        "vmargin_V": _f(raw.get("col3")),
        "pavg_W": _f(raw.get("col5")),
    }


def eval_dac(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate the CT-DSM feedback DAC unit cell alone (quantizer + node ideal)."""
    merged = dict(DAC_DEFAULTS)
    if params:
        merged.update({k: float(v) for k, v in params.items()})
    raw = _patch_and_run(_DAC_TB, merged, _DAC_PARAMS)
    return {
        "dac_step_V": _f(raw.get("col1")),
        "pavg_W": _f(raw.get("col3")),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    t0 = time.perf_counter()
    g = eval_gm()
    t1 = time.perf_counter()
    it = eval_integrator()
    t2 = time.perf_counter()
    q = eval_quantizer()
    t3 = time.perf_counter()
    d = eval_dac()
    t4 = time.perf_counter()
    print(f"eval_gm()         = {g}   [{t1 - t0:.2f} s]")
    print(f"eval_integrator() = {it}  [{t2 - t1:.2f} s]")
    print(f"eval_quantizer()  = {q}   [{t3 - t2:.2f} s]")
    print(f"eval_dac()        = {d}   [{t4 - t3:.2f} s]")
