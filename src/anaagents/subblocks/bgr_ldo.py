"""Block-alone (sub-circuit-extracted) testbenches for the BGR+LDO benchmark."""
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
    / "bgr_ldo_cascade"
    / "blocks"
)
_BANDGAP_TB = _BLOCKS_DIR / "bandgap_tt.cir"
_LDO_TB = _BLOCKS_DIR / "ldo_tt.cir"

_NGSPICE = "ngspice"
_TIMEOUT_SEC = 180


BANDGAP_DEFAULTS: Dict[str, float] = {
    "W_MP_CORE": 5.0,
    "L_MP_CORE": 2.0,
    "W_MN_CORE": 5.0,
    "L_MN_CORE": 1.0,
    "W_MP_SU": 5.0,
    "L_MP_SU": 2.0,
    "L_MN_SU": 7.0,
    "L_R1": 7.8,
    "L_R2": 7.8,
    "M_MP_CORE": 4.0,
    "M_MN_CORE": 8.0,
    "W_MN_SU": 1.0,
    "M_MP_SU": 2.0,
}

LDO_DEFAULTS: Dict[str, float] = {
    "W_M1": 13.0,
    "L_M1": 2.0,
    "W_M3": 80.0,
    "L_M3": 0.5,
    "W_M5": 14.27,
    "L_M5": 1.22,
    "W_pass": 63.65,
    "L_pass": 0.5,
    "M_pass": 142.0,
    "Vb": 1.37,
    "RFB": 476.0,
    "CFB": 0.83e-12,
    "CL": 477e-12,
}

_BANDGAP_PARAMS = list(BANDGAP_DEFAULTS.keys())
_LDO_PARAMS = list(LDO_DEFAULTS.keys())


def _format_value(v: float) -> str:
    """Render a param value for a ``.param`` line."""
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

    work = Path(tempfile.mkdtemp(prefix="anaagents_subblock_"))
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
    for out_idx, col in enumerate(range(1, len(toks), 2)):
        try:
            v = float(toks[col])
        except (ValueError, IndexError):
            v = None
        out[f"col{col}"] = v
    return out


def _psrr_lin_to_db(psrr_lin: Optional[float]) -> float:
    """Convert a linear |Vout/Vsupply| ratio to POSITIVE PSRR dB."""
    if psrr_lin is None or not math.isfinite(psrr_lin) or psrr_lin <= 0:
        return float("nan")
    psrr_lin = max(psrr_lin, 1e-12)
    return -20.0 * math.log10(psrr_lin)


def eval_bandgap(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate the bandgap reference alone (LDO load idealized as high-Z)."""
    merged = dict(BANDGAP_DEFAULTS)
    if params:
        merged.update({k: float(v) for k, v in params.items()})
    raw = _patch_and_run(_BANDGAP_TB, merged, _BANDGAP_PARAMS)
    vref = raw.get("col1")
    line_reg = raw.get("col3")
    psrr_lin = raw.get("col5")
    tstartup = raw.get("col7")
    return {
        "vref_V": float(vref) if vref is not None else float("nan"),
        "line_reg_mV": (
            abs(float(line_reg)) * 1e3 if line_reg is not None else float("nan")
        ),
        "psrr_1kHz_dB": _psrr_lin_to_db(psrr_lin),
        "tstartup_ms": (
            float(tstartup) * 1e3 if tstartup is not None else float("nan")
        ),
    }


_LDO_IFACE_PARAMS = ("Vref_ideal", "IL_min", "IL_max")


def eval_ldo(params: Optional[Dict[str, float]] = None,
             iface: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate the LDO alone (bandgap reference idealized as an ideal 1.08 V DC source)."""
    merged = dict(LDO_DEFAULTS)
    if params:
        merged.update({k: float(v) for k, v in params.items()})
    known = list(_LDO_PARAMS)
    if iface:
        for k in _LDO_IFACE_PARAMS:
            v = iface.get(k)
            if v is None:
                continue
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            if v == v and v not in (float("inf"), float("-inf")):
                merged[k] = v
                if k not in known:
                    known.append(k)
    raw = _patch_and_run(_LDO_TB, merged, known)
    line_reg = raw.get("col1")
    load_reg = raw.get("col3")
    psrr_lin = raw.get("col5")
    tstartup = raw.get("col7")
    vreg = raw.get("col9")
    return {
        "line_reg_mV": (
            abs(float(line_reg)) * 1e3 if line_reg is not None else float("nan")
        ),
        "load_reg_mV": (
            abs(float(load_reg)) * 1e3 if load_reg is not None else float("nan")
        ),
        "psrr_1kHz_dB": _psrr_lin_to_db(psrr_lin),
        "tstartup_ms": (
            float(tstartup) * 1e3 if tstartup is not None else float("nan")
        ),
        "vreg_V": float(vreg) if vreg is not None else float("nan"),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    t0 = time.perf_counter()
    bg = eval_bandgap()
    t1 = time.perf_counter()
    ld = eval_ldo()
    t2 = time.perf_counter()
    print(f"eval_bandgap() = {bg}   [{t1 - t0:.2f} s]")
    print(f"eval_ldo()     = {ld}   [{t2 - t1:.2f} s]")
