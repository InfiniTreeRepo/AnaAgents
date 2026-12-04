"""Block-alone (sub-circuit-extracted) testbenches for the N=3 SAR ADC benchmark."""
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
    / "sar3block"
    / "blocks"
)
_REFGEN_TB = _BLOCKS_DIR / "refgen_tt.cir"
_CDAC_TB = _BLOCKS_DIR / "cdac_tt.cir"
_COMPARATOR_TB = _BLOCKS_DIR / "comparator_tt.cir"

_NGSPICE = "ngspice"
_TIMEOUT_SEC = 180


REFGEN_DEFAULTS: Dict[str, float] = {
    "wp_ref_mirr": 8.0,
    "wn_ref_in": 4.0,
    "c_ref": 50e-15,
    "l_ref_p": 0.5,
    "l_ref_n": 0.5,
}

CDAC_DEFAULTS: Dict[str, float] = {
    "c_unit": 20e-15,
    "c_msb": 160e-15,
    "wn_sw": 2.0,
    "wp_sw": 4.0,
    "l_sw_n": 0.15,
    "l_sw_p": 0.15,
}

COMPARATOR_DEFAULTS: Dict[str, float] = {
    "wp_pre_pre": 2.0,
    "wn_pre_diff": 8.0,
    "wn_pre_tail": 4.0,
    "wp_pre_load": 4.0,
    "wn_latch": 0.42,
    "wp_pre_xc": 4.0,
    "l_pre_pre": 0.15,
    "l_pre_diff": 0.15,
    "l_pre_tail": 0.15,
    "l_pre_load": 0.15,
    "wn_pre_nlatch": 2.0,
    "wp_latch": 0.8,
    "l_latch": 0.15,
    "wp_buf1": 1.0,
    "wn_buf1": 0.5,
    "wp_buf2": 2.0,
    "wn_buf2": 1.0,
}

_REFGEN_PARAMS = list(REFGEN_DEFAULTS.keys())
_CDAC_PARAMS = list(CDAC_DEFAULTS.keys())
_COMPARATOR_PARAMS = list(COMPARATOR_DEFAULTS.keys())

_SAR_IFACE_PARAMS = ("vddh", "vref_ideal", "vresidue", "c_cmp_load", "vref_target",
                     "vin_dc", "r_ref_src", "c_ref_src",
                     "wp_pre_pre", "wn_pre_diff", "wn_pre_tail", "wp_pre_load",
                     "wp_pre_xc", "wn_pre_nlatch", "l_pre_pre", "l_pre_diff",
                     "l_pre_tail", "l_pre_load",
                     "wp_ref_mirr", "wn_ref_in", "l_ref_p", "l_ref_n", "c_ref")


def _with_iface(merged: Dict[str, float], known: List[str],
                iface: Optional[Dict[str, float]]):
    """Fold finite interface overrides into the patch set + known-param list."""
    if not iface:
        return merged, known
    known = list(known)
    for k in _SAR_IFACE_PARAMS:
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
    return merged, known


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

    work = Path(tempfile.mkdtemp(prefix="anaagents_subblock_sar_"))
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


def eval_refgen(params: Optional[Dict[str, float]] = None,
                iface: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate the SAR reference generator alone (downstream load idealized)."""
    merged = dict(REFGEN_DEFAULTS)
    if params:
        merged.update({k: float(v) for k, v in params.items()})
    merged, known = _with_iface(merged, _REFGEN_PARAMS, iface)
    raw = _patch_and_run(_REFGEN_TB, merged, known)
    vref_ss = _f(raw.get("col7"))
    target = 0.71
    if iface is not None and iface.get("vref_target") is not None:
        try:
            target = float(iface["vref_target"])
        except (TypeError, ValueError):
            target = 0.71
    vref_dev = abs(vref_ss - target) if vref_ss == vref_ss else _f(raw.get("col1"))
    return {
        "vref_dev_V": vref_dev,
        "pavg_W": _f(raw.get("col3")),
        "tsettle_s": _f(raw.get("col5")),
        "vref_ss_V": vref_ss,
    }


def eval_cdac(params: Optional[Dict[str, float]] = None,
              iface: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate the SAR capacitor DAC alone (reference and comparator idealized)."""
    merged = dict(CDAC_DEFAULTS)
    if params:
        merged.update({k: float(v) for k, v in params.items()})
    merged, known = _with_iface(merged, _CDAC_PARAMS, iface)
    raw = _patch_and_run(_CDAC_TB, merged, known)
    residue = _f(raw.get("col7"))
    vref_meas = _f(raw.get("col9"))
    vref_used = vref_meas
    if vref_used != vref_used:
        vref_used = 0.71
        if iface is not None and iface.get("vref_ideal") is not None:
            try:
                vref_used = float(iface["vref_ideal"])
            except (TypeError, ValueError):
                vref_used = 0.71
    dnl = abs(residue - 0.5 * vref_used) if residue == residue else _f(raw.get("col1"))
    return {
        "dnl_residue_V": dnl,
        "t_settle_s": _f(raw.get("col3")),
        "pavg_W": _f(raw.get("col5")),
        "residue_V": residue,
        "vref_used_V": vref_used,
    }


def eval_comparator(params: Optional[Dict[str, float]] = None,
                    iface: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate the SAR comparator (preamp + latch) alone (inputs idealized)."""
    merged = dict(COMPARATOR_DEFAULTS)
    if params:
        merged.update({k: float(v) for k, v in params.items()})
    merged, known = _with_iface(merged, _COMPARATOR_PARAMS, iface)
    raw = _patch_and_run(_COMPARATOR_TB, merged, known)
    return {
        "t_decision_s": _f(raw.get("col1")),
        "vmargin_V": _f(raw.get("col3")),
        "pavg_W": _f(raw.get("col5")),
        "cin_F": _f(raw.get("col7")),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    t0 = time.perf_counter()
    rg = eval_refgen()
    t1 = time.perf_counter()
    cd = eval_cdac()
    t2 = time.perf_counter()
    cp = eval_comparator()
    t3 = time.perf_counter()
    print(f"eval_refgen()     = {rg}   [{t1 - t0:.2f} s]")
    print(f"eval_cdac()       = {cd}   [{t2 - t1:.2f} s]")
    print(f"eval_comparator() = {cp}   [{t3 - t2:.2f} s]")
