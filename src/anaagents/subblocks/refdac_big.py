"""Block-alone testbenches for refdac_big: reference, shared cascode bias and three DAC channels."""
from __future__ import annotations

import logging
import math
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

log = logging.getLogger(__name__)


_REPO = Path(__file__).resolve().parents[3]
_NETLIST_DIR = (
    _REPO / "layout-aware" / "eval_engines" / "ngspice" / "ngspice_inputs"
    / "netlist"
)
_REF_TB = _NETLIST_DIR / "betaref" / "betaref_tt.cir"
_CHANNEL_TB = _NETLIST_DIR / "refdac_big" / "blocks" / "dac_channel_tt.cir"

_NGSPICE = "ngspice"
_TIMEOUT_SEC = 180


REF_DEFAULTS: Dict[str, float] = {
    "w_n1": 4.0,
    "w_n2": 16.0,
    "l_n": 4.0,
    "w_p": 8.0,
    "l_p": 4.0,
    "w_p3": 8.0,
    "r_s": 5.0e3,
    "w_out": 8.0,
    "l_out": 1.0,
    "c_out": 10.0e-12,
    "r_start": 10.0e6,
}

CHANNEL_DEFAULTS: Dict[str, float] = {
    "w_cs": 5.0,
    "l_cs": 1.0,
    "w_cas": 5.0,
    "l_cas": 0.5,
    "w_sw": 10.0,
    "l_sw": 0.15,
    "w_bias": 5.0,
    "r_ref": 60.0e3,
    "r_load": 2900.0,
}
_CHANNEL_IDEAL: Dict[str, float] = {
    "vref_ideal": 0.71746,
    "gcasc_ideal": 1.41487,
}

_REF_PARAMS = list(REF_DEFAULTS.keys())
_CHANNEL_PARAMS = list(CHANNEL_DEFAULTS.keys()) + list(_CHANNEL_IDEAL.keys())

_CHANNEL_BASE_NAMES = list(CHANNEL_DEFAULTS.keys())


def _format_value(v: float) -> str:
    """Render a param value for a ``.param`` line (scientific notation OK)."""
    return repr(float(v))


def _patch_deck(
    template_path: Path,
    params: Dict[str, float],
    known_params: List[str],
    work: Path,
) -> Path:
    """Copy ``template_path`` into ``work``, patch its ``.param`` lines with ``params`` (only names in ``known_params``), redirect ``wrdata meas.csv`` to ``work/meas.csv``, and return the written deck path."""
    if not template_path.exists():
        raise FileNotFoundError(f"block testbench not found: {template_path}")
    unknown = set(params) - set(known_params)
    if unknown:
        log.warning(
            "eval: ignoring params not in %s testbench: %s",
            template_path.name, sorted(unknown),
        )
    patched = template_path.read_text().splitlines(keepends=True)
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
    meas_path = work / "meas.csv"
    deck_text = "".join(patched).replace(
        "wrdata meas.csv", f"wrdata {meas_path}"
    )
    deck_path = work / template_path.name
    deck_path.write_text(deck_text)
    return deck_path


def _run_ngspice(deck_path: Path) -> None:
    proc = subprocess.run(
        [_NGSPICE, "-b", str(deck_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=_TIMEOUT_SEC,
    )
    if proc.returncode != 0:
        log.warning("ngspice returned %d on %s", proc.returncode, deck_path.name)


def _parse_scalar_row(meas_path: Path) -> Dict[str, Optional[float]]:
    """Parse the first data row of a scalar block meas.csv (wrdata-packed (idx,val) pairs); return the odd (value) columns as ``col1, col3, ...``."""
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


def eval_ref(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate the betaref voltage reference alone (downstream load idealized)."""
    merged = dict(REF_DEFAULTS)
    if params:
        merged.update({k: float(v) for k, v in params.items()})
    work = Path(tempfile.mkdtemp(prefix="anaagents_refdac_ref_"))
    try:
        deck = _patch_deck(_REF_TB, merged, _REF_PARAMS, work)
        _run_ngspice(deck)
        raw = _parse_scalar_row(work / "meas.csv")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    vref = _f(raw.get("col1"))
    line = _f(raw.get("col3"))
    psrr = _f(raw.get("col5"))
    pwr = _f(raw.get("col7"))
    tstart = _f(raw.get("col9"))
    return {
        "vref_mV": vref,
        "vref_hi_mV": vref,
        "line_mV": abs(line) if math.isfinite(line) else float("nan"),
        "psrr_dB": psrr,
        "pwr_uW": abs(pwr) if math.isfinite(pwr) else float("nan"),
        "tstart_us": abs(tstart) if math.isfinite(tstart) else float("nan"),
    }


def _channel_linearity(vo: np.ndarray, ii: np.ndarray) -> Dict[str, float]:
    """Endpoint-based INL/DNL/span/compliance/power for a current-steering channel whose output DROOPS as the code rises (span = vo[0]-vo[-1])."""
    n = len(vo)
    span = float(vo[0] - vo[-1]) if n else 0.0
    if n < 4 or not np.all(np.isfinite(vo)) or span <= 1e-6:
        return {
            "inl_lsb": float("nan"),
            "dnl_lsb": float("nan"),
            "span_mV": float("nan"),
            "vout_fs_V": float("nan"),
            "pwr_uW": float("nan"),
        }
    lsb = span / (n - 1)
    codes = np.arange(n)
    v_ideal = vo[0] - codes * lsb
    inl = (vo - v_ideal) / lsb
    dnl = (-(np.diff(vo)) / lsb) - 1.0
    return {
        "inl_lsb": float(np.max(np.abs(inl))),
        "dnl_lsb": float(np.max(np.abs(dnl))),
        "span_mV": float(span * 1e3),
        "vout_fs_V": float(vo[-1]),
        "pwr_uW": float(abs(ii[-1]) * 1.8 * 1e6),
    }


def eval_dac_channel(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Simulate ONE current-steering DAC channel alone (ideal vref + gcasc)."""
    merged = dict(CHANNEL_DEFAULTS)
    merged.update(_CHANNEL_IDEAL)
    if params:
        merged.update({k: float(v) for k, v in params.items()})
    work = Path(tempfile.mkdtemp(prefix="anaagents_refdac_chan_"))
    try:
        deck = _patch_deck(_CHANNEL_TB, merged, _CHANNEL_PARAMS, work)
        _run_ngspice(deck)
        meas = work / "meas.csv"
        vo: List[float] = []
        ii: List[float] = []
        if meas.exists():
            with meas.open() as fh:
                for line in fh:
                    toks = line.split()
                    if len(toks) >= 4:
                        try:
                            vo.append(float(toks[1]))
                            ii.append(float(toks[3]))
                        except ValueError:
                            pass
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return _channel_linearity(
        np.asarray(vo, dtype=float), np.asarray(ii, dtype=float)
    )


def _map_channel_params(
    params: Optional[Dict[str, float]], suffix: str
) -> Dict[str, float]:
    """Map an A/B/C-suffixed refdac_big channel param set (``w_csA``, ...) onto the deck's generic names (``w_cs``, ...)."""
    out: Dict[str, float] = {}
    for k, v in (params or {}).items():
        if k.endswith(suffix) and k[: -len(suffix)] in CHANNEL_DEFAULTS:
            out[k[: -len(suffix)]] = float(v)
    return out


def eval_channel_a(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Channel A block-alone eval: map ``*A`` params -> generic, run the deck."""
    return eval_dac_channel(_map_channel_params(params, "A"))


def eval_channel_b(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Channel B block-alone eval: map ``*B`` params -> generic, run the deck."""
    return eval_dac_channel(_map_channel_params(params, "B"))


def eval_channel_c(params: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Channel C block-alone eval: map ``*C`` params -> generic, run the deck."""
    return eval_dac_channel(_map_channel_params(params, "C"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    t0 = time.perf_counter()
    rf = eval_ref()
    t1 = time.perf_counter()
    ch = eval_dac_channel()
    t2 = time.perf_counter()
    print(f"eval_ref()          = {rf}   [{t1 - t0:.2f} s]")
    print(f"eval_dac_channel()  = {ch}   [{t2 - t1:.2f} s]")
