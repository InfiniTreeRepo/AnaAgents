"""Block-level evaluator over the (possibly adapted) local testbenches."""
from __future__ import annotations

import copy
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

_NGSPICE = "ngspice"
_TIMEOUT = 180


def _fmt(v: float) -> str:
    return repr(float(v))


def _patch_and_run(deck: Path, params: Dict[str, float]) -> Dict[str, Optional[float]]:
    """Patch `.param NAME=` lines, redirect wrdata, run, parse the single row."""
    lines = Path(deck).read_text().splitlines(keepends=True)
    out = copy.deepcopy(lines)
    for i, line in enumerate(out):
        if ".param" not in line:
            continue
        for k, v in params.items():
            m = re.search(r"\b%s=(\S+)" % re.escape(k), out[i])
            if m:
                out[i] = out[i].replace(m.group(0), f"{k}={_fmt(v)}")
    work = Path(tempfile.mkdtemp(prefix="anaagents_coop_"))
    try:
        meas = work / "meas.csv"
        text = "".join(out).replace("wrdata meas.csv", f"wrdata {meas}")
        dpath = work / Path(deck).name
        dpath.write_text(text)
        try:
            subprocess.run([_NGSPICE, "-b", str(dpath)], timeout=_TIMEOUT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            return {}
        if not meas.exists():
            return {}
        row = meas.read_text().strip().splitlines()
        if not row:
            return {}
        toks = row[0].split()
        return {f"col{i}": float(t) for i, t in enumerate(toks)
                if _is_num(t)}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _is_num(t: str) -> bool:
    try:
        float(t)
        return True
    except ValueError:
        return False


BASE_COLUMNS: Dict[str, Dict[str, int]] = {
    "lna":  {"gain_db": 1, "bw_kHz": 3, "noise_uV": 5, "pavg_uW": 7},
    "pga1": {"gain_db": 1, "bw_kHz": 3, "pavg_uW": 5},
    "pga2": {"gain_db": 1, "bw_kHz": 3, "swing_V": 5, "pavg_uW": 7},
    "filt": {"gain_db": 1, "bw_kHz": 3, "atten_dB": 5, "pavg_uW": 7},
    "comp": {"t_decision_ns": 1, "vmargin_V": 3, "pavg_uW": 5},
}

_VEC_TO_QUANTITY = {"_v_ifin": "in_pp", "_v_ifout": "out_pp",
                    "_v_ifcm": "out_cm", "_v_ifcmin": "in_cm"}


def columns_from_deck(deck: Path, base: Dict[str, int]) -> Dict[str, int]:
    """Read the deck's `wrdata` line and return {quantity: value-column}."""
    out: Dict[str, int] = {}
    txt = Path(deck).read_text()
    m = re.search(r"(?im)^\s*wrdata\s+\S+\s+(.*)$", txt)
    vecs = m.group(1).split() if m else []
    for k, v in enumerate(vecs):
        name = v[3:] if v.startswith("_v_") else v
        if name:
            out[name] = 2 * k + 1
    out.update(base)
    for k, v in enumerate(vecs):
        q = _VEC_TO_QUANTITY.get(v)
        if q:
            out[q] = 2 * k + 1
    return out


class BlockEvaluator:
    """One block's local evaluator: base deck + optional adapted deck."""

    def __init__(self, block: str, base_deck: Path,
                 adapted_deck: Optional[Path] = None,
                 extra_columns: Optional[Dict[str, int]] = None,
                 param_rename: Optional[Dict[str, str]] = None):
        self.block = block
        self.param_rename = dict(param_rename or {})
        self.base_deck = Path(base_deck)
        self.adapted_deck = Path(adapted_deck) if adapted_deck else None
        self.columns = columns_from_deck(self.adapted_deck or self.base_deck,
                                         BASE_COLUMNS.get(block, {}))
        if extra_columns:
            self.columns.update(extra_columns)

    @property
    def deck(self) -> Path:
        return self.adapted_deck or self.base_deck

    def evaluate(self, params: Dict[str, float],
                 iface: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        """Run the block."""
        patch = {self.param_rename.get(k, k): v for k, v in params.items()}
        if iface:
            patch.update({k: float(v) for k, v in iface.items()})
        raw = _patch_and_run(self.deck, patch)
        out: Dict[str, float] = {}
        for name, col in self.columns.items():
            v = raw.get(f"col{col}")
            out[name] = float(v) if v is not None else float("nan")
        out["_raw_columns"] = raw
        return out


SWEEP_REDUCTION_KEYS = ("n_codes", "v_code0", "v_full", "span_mV", "pwr_uW",
                        "inl_lsb", "dnl_lsb", "vout_fs", "degenerate_span")


class SweepBlockEvaluator(BlockEvaluator):
    """For a block whose local deck writes MANY rows (refdac_big's channel deck writes 256, one per DAC code)."""

    def __init__(self, block: str, base_deck: Path,
                 adapted_deck: Optional[Path] = None,
                 v_col: int = 1, i_col: int = 3, vdd: float = 1.8,
                 param_rename: Optional[Dict[str, str]] = None):
        super().__init__(block, base_deck, adapted_deck, {}, param_rename)
        self.v_col = v_col
        self.i_col = i_col
        self.vdd = vdd

    def evaluate(self, params: Dict[str, float],
                 iface: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        patch = {self.param_rename.get(k, k): v for k, v in params.items()}
        if iface:
            patch.update({k: float(v) for k, v in iface.items()})
        rows = _patch_and_run_rows(self.deck, patch)
        if not rows:
            return {}
        vo, ii = [], []
        for toks in rows:
            if len(toks) > max(self.v_col, self.i_col):
                try:
                    vo.append(float(toks[self.v_col]))
                    ii.append(float(toks[self.i_col]))
                except ValueError:
                    pass
        n = len(vo)
        if n < 4:
            return {}
        span = float(vo[0] - vo[-1])
        out: Dict[str, float] = {"n_codes": float(n),
                                 "v_code0": float(vo[0]),
                                 "v_full": float(vo[-1]),
                                 "span_mV": span * 1e3,
                                 "pwr_uW": abs(float(ii[-1])) * self.vdd * 1e6}
        if span <= 1e-6:
            out["degenerate_span"] = 1.0
            return out
        lsb = span / (n - 1)
        inl = [(vo[k] - (vo[0] - k * lsb)) / lsb for k in range(n)]
        dnl = [(-(vo[k + 1] - vo[k]) / lsb) - 1.0 for k in range(n - 1)]
        out["inl_lsb"] = max(abs(v) for v in inl)
        out["dnl_lsb"] = max(abs(v) for v in dnl)
        out["vout_fs"] = float(vo[-1])
        return out


def _patch_and_run_rows(deck: Path,
                        params: Dict[str, float]) -> List[List[str]]:
    """Same patch-and-run as the scalar path, but returns EVERY data row."""
    lines = Path(deck).read_text().splitlines(keepends=True)
    out = copy.deepcopy(lines)
    for i, line in enumerate(out):
        if ".param" not in line:
            continue
        for k, v in params.items():
            m = re.search(r"\b%s=(\S+)" % re.escape(k), out[i])
            if m:
                out[i] = out[i].replace(m.group(0), f"{k}={_fmt(v)}")
    work = Path(tempfile.mkdtemp(prefix="anaagents_coop_sweep_"))
    try:
        meas = work / "meas.csv"
        text = "".join(out).replace("wrdata meas.csv", f"wrdata {meas}")
        dpath = work / Path(deck).name
        dpath.write_text(text)
        try:
            subprocess.run([_NGSPICE, "-b", str(dpath)], timeout=_TIMEOUT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            return []
        if not meas.exists():
            return []
        return [ln.split() for ln in meas.read_text().strip().splitlines()
                if ln.strip()]
    finally:
        shutil.rmtree(work, ignore_errors=True)
