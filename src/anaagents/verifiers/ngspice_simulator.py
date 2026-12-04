"""Real `Simulator` adapter for Tier 3."""
from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

log = logging.getLogger(__name__)


_GLOBAL_LOCK = threading.Lock()


class NgspiceSimulator:
    """Real Simulator implementation that calls ngspice via subprocess to measure block-local specs at a given parameter sample."""

    def __init__(
        self,
        base_yaml: Path,
        ppaas_root: Path,
        timeout_sec: float = 30.0,
    ):
        self.base_yaml = Path(base_yaml).resolve()
        self.ppaas_root = Path(ppaas_root).resolve()
        self.timeout_sec = float(timeout_sec)
        if not self.base_yaml.exists():
            raise FileNotFoundError(f"base_yaml not found: {self.base_yaml}")
        if not (self.ppaas_root / "eval_engines" / "ngspice").exists():
            raise FileNotFoundError(
                f"ppaas_root looks wrong (no eval_engines/ngspice/): "
                f"{self.ppaas_root}"
            )
        with self.base_yaml.open() as f:
            self._yaml_data = yaml.full_load(f)
        self._param_names: List[str] = list(self._yaml_data["params"].keys())
        self._circuit = None
        self._base_design_name = None


    def _ensure_circuit(self) -> Any:
        if self._circuit is not None:
            return self._circuit
        with _GLOBAL_LOCK:
            old_cwd = Path.cwd()
            try:
                if str(self.ppaas_root) not in sys.path:
                    sys.path.insert(0, str(self.ppaas_root))
                os.chdir(self.ppaas_root)
                from eval_engines.ngspice.CircuitClass import CircuitClass

                tt_netlist = [self._yaml_data["dsn_netlist"][0]]
                self._circuit = CircuitClass(
                    yaml_path=str(self.base_yaml),
                    path=str(self.ppaas_root),
                    design_netlists=tt_netlist,
                )
                self._base_design_name = self._circuit.base_design_names[0]
            finally:
                os.chdir(old_cwd)
        return self._circuit


    def simulate(
        self,
        *args,
        **kwargs,
    ) -> Dict[str, float]:
        """Simulate one block at a parameter sample and return its measured specs."""
        params: Optional[Dict[str, float]] = None
        target_specs_keys: Optional[List[str]] = None

        if args:
            if len(args) == 1:
                first = args[0]
                if isinstance(first, dict) and not isinstance(
                    first, (str, bytes, Path)
                ):
                    params = first
                else:
                    pass
            elif len(args) >= 2:
                params = args[1]
        if "params" in kwargs:
            params = kwargs["params"]
        if "target_specs_keys" in kwargs:
            target_specs_keys = list(kwargs["target_specs_keys"])

        if params is None:
            raise ValueError(
                "NgspiceSimulator.simulate() requires `params` "
                "(positional or kw)."
            )
        return self._simulate_one(params, target_specs_keys)


    def _simulate_one(
        self,
        params: Dict[str, float],
        target_specs_keys: Optional[List[str]],
    ) -> Dict[str, float]:
        """Run one TT-corner ngspice sim with the given parameters."""
        circuit = self._ensure_circuit()
        state = {name: float(params.get(name, 0.0)) for name in self._param_names}
        unknown = set(params) - set(self._param_names)
        if unknown:
            log.warning(
                "NgspiceSimulator: ignoring unknown params %s (YAML knows %s)",
                sorted(unknown), self._param_names,
            )
        with _GLOBAL_LOCK:
            old_cwd = Path.cwd()
            try:
                os.chdir(self.ppaas_root)
                _, specs, info = circuit.create_design_and_simulate(
                    state,
                    self._base_design_name,
                    circuit.gen_dirs[0],
                    circuit.tmp_lines[0],
                    verbose=False,
                )
            except Exception as e:
                log.warning(
                    "NgspiceSimulator: ngspice run raised %s: %s",
                    type(e).__name__, e,
                )
                return {k: float("nan") for k in (target_specs_keys or [])}
            finally:
                os.chdir(old_cwd)
        if info != 0 or specs is None:
            return {k: float("nan") for k in (target_specs_keys or [])}
        out: Dict[str, float] = {}
        if target_specs_keys is None:
            return {k: float(v) for k, v in specs.items() if _is_finite(v)}
        for key in target_specs_keys:
            measured = _lookup_measured(specs, key)
            out[key] = (
                float(measured) if measured is not None and _is_finite(measured)
                else float("nan")
            )
        for key, val in specs.items():
            if key.startswith("_iface_"):
                try:
                    out[key] = float(val)
                except (TypeError, ValueError):
                    pass
        return out


def _lookup_measured(measured: Dict[str, Any], target_key: str) -> Optional[float]:
    """Find the measured value for a YAML spec key such as "Vdrop_max" (base name "Vdrop")."""
    if target_key in measured:
        return measured[target_key]
    for suffix in ("_min", "_max"):
        if target_key.endswith(suffix):
            stem = target_key[: -len(suffix)]
            if stem in measured:
                return measured[stem]
    return None


def _is_finite(v: Any) -> bool:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return False
    return f == f and f not in (float("inf"), float("-inf"))
