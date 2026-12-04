"""Composed (full-system) SPICE evaluator for the AnaAgents hierarchical benchmarks."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

from anaagents.screening.soft_prior import int_params_for, log_params_for
from anaagents.verifiers.ngspice_simulator import NgspiceSimulator

_REPO = Path(__file__).resolve().parents[3]
_YAML_DIR = (
    _REPO / "layout-aware" / "eval_engines" / "ngspice" / "ngspice_inputs"
    / "yaml_files"
)
_PPAAS_ROOT = _REPO / "layout-aware"

_BENCHMARK_YAML: Dict[str, str] = {
    "bgr_ldo": "bgr_ldo_cascade_sky130.yaml",
    "sar": "sar3block_sky130.yaml",
    "ctdsm": "ctdsm_sky130.yaml",
    "pll": "pll5block_sky130.yaml",
    "bgr_ldo_sar": "bgr_ldo_sar_sky130.yaml",
    "multirail": "multirail_sky130.yaml",
    "afe_chain": "afe_chain_sky130.yaml",
    "csdac": "csdac_sky130.yaml",
    "rr2dac": "rr2dac_sky130.yaml",
    "refdac_big": "refdac_big_sky130.yaml",
    "betaref": "betaref_sky130.yaml",
}

_SIM_TIMEOUT_SEC = 240.0


def _load_circuit(key: str) -> Dict:
    """Load base_bounds + target_specs + nominal params for a benchmark."""
    from anaagents.benchdefs.circuits import load_circuit

    info = dict(load_circuit(key))

    import yaml

    with open(_YAML_DIR / _BENCHMARK_YAML[key]) as f:
        y = yaml.load(f, Loader=yaml.UnsafeLoader)
    names = list(y["params"].keys())
    init = [float(v) for v in y["init_params"]]
    info["nominal"] = dict(zip(names, init))
    return info


def _round_spec(v: float, direction: str) -> float:
    """A spec threshold rounded for a human, ALWAYS TIGHTER."""
    if not math.isfinite(v) or v == 0.0:
        return float(v)
    down = direction == "max"
    a = abs(v)
    if 0.01 <= a < 10000.0:
        q = v * 100.0
        r = math.floor(q + 1e-9) if down else math.ceil(q - 1e-9)
        return r / 100.0
    exp = math.floor(math.log10(a))
    scale = 10.0 ** (exp - 2)
    q = v / scale
    r = math.floor(q + 1e-9) if down else math.ceil(q - 1e-9)
    return r * scale


class ComposedEvaluator:
    """Runs a benchmark's composed netlist and exposes the SCBO interface."""

    def __init__(self, benchmark: str, spec_target: str = "hard") -> None:
        if benchmark not in _BENCHMARK_YAML:
            raise ValueError(
                f"unknown benchmark {benchmark!r}; "
                f"choose from {sorted(_BENCHMARK_YAML)}"
            )
        if spec_target not in ("hard", "mid", "prelax"):
            raise ValueError(
                f"spec_target must be 'hard', 'mid' or 'prelax', got {spec_target!r}"
            )
        self.benchmark = benchmark
        self.spec_target = spec_target
        self.aes_hook = None

        info = _load_circuit(benchmark)
        self.base_bounds: Dict[str, Tuple[float, float]] = info["params"]
        self.units: Dict[str, str] = info["units"]
        self.nominal: Dict[str, float] = info["nominal"]
        self.n_blocks: int = info["n_blocks"]

        _PRELAX = {"refdac_big": {"match_mV_max", "span_mV_min"}}
        relax = _PRELAX.get(benchmark, set())

        self._spec_dir: Dict[str, str] = {}
        self.target_specs: Dict[str, float] = {}
        for name, (lo, hi) in info["target_specs"].items():
            direction = "max" if name.endswith("_max") else "min"
            self._spec_dir[name] = direction
            self.target_specs[name] = self._threshold(lo, hi, direction, name, relax)

        from anaagents.paths import THRESHOLDS
        _cfg = json.load(open(THRESHOLDS)).get(benchmark)
        if not _cfg:
            raise KeyError(f"no targets for {benchmark!r} in {THRESHOLDS}")
        _missing = sorted(set(self.target_specs) - set(_cfg))
        if _missing:
            raise KeyError(f"{THRESHOLDS}: {benchmark} lacks targets for {_missing}")
        for _name in self.target_specs:
            self.target_specs[_name] = float(_cfg[_name])
        self.threshold_mode = "configs/thresholds.json"

        _ovr_raw = os.environ.get("ANAAGENTS_THRESHOLD_OVERRIDE")
        if _ovr_raw:
            _ovr = json.loads(_ovr_raw).get(benchmark) or {}
            _changed = []
            for _name, _val in _ovr.items():
                if _name in self.target_specs:
                    _before = float(self.target_specs[_name])
                    self.target_specs[_name] = float(_val)
                    _changed.append(f"{_name} {_before:g}->{float(_val):g}")
            if _changed:
                self.threshold_mode += "+override(" + "; ".join(_changed) + ")"
                print(f"  !! THRESHOLD OVERRIDE for {benchmark}: "
                      f"{'; '.join(_changed)}")

        self.log_params: Set[str] = log_params_for(self.base_bounds.keys())
        self.int_params: Set[str] = int_params_for(self.base_bounds.keys())

        yaml_path = _YAML_DIR / _BENCHMARK_YAML[benchmark]
        self._sim = NgspiceSimulator(
            base_yaml=yaml_path,
            ppaas_root=_PPAAS_ROOT,
            timeout_sec=_SIM_TIMEOUT_SEC,
        )

        self.trajectory = []
        self._traj_out = os.environ.get("ANAAGENTS_TRAJ_OUT")

        self._sim_cache: Optional[Dict[str, Dict[str, float]]] = None
        self._cache_path = os.environ.get("ANAAGENTS_SIM_CACHE")
        if self._cache_path:
            self._sim_cache = {}
            try:
                with open(self._cache_path) as fh:
                    for line in fh:
                        try:
                            rec = json.loads(line)
                        except Exception:
                            continue
                        k, spec = rec.get("k"), rec.get("spec")
                        if k and isinstance(spec, dict):
                            self._sim_cache[k] = spec
            except FileNotFoundError:
                pass
            except Exception:
                self._sim_cache = {}

    @staticmethod
    def _cache_key(params: Dict[str, float]) -> str:
        return json.dumps(
            [[k, round(float(v), 12)] for k, v in sorted(params.items())],
            separators=(",", ":"),
        )

    def _cache_put(self, key: str, raw: Dict[str, float]) -> None:
        if self._sim_cache is None:
            return
        clean = {k: float(v) for k, v in raw.items()
                 if isinstance(v, (int, float)) and math.isfinite(v)}
        self._sim_cache[key] = clean
        try:
            with open(self._cache_path, "a") as fh:
                fh.write(json.dumps({"k": key, "spec": clean},
                                    separators=(",", ":")) + "\n")
        except Exception:
            pass


    def _threshold(self, lo: float, hi: float, direction: str,
                   name: str = None, relax: Set[str] = frozenset()) -> float:
        """One concrete pass threshold from a (lo, hi) window."""
        if self.spec_target == "hard":
            return _round_spec(lo if direction == "max" else hi, direction)
        if self.spec_target == "prelax":
            if name in relax:
                return _round_spec(0.5 * (lo + hi), direction)
            return _round_spec(lo if direction == "max" else hi, direction)
        return _round_spec(0.5 * (lo + hi), direction)


    def evaluate(self, params: Dict[str, float]) -> Dict[str, float]:
        """Run the composed netlist at ``params``; return the physical spec dict."""
        spec_keys = list(self.target_specs.keys())
        ck = self._cache_key(params)
        cached = self._sim_cache.get(ck) if self._sim_cache is not None else None
        if cached is not None:
            raw = dict(cached)
        else:
            raw = self._sim.simulate(params=params, target_specs_keys=spec_keys)
            self._cache_put(ck, raw)
        out: Dict[str, float] = {}
        for k in spec_keys:
            v = raw.get(k, float("nan"))
            out[k] = self._finite_or_sentinel(k, v)
        out = {
            k: (self._finite_or_sentinel(k, float("nan")) if f == 0.0 else f)
            for k, f in out.items()
        }
        n_met = 0
        for k in spec_keys:
            ok = (out[k] >= self.target_specs[k]
                  if self._spec_dir[k] == "min"
                  else out[k] <= self.target_specs[k])
            n_met += 1 if ok else 0
        cons = self._constraints_from_spec(out)
        obj = self._objective_from_constraints(cons)
        row = {
            "n_met": int(n_met),
            "feasible": bool(n_met == len(spec_keys)),
            "obj": float(obj),
            "fom": float(self.fom(out)),
            "max_viol": float(max(cons.values(), default=0.0)),
            "spec": {k: float(v) for k, v in out.items()},
            "sig": hash(tuple(round(float(params.get(p, 0.0)), 12)
                              for p in sorted(params))),
        }
        try:
            block_aes = float(self.aes_hook()) if self.aes_hook else 0.0
            row["aes_cum"] = block_aes + float(len(self.trajectory) + 1)
        except Exception:
            row["aes_cum"] = None
        self.trajectory.append(row)
        if self._traj_out:
            try:
                tmp = self._traj_out + ".tmp"
                with open(tmp, "w") as fh:
                    json.dump(self.trajectory, fh)
                os.replace(tmp, self._traj_out)
            except Exception:
                pass
        for k, v in raw.items():
            if isinstance(k, str) and k.startswith("_iface_"):
                try:
                    out[k] = float(v)
                except (TypeError, ValueError):
                    pass
        return out

    def _finite_or_sentinel(self, name: str, v) -> float:
        """Map a possibly-NaN measurement to a finite worst-case value."""
        try:
            f = float(v)
        except (TypeError, ValueError):
            f = float("nan")
        if math.isfinite(f):
            return f
        thr = self.target_specs[name]
        if self._spec_dir[name] == "max":
            return abs(thr) * 1e6 + 1e6
        return -(abs(thr) * 1e6 + 1e6)


    def constraints(self, params: Dict[str, float]) -> Dict[str, float]:
        """Per-spec constraint margins; value <= 0 == satisfied."""
        spec = self.evaluate(params)
        return self._constraints_from_spec(spec)

    def _constraints_from_spec(self, spec: Dict[str, float]) -> Dict[str, float]:
        cons: Dict[str, float] = {}
        for name, thr in self.target_specs.items():
            val = spec[name]
            denom = abs(thr) if abs(thr) > 1e-30 else 1e-30
            if self._spec_dir[name] == "max":
                cons[name] = (val - thr) / denom
            else:
                cons[name] = (thr - val) / denom
        return cons


    def fom(self, spec: Dict[str, float]) -> float:
        """Figure of Merit V -- the REPORTED number, and (negated) the exact quantity SCBO minimizes."""
        if not self.target_specs:
            return 0.0
        total = 0.0
        for name, thr in self.target_specs.items():
            s_val = float(spec.get(name, float("nan")))
            if not math.isfinite(s_val):
                total += -1.0
                continue
            if self._spec_dir[name] == "max":
                s_o, t_o = -s_val, -float(thr)
            else:
                s_o, t_o = s_val, float(thr)
            denom = abs(s_o) + abs(t_o)
            phi = 0.0 if denom < 1e-30 else (s_o - t_o) / denom
            total += min(0.0, phi)
        return float(total / len(self.target_specs))

    def objective(self, params: Dict[str, float]) -> float:
        """The scalar SCBO minimizes -- and it is exactly the REPORTED FoM."""
        return -self.fom(self.evaluate(params))

    def _objective_from_constraints(self, cons: Dict[str, float]) -> float:
        """-V: what the optimizer minimizes, and the negated reported FoM."""
        if not cons:
            return 0.0
        total = 0.0
        for name, c in cons.items():
            thr = float(self.target_specs[name])
            athr = abs(thr)
            if not math.isfinite(c):
                total += -1.0
                continue
            val = thr + c * athr if self._spec_dir[name] == "max" else thr - c * athr
            denom = abs(val) + athr
            phi = 0.0 if denom < 1e-30 else (-c * athr) / denom
            total += min(0.0, phi)
        return float(-(total / len(cons)))

