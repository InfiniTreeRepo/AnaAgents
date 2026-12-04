"""BehavioralContract schema + lexicographic contract objective."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

_RHO = 1e-3
_SCALE_EPS = 1e-12

_VALID_DIRECTIONS = ("increase", "decrease")


@dataclass
class Metric:
    """One soft local target inside a :class:`BehavioralContract`."""

    name: str
    direction: str = "increase"
    aspiration_low: Optional[float] = None
    aspiration_high: Optional[float] = None
    unit: Optional[str] = None
    priority: float = 1.0
    related_top_spec: Optional[str] = None
    rationale: Optional[str] = None
    scale_hint: Optional[float] = None

    def __post_init__(self) -> None:
        if self.direction not in _VALID_DIRECTIONS:
            d = str(self.direction).strip().lower()
            if d in ("higher", "max", "maximize", "maximise", "up", "increase"):
                self.direction = "increase"
            elif d in ("lower", "min", "minimize", "minimise", "down", "decrease"):
                self.direction = "decrease"
            else:
                self.direction = "increase"
        if self.priority is None or self.priority <= 0:
            self.priority = 1.0

    @property
    def has_numeric_target(self) -> bool:
        """True iff this metric enters the BO objective."""
        return self.aspiration_low is not None or self.aspiration_high is not None

    @property
    def is_direction_only(self) -> bool:
        return not self.has_numeric_target

    def scale(self) -> float:
        """Normalisation scale for the raw distance."""
        if self.scale_hint is not None and self.scale_hint > 0:
            return float(self.scale_hint)
        mags = [abs(v) for v in (self.aspiration_low, self.aspiration_high)
                if v is not None]
        s = max(mags) if mags else 1.0
        return max(s, _SCALE_EPS)

    def raw_distance(self, value: float) -> float:
        """Signed-to-zero one-sided/interval distance ``d_j`` (>= 0)."""
        if value is None or not _finite(value):
            return self.scale()
        lo, hi = self.aspiration_low, self.aspiration_high
        if lo is not None and value < lo:
            return lo - value
        if hi is not None and value > hi:
            return value - hi
        return 0.0

    def norm_distance(self, value: float) -> float:
        """Normalised distance ``d~_j = d_j / scale`` (>= 0)."""
        return self.raw_distance(value) / self.scale()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "direction": self.direction,
            "aspiration_low": self.aspiration_low,
            "aspiration_high": self.aspiration_high,
            "unit": self.unit,
            "priority": self.priority,
            "related_top_spec": self.related_top_spec,
            "rationale": self.rationale,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Metric":
        return cls(
            name=str(d["name"]),
            direction=str(d.get("direction", "increase")),
            aspiration_low=_opt_float(d.get("aspiration_low")),
            aspiration_high=_opt_float(d.get("aspiration_high")),
            unit=_opt_str(d.get("unit")),
            priority=float(d.get("priority", 1.0) or 1.0),
            related_top_spec=_opt_str(d.get("related_top_spec")),
            rationale=_opt_str(d.get("rationale")),
            scale_hint=_opt_float(d.get("scale_hint")),
        )


@dataclass
class BehavioralContract:
    """Soft local target set for one optimization group."""

    group: str
    metrics: List[Metric] = field(default_factory=list)

    def objective_metrics(self) -> List[Metric]:
        """Metrics that enter the BO objective (numeric target present)."""
        return [m for m in self.metrics if m.has_numeric_target]

    def violation(self, achieved: Dict[str, float]) -> float:
        """Contract violation ``V_b`` over the achieved local metrics."""
        objs = self.objective_metrics()
        if not objs:
            return 0.0
        terms: List[float] = []
        for m in objs:
            if m.name not in achieved:
                terms.append(m.priority * 1.0)
            else:
                terms.append(m.priority * m.norm_distance(achieved[m.name]))
        return max(terms) + _RHO * sum(terms)

    def residuals(self, achieved: Dict[str, float]) -> Dict[str, float]:
        """Per-metric normalised residual violation (0 = target met)."""
        out: Dict[str, float] = {}
        for m in self.metrics:
            if m.name in achieved:
                out[m.name] = m.norm_distance(achieved[m.name])
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {"group": self.group, "metrics": [m.to_dict() for m in self.metrics]}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BehavioralContract":
        raw_metrics = d.get("metrics", []) or []
        metrics = [Metric.from_dict(m) for m in raw_metrics if m.get("name")]
        return cls(group=str(d.get("group", "")), metrics=metrics)


@dataclass
class RankedCandidate:
    """A candidate design tagged with its primary/secondary scores."""

    index: int
    v_primary: float
    c_secondary: float = 0.0
    payload: Any = None


def lexicographic_best(candidates: Sequence[RankedCandidate],
                       tol: float = 1e-9) -> Optional[RankedCandidate]:
    """Pick the best candidate by two-stage lexicographic ranking."""
    cands = list(candidates)
    if not cands:
        return None
    best_v = min(c.v_primary for c in cands)
    band = [c for c in cands if c.v_primary <= best_v + tol]
    return min(band, key=lambda c: (c.c_secondary, c.v_primary, c.index))


def lexicographic_key(v_primary: float, c_secondary: float,
                      quantum: float = 1e-6) -> Tuple[float, float]:
    """A sortable key that respects lexicographic priority by *quantising* ``v_primary`` to ``quantum`` buckets before adding the secondary cost."""
    bucket = round(v_primary / quantum) * quantum
    return (bucket, c_secondary)


def _finite(x: Any) -> bool:
    try:
        import math
        return math.isfinite(float(x))
    except Exception:
        return False


def _opt_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        f = float(x)
        return f if _finite(f) else None
    except (TypeError, ValueError):
        return None


def _opt_str(x: Any) -> Optional[str]:
    if x is None:
        return None
    s = str(x).strip()
    return s or None


CONTRACT_JSON_SHAPE: Dict[str, Any] = {
    "group": "<block or group id>",
    "metrics": [
        {
            "name": "<local measurable metric>",
            "direction": "increase | decrease",
            "aspiration_low": "<number or null>",
            "aspiration_high": "<number or null>",
            "unit": "<string or null>",
            "priority": "<number, default 1.0>",
            "related_top_spec": "<top-spec name or null>",
            "rationale": "<short reason or null>",
        }
    ],
}
