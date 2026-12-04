"""The general decision constants, in one place, with the measurements behind them."""
from __future__ import annotations


MEANINGFUL_REL = 0.05
MEANINGFUL_ABS = 1e-3

ARCHIVE_MAX = 8

STAGNATION_WINDOW = 75

GATE_PENALTY = 10.0

REPAIR_LEVEL_CAP = 4


def improvement_is_meaningful(before: float, after: float) -> bool:
    """Did `after` improve on `before` by more than measurement noise?"""
    b, a = float(before), float(after)
    need = max(MEANINGFUL_ABS, MEANINGFUL_REL * abs(b))
    return (b - a) >= need
