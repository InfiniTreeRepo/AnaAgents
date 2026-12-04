"""Behavioral contracts (soft local targets)."""

from .schema import (
    BehavioralContract,
    Metric,
    RankedCandidate,
    CONTRACT_JSON_SHAPE,
    lexicographic_best,
    lexicographic_key,
)

__all__ = [
    "BehavioralContract",
    "Metric",
    "RankedCandidate",
    "CONTRACT_JSON_SHAPE",
    "lexicographic_best",
    "lexicographic_key",
]
