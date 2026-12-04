"""Exact AES accounting for the cooperative method."""
from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional


class CoopLedger:
    """Every simulator call is charged: block sims cost their measured weight, assembled sims cost 1.0."""

    FULLBO_TAGS = ("full_bo", "escape", "phase2")

    FULL_BO, AGENT = "full_bo", "agent"
    AGENT_LOCAL = "agent_local"
    AGENT_PATCH = "agent_patch"
    AGENT_CONDITIONAL = "agent_conditional"
    AGENT_LOO = "agent_loo"
    CATEGORIES = (FULL_BO, AGENT, AGENT_LOCAL, AGENT_PATCH,
                  AGENT_CONDITIONAL, AGENT_LOO)

    def __init__(self, cap: float, block_weights: Dict[str, float],
                 default_block_weight: float = 1.0,
                 non_fullbo_target_frac: float = 0.30):
        self.cap = float(cap)
        self.w = dict(block_weights)
        self.default_w = float(default_block_weight)
        self.used = 0.0
        self.log: List[Dict[str, Any]] = []
        self.non_fullbo_target = float(non_fullbo_target_frac) * self.cap
        self._lock = threading.Lock()

    def block_cost(self, block: str) -> float:
        w = self.w.get(block)
        return float(w) if w is not None else self.default_w

    def _category(self, tag: str, category: Optional[str]) -> str:
        if category in self.CATEGORIES:
            return category
        if category is not None:
            raise ValueError(f"unknown AES category {category!r}; use one of "
                             f"{self.CATEGORIES}")
        return self.FULL_BO if self.is_fullbo_tag(tag) else self.AGENT

    def charge_block(self, block: str, tag: str, n: int = 1,
                     category: Optional[str] = None) -> bool:
        c = n * self.block_cost(block)
        cat = self._category(tag, category)
        with self._lock:
            if self.used + c > self.cap + 1e-9:
                return False
            self.used += c
            self.log.append({"kind": "block", "block": block, "n": n,
                             "aes": c, "tag": tag, "category": cat,
                             "category_declared": category is not None})
            return True

    def charge_assembled(self, tag: str, n: int = 1,
                         category: Optional[str] = None) -> bool:
        c = float(n)
        cat = self._category(tag, category)
        with self._lock:
            if self.used + c > self.cap + 1e-9:
                return False
            self.used += c
            self.log.append({"kind": "assembled", "n": n, "aes": c, "tag": tag,
                             "category": cat,
                             "category_declared": category is not None})
            return True

    @property
    def left(self) -> float:
        return max(0.0, self.cap - self.used)

    def by_tag(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for e in self.log:
            out[e["tag"]] = out.get(e["tag"], 0.0) + e["aes"]
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def is_fullbo_tag(self, tag: str) -> bool:
        """Fallback classifier for charges that declared no category."""
        t = str(tag)
        return any(t == p or t.startswith(p + "_") for p in self.FULLBO_TAGS)

    def by_category(self) -> Dict[str, float]:
        out = {self.FULL_BO: 0.0, self.AGENT: 0.0}
        for e in self.log:
            out[e["category"]] = out.get(e["category"], 0.0) + e["aes"]
        return out

    def non_fullbo_used(self) -> float:
        return sum(e["aes"] for e in self.log if e["category"] != self.FULL_BO)

    def full_bo_used(self) -> float:
        return sum(e["aes"] for e in self.log if e["category"] == self.FULL_BO)

    def non_fullbo_room(self) -> float:
        """AES still available to agent/local work before it hits its share."""
        return max(0.0, self.non_fullbo_target - self.non_fullbo_used())

    def stop_local_work(self) -> bool:
        """True once agent/local work has consumed its allotted share."""
        return self.non_fullbo_room() <= 1e-9

    def report(self) -> Dict[str, Any]:
        tot = self.used or 1e-9
        _bt = self.by_tag()
        return {"cap": self.cap, "used": round(self.used, 3),
                "used_exact": float(self.used),
                "by_tag_exact_sum": float(sum(_bt.values())),
                "by_tag": {k: round(v, 3) for k, v in _bt.items()},
                "non_full_bo_aes": round(self.non_fullbo_used(), 3),
                "full_bo_aes": round(self.full_bo_used(), 3),
                "full_bo_share": round(self.full_bo_used() / tot, 4),
                "non_full_bo_target": round(self.non_fullbo_target, 3),
                "non_full_bo_room": round(self.non_fullbo_room(), 3),
                "stop_local_work": self.stop_local_work(),
                "by_category": {k: round(v, 3)
                                for k, v in self.by_category().items()},
                "by_category_exact_sum": float(sum(self.by_category().values())),
                "n_category_declared": sum(1 for e in self.log
                                           if e["category_declared"]),
                "n_category_from_tag": sum(1 for e in self.log
                                           if not e["category_declared"]),
                "n_assembled": sum(e["n"] for e in self.log if e["kind"] == "assembled"),
                "n_block_sims": sum(e["n"] for e in self.log if e["kind"] == "block")}
