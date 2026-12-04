"""One persistent full-circuit BO shared by every round."""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple


def _finite(v) -> bool:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return False
    return f == f and not math.isinf(f)


class _Auto:
    """Sentinel: "no argument given", as distinct from an explicit None."""

    def __repr__(self) -> str:
        return "<auto>"


_AUTO = _Auto()


class PersistentFullBO:
    """A single full-circuit optimizer whose state survives every intervention."""

    def __init__(self, ev, base_bounds: Dict[str, Tuple[float, float]],
                 target_specs: Dict[str, float], spec_dirs: Dict[str, str],
                 ledger, log_params=None, int_params=None, seed: int = 0,
                 progress_every: int = 25, say=print,
                 constraints_from_spec=_AUTO):
        self.ev = ev
        self.constraints_from_spec = (
            getattr(ev, "_constraints_from_spec", None)
            if constraints_from_spec is _AUTO else constraints_from_spec)
        self.bounds = dict(base_bounds)
        self.ts = dict(target_specs)
        self.dirs = dict(spec_dirs)
        self.ledger = ledger
        self.log_params = log_params or set()
        self.int_params = int_params or set()
        self.seed = seed
        self.progress_every = progress_every
        self.say = say

        self.observations: List[Dict[str, Any]] = []
        self.tr_reexpansions: List[Dict[str, Any]] = []
        self.cache: Dict[str, Dict[str, float]] = {}
        self.tr_state = None
        self.best: Optional[Dict[str, Any]] = None
        self.n_full_evals = 0
        self.segments: List[Dict[str, Any]] = []
        self.progress: List[Dict[str, Any]] = []
        self.objective_best: Optional[Dict[str, Any]] = None
        self.worst_violation_best: Optional[Dict[str, Any]] = None
        self.feasibility_best: Optional[Dict[str, Any]] = None
        self.archive: List[Dict[str, Any]] = []
        self.last_meaningful_improvement_eval = 0
        self.best_n_met_seen: Optional[int] = None
        self.best_worst_seen: Optional[float] = None
        self.escapes: List[Dict[str, Any]] = []
        self.phase = 1
        self.phase_events: List[Dict[str, Any]] = []
        self.on_observe: Optional[Callable[[Dict[str, Any], bool], None]] = None

    def score(self, spec: Dict[str, float]) -> Dict[str, Any]:
        met, viols = 0, []
        res: Dict[str, float] = {}
        for s, t in self.ts.items():
            v = spec.get(s)
            if not _finite(v):
                viols.append(1.0); res[s] = 1.0; continue
            v, d = float(v), self.dirs[s]
            ok = (v <= t) if d == "max" else (v >= t)
            met += ok
            den = abs(v) + abs(t)
            raw = (v - t) if d == "max" else (t - v)
            r = max(0.0, raw) / den if den > 1e-30 else 0.0
            viols.append(r); res[s] = r
        return {"n_met": met, "mean_violation": sum(viols) / len(viols),
                "worst_violation": max(viols),
                "residuals": res,
                "failed": {s: float(spec[s]) for s, t in self.ts.items()
                           if _finite(spec.get(s)) and
                           not ((float(spec[s]) <= t) if self.dirs[s] == "max"
                                else (float(spec[s]) >= t))}}

    def _cons_of(self, spec: Dict[str, float]) -> Dict[str, float]:
        """Per-spec constraint values (<=0 satisfied), via the evaluator's own definition."""
        if not self.constraints_from_spec:
            return {}
        filled = dict(spec)
        for name, thr in self.ts.items():
            if not _finite(filled.get(name)):
                t = abs(float(thr)) or 1.0
                filled[name] = (float(thr) + 10.0 * t
                                if self.dirs[name] == "max"
                                else float(thr) - 10.0 * t)
        try:
            return {k: float(v)
                    for k, v in self.constraints_from_spec(filled).items()}
        except Exception:
            return {}

    def _key(self, x: Dict[str, float]) -> str:
        return ",".join(f"{x[p]:.9g}" for p in sorted(x))

    def observe(self, x: Dict[str, float], tag: str,
                category: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Evaluate x on the assembled simulator and fold it into the ONE dataset."""
        k = self._key(x)
        cache_hit = k in self.cache
        if cache_hit:
            spec = self.cache[k]
        else:
            ok = (self.ledger.charge_assembled(tag, category=category)
                  if category is not None
                  else self.ledger.charge_assembled(tag))
            if not ok:
                return None
            spec = self.ev.evaluate(x)
            self.cache[k] = spec
            self.n_full_evals += 1
        sc = self.score(spec)
        cons = self._cons_of(spec)
        obs = {"x": dict(x), "spec": {kk: float(vv) for kk, vv in spec.items()
                                      if _finite(vv)},
               "cons": cons, "feasible": all(c <= 0.0 for c in cons.values())
               if cons else None,
               "tag": tag, "eval_index": self.n_full_evals, **sc}
        self.observations.append(obs)
        improved = (self.best is None or
                    (sc["n_met"], -sc["mean_violation"]) >
                    (self.best["n_met"], -self.best["mean_violation"]))
        if improved:
            self.best = obs
        self._update_selections(obs)
        if self.progress_every and (
                (self.n_full_evals and
                 self.n_full_evals % self.progress_every == 0) or improved):
            row = {"aes": round(self.ledger.used, 3), "full_evals": self.n_full_evals,
                   "n_met": sc["n_met"], "mean_violation": sc["mean_violation"],
                   "worst_violation": sc["worst_violation"],
                   "failed": sc["failed"], "tag": tag,
                   "incumbent_n_met": self.best["n_met"],
                   "incumbent_eval_index": self.best["eval_index"],
                   "incumbent_changed": improved}
            self.progress.append(row)
            self.say(f"    [fullBO] eval={self.n_full_evals} AES={row['aes']:.1f} "
                     f"n_met={sc['n_met']}/{len(self.ts)} mean={sc['mean_violation']:.6f} "
                     f"worst={sc['worst_violation']:.6f} "
                     f"cons={len(cons)} feas={obs['feasible']} "
                     f"incumbent={self.best['n_met']}/{len(self.ts)}"
                     f"{' *IMPROVED*' if improved else ''}")
        if self.on_observe is not None:
            self.on_observe(obs, cache_hit)
        return obs

    def _update_selections(self, obs: Dict[str, Any]) -> None:
        """Keep the three named selections and the nondominated archive."""
        from anaagents.coop.criteria import (ARCHIVE_MAX,
                                        improvement_is_meaningful)

        if (self.objective_best is None
                or obs["mean_violation"] < self.objective_best["mean_violation"]):
            self.objective_best = obs
        if (self.worst_violation_best is None
                or obs["worst_violation"] < self.worst_violation_best["worst_violation"]):
            self.worst_violation_best = obs
        if (self.feasibility_best is None
                or (obs["n_met"], -obs["mean_violation"]) >
                (self.feasibility_best["n_met"],
                 -self.feasibility_best["mean_violation"])):
            self.feasibility_best = obs

        def dominates(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
            ra, rb = a["residuals"], b["residuals"]
            le = all(ra[s] <= rb[s] + 1e-15 for s in ra)
            lt = any(ra[s] < rb[s] - 1e-15 for s in ra)
            return le and lt

        if not any(dominates(o, obs) for o in self.archive):
            self.archive = [o for o in self.archive if not dominates(obs, o)]
            self.archive.append(obs)
            if len(self.archive) > ARCHIVE_MAX:
                self.archive.sort(key=lambda o: (o["worst_violation"],
                                                 o["mean_violation"]))
                self.archive = self.archive[:ARCHIVE_MAX]

        got_specs = (self.best_n_met_seen is None
                     or obs["n_met"] > self.best_n_met_seen)
        got_worst = (self.best_worst_seen is None
                     or improvement_is_meaningful(self.best_worst_seen,
                                                  obs["worst_violation"]))
        if self.best_n_met_seen is None or obs["n_met"] > self.best_n_met_seen:
            self.best_n_met_seen = obs["n_met"]
        if (self.best_worst_seen is None
                or obs["worst_violation"] < self.best_worst_seen):
            self.best_worst_seen = obs["worst_violation"]
        if got_specs or got_worst:
            self.last_meaningful_improvement_eval = self.n_full_evals

    def _anchor_row(self, o: Optional[Dict[str, Any]], label: str,
                    reason: str) -> Optional[Dict[str, Any]]:
        if o is None:
            return None
        return {"anchor_id": f"{label}@eval{o['eval_index']}",
                "label": label, "reason": reason,
                "eval_index": o["eval_index"], "tag": o.get("tag"),
                "n_met": o["n_met"], "mean_violation": o["mean_violation"],
                "worst_violation": o["worst_violation"],
                "residuals": dict(o["residuals"]),
                "failed": dict(o["failed"])}

    def repair_anchor(self) -> Optional[Dict[str, Any]]:
        """The design a repair should start FROM, by a documented rule."""
        if not self.observations:
            return None
        o = min(self.observations,
                key=lambda o: (o["worst_violation"], o["mean_violation"],
                               -o["n_met"]))
        row = self._anchor_row(
            o, "repair_anchor",
            "min worst normalized residual, then mean residual, then specs met")
        row["x"] = dict(o["x"])
        row["spec"] = dict(o["spec"])
        return row

    def archive_candidates(self) -> List[Dict[str, Any]]:
        """Labelled candidates for the Coordinator, each with its residuals."""
        rows: List[Dict[str, Any]] = []
        seen = set()
        for o, label, why in (
                (self.objective_best, "objective_best",
                 "argmin mean_violation"),
                (self.worst_violation_best, "worst_violation_best",
                 "argmin worst normalized residual"),
                (self.feasibility_best, "feasibility_best",
                 "max specs met, tie-break min mean_violation")):
            r = self._anchor_row(o, label, why)
            if r is not None:
                rows.append(r)
                seen.add(o["eval_index"])
        for o in sorted(self.archive, key=lambda o: (o["worst_violation"],
                                                     o["mean_violation"])):
            if o["eval_index"] in seen:
                continue
            rows.append(self._anchor_row(
                o, "nondominated",
                "no other evaluated design is better on every spec"))
            seen.add(o["eval_index"])
        return rows

    def advance(self, budget: int, label: str) -> Dict[str, Any]:
        """Run `budget` more assembled evaluations, CONTINUING the same GP / trust region."""
        from anaagents.optim.backend import turbo_optimize

        from anaagents.coop.budget import CoopLedger

        def objective(x: Dict[str, float]) -> float:
            o = self.observe(x, "full_bo", category=CoopLedger.FULL_BO)
            return 1e6 if o is None else float(o["mean_violation"])

        priors = [{"x": o["x"], "obj": o["mean_violation"],
                   "cons": o.get("cons") or {}}
                  for o in self.observations]

        def constraints(x: Dict[str, float]) -> Dict[str, float]:
            """Per-spec constraints for the point `objective` just evaluated."""
            k = self._key(x)
            spec = self.cache.get(k)
            if spec:
                return self._cons_of(spec)
            return {name: 1.0 for name in self.ts}
        prev = self.segments[-1] if self.segments else None
        if (self.constraints_from_spec
                and prev and self.tr_state is not None
                and hasattr(self.tr_state, "half")
                and hasattr(self.tr_state, "half0")):
            it = int(prev.get("n_bo_iters") or 0)
            nw = int(prev.get("new_evals") or 0)
            if it > 0 and nw < 0.9 * it:
                import numpy as _np
                h_before = float(_np.mean(self.tr_state.half))
                self.tr_state.half = _np.array(self.tr_state.half0,
                                               dtype=_np.float64)
                h_after = float(_np.mean(self.tr_state.half))
                self.tr_reexpansions.append(
                    {"before_label": prev.get("label"), "bo_iters": it,
                     "new_evals": nw, "half_before": h_before,
                     "half_after": h_after})
                self.say(f"    [fullBO] previous segment bought {nw} designs in "
                         f"{it} BO iterations ({1 - nw / it:.1%} duplicates); "
                         f"re-expanding trust region "
                         f"{h_before:.3e} -> {h_after:.3e} "
                         f"(GP data and counters kept)")
        n0, best0 = self.n_full_evals, (self.best or {}).get("n_met")
        res = turbo_optimize(objective, self.bounds, budget=int(budget),
                             seed=self.seed + len(self.segments),
                             soft_prior=None,
                             log_params=self.log_params, int_params=self.int_params,
                             prior_evals=priors or None,
                             resume_state=self.tr_state,
                             constraints=(constraints
                                          if self.constraints_from_spec
                                          else None))
        self.tr_state = res.get("tr_state")
        seg = {"label": label, "budget": budget,
               "evals_before": n0, "evals_after": self.n_full_evals,
               "new_evals": self.n_full_evals - n0,
               "gp_train_size": len(priors),
               "n_bo_iters": int(res.get("n_bo_iters", 0)),
               "tr_continued": bool(priors and self.tr_state is not None),
               "incumbent_before": best0,
               "incumbent_after": (self.best or {}).get("n_met")}
        self.segments.append(seg)
        self.say(f"    [fullBO] segment '{label}': +{seg['new_evals']} evals "
                 f"(GP train {seg['gp_train_size']}, gp iters {seg['n_bo_iters']}), "
                 f"incumbent {seg['incumbent_before']} -> {seg['incumbent_after']}")
        return seg

    def stagnant(self, window: Optional[int] = None,
                 tol: Optional[float] = None) -> Dict[str, Any]:
        """Has progress towards JOINT FEASIBILITY stalled?"""
        from anaagents.coop.criteria import STAGNATION_WINDOW

        w = int(STAGNATION_WINDOW if window is None else window)
        since = self.n_full_evals - self.last_meaningful_improvement_eval
        if self.n_full_evals < w:
            return {"stagnant": False,
                    "reason": f"only {self.n_full_evals} assembled evaluations "
                              f"so far, window is {w}",
                    "window": w, "evals_since_improvement": since,
                    "n_full_evals": self.n_full_evals}
        return {"stagnant": bool(since >= w), "window": w,
                "evals_since_improvement": since,
                "last_meaningful_improvement_eval":
                    self.last_meaningful_improvement_eval,
                "n_full_evals": self.n_full_evals,
                "best_n_met_now": self.best_n_met_seen,
                "best_worst_now": self.best_worst_seen,
                "criterion": "no increase in best specs-met AND no meaningful "
                             "improvement in best worst residual over the "
                             "window"}
