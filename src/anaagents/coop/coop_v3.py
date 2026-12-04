"""The AnaAgents cooperative loop: coalitions, negotiation, coalition-level BO and full-circuit BO."""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from anaagents.coop.budget import CoopLedger
from anaagents.coop import coop_adapt as ca
from anaagents.coop import coop_experience as cx
from anaagents.coop import coop_negotiate as cn
from anaagents.coop import coop_partition as cp
from anaagents.coop import coop_registry as creg
from anaagents.coop import coop_multicond as mc
from anaagents.coop import coop_selective as csel
from anaagents.coop import coop_specdelta as sd
from anaagents.coop import coop_stages as cs
from anaagents.coop.local_eval import BlockEvaluator, SweepBlockEvaluator
from anaagents.coop.restricted_eval import RestrictedAssembledEvaluator

PERTURB = 0.15
PREFERRED_FRAC = 0.70
SEP = "=" * 78


def _f(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x and not math.isinf(x) else None


def _deck_rows(deck) -> int:
    """How many rows will this deck's meas.csv have?"""
    try:
        txt = Path(deck).read_text()
    except OSError:
        return 1
    m = re.search(r"(?im)^\s*dowhile\s+\w+\s*<\s*(\d+)", txt)
    return int(m.group(1)) if m else 1


def mean_violation(spec, thr, direc) -> float:
    """The system objective: mean normalized spec violation (= -FoM)."""
    ps = []
    for s, t in thr.items():
        v = spec.get(s)
        if v is None or (isinstance(v, float) and v != v):
            ps.append(1.0)
            continue
        viol = (v - t) if direc[s] == "max" else (t - v)
        den = abs(v) + abs(t)
        ps.append(0.0 if den < 1e-30 else max(0.0, viol) / den)
    return sum(ps) / len(ps) if ps else 0.0


def n_met(spec, thr, direc) -> int:
    return sum(1 for s, t in thr.items()
               if spec.get(s) is not None
               and (spec[s] >= t if direc[s] == "min" else spec[s] <= t))


class FullBO:
    """The round-level VIEW of the one 54-D dataset."""

    def __init__(self, ev, thr, direc, ledger, say, backend,
                 credit_scalar=cs.NEG_FOM):
        if backend is None:
            raise ValueError(
                "AnaAgents requires the persistent Full BO backend "
                "(anaagents.coop.full_bo.PersistentFullBO); there is no fallback. "
                "Stage 7 IS the persistent 54-D optimizer.")
        self.ev, self.thr, self.direc = ev, thr, direc
        self.ledger, self.say = ledger, say
        self.backend = backend
        self.obs: List[Dict[str, Any]] = []
        self.resets = 0
        self.credit_scalar = credit_scalar
        self._tag = "full_bo"
        self._category = None
        backend.on_observe = self._absorb

    @staticmethod
    def key(x):
        return json.dumps({k: round(float(v), 12) for k, v in sorted(x.items())})

    @property
    def cache(self):
        """The backend's simulator cache -- there is only one."""
        return self.backend.cache

    def _absorb(self, obs, cache_hit):
        """Backend -> round view."""
        sp = obs.get("spec") or {}
        spec = {s: sp.get(s) for s in self.thr}
        self.obs.append({
            "x": dict(obs["x"]), "specs": spec,
            "n_met": n_met(spec, self.thr, self.direc),
            "mean_violation": mean_violation(spec, self.thr, self.direc),
            "iface": {q: v for q, v in sp.items() if q.startswith("_iface_")},
            "tag": obs.get("tag"), "cache_hit": bool(cache_hit),
            "eval_index": len(self.obs)})

    def observe(self, x, tag, category=None):
        """`category` declares which AES share this evaluation belongs to."""
        before = len(self.obs)
        o = self.backend.observe(x, tag, category=category)
        if o is None:
            k = self.key(x)
            return next((r for r in reversed(self.obs)
                         if self.key(r["x"]) == k), None)
        if len(self.obs) == before:
            self._absorb(o, False)
        return self.obs[-1]

    def advance(self, budget, label):
        """One persistent 54-D segment."""
        return self.backend.advance(int(budget), label)

    def incumbent(self):
        """The round's x_t, by whichever axis this arm is ordered on."""
        if not self.obs:
            return None
        if self.credit_scalar == cs.NEG_FOM:
            return min(self.obs, key=lambda o: o["mean_violation"])
        return max(self.obs, key=lambda o: (o["n_met"], -o["mean_violation"]))

    def state(self):
        inc = self.incumbent()
        segs = self.backend.segments
        return {"n_observations": len(self.obs),
                "cache_size": len(self.backend.cache),
                "resets": self.resets, "one_dataset": True,
                "backend": type(self.backend).__name__,
                "backend_n_full_evals": self.backend.n_full_evals,
                "backend_observations": len(self.backend.observations),
                "backend_dim": len(self.backend.bounds),
                "trust_region_persistent": self.backend.tr_state is not None,
                "segments": [{"label": s["label"], "new_evals": s["new_evals"],
                              "gp_train_size": s["gp_train_size"],
                              "n_bo_iters": s["n_bo_iters"],
                              "tr_continued": s["tr_continued"]}
                             for s in segs],
                "n_bo_iters_total": sum(int(s["n_bo_iters"] or 0) for s in segs),
                "tags": sorted({o["tag"] for o in self.obs}),
                "incumbent": None if not inc else
                {"eval_index": inc["eval_index"], "tag": inc["tag"],
                 "n_met": inc["n_met"],
                 "mean_violation": inc["mean_violation"]}}


class CoalitionEvaluator:
    """One coalition's local evaluator, with the boundary actually injected."""

    def __init__(self, blocks, prof, benchmark, outdir, ledger, say,
                 assembled_ev=None, frozen=None, expose_specs=(),
                 restricted_calls=8, observe=None):
        self.blocks = list(blocks)
        self.prof, self.benchmark = prof, benchmark
        self.outdir = Path(outdir)
        self.ledger, self.say = ledger, say
        self.drivers = creg.internal_drivers(benchmark)
        self.decks: Dict[str, Path] = {}
        self.plan: Dict[str, Any] = {}
        self.assembled_ev = assembled_ev
        self.frozen = frozen
        self.expose_specs = list(expose_specs)
        self.observe_fn = observe
        self.restricted_calls = int(restricted_calls)
        self.restricted: Dict[str, Any] = {}
        self.sweep: Dict[str, bool] = {}
        self.renames: Dict[str, Dict[str, str]] = {}
        rb = getattr(prof, "restricted_blocks", {}) or {}
        for b in self.blocks:
            self.renames[b] = (getattr(prof, "param_rename", {}) or {}).get(b) or {}
            base = prof.block_decks.get(b)
            if base is None:
                if b not in rb:
                    raise ValueError(
                        f"block {b!r} has neither a local deck nor a "
                        f"`restricted_blocks` entry; it cannot be evaluated")
                if assembled_ev is None or frozen is None:
                    raise ValueError(
                        f"block {b!r} is restricted ({rb[b]}) and needs the "
                        f"assembled evaluator plus a frozen operating point")
                self.restricted[b] = RestrictedAssembledEvaluator(
                    b, assembled_ev, list(getattr(self, "prof_params", {})
                                          .get(b, ()) or ()),
                    frozen, ledger, expose_specs=list(expose_specs),
                    max_calls=int(restricted_calls), tag="coop_local",
                    observe=observe, say=say)
                continue
            self.sweep[b] = _deck_rows(base) > 1

    def build(self, asm_iface: Dict[str, float],
              boundary: Dict[str, float], drop_uic: Dict[str, bool]) -> None:
        """Write one adapted deck per block for the CURRENT boundary values."""
        self.outdir.mkdir(parents=True, exist_ok=True)
        for b in self.blocks:
            base = self.prof.block_decks.get(b)
            if base is None:
                continue
            lines = Path(base).read_text().splitlines()
            report = {"block": b, "injections": [], "internal_sources": []}
            for node, driver in (self.drivers.get(b) or {}).items():
                val = boundary.get(node)
                if val is None:
                    continue
                tr = ca.replace_internal_source(lines, node, f"{node}_ext",
                                                float(val), driver)
                report["internal_sources"].append(
                    {k: tr[k] for k in ("node", "param", "value",
                                        "driver_element", "driver_found",
                                        "tradeoff")})
            inj = self.prof.injection.get(b)
            for q, val in sorted(boundary.items()):
                params = []
                if inj and inj[0] and inj[1] and q in str(inj[1]):
                    params.append(inj[0])
                for i in creg.REGISTRY[self.benchmark]["interfaces"]:
                    if i["consumer"] == b and i["quantity"] == q and \
                            i["consumer_inject_param"]:
                        params.append(i["consumer_inject_param"])
                for p in dict.fromkeys(params):
                    e = ca.set_param(lines, p, float(val))
                    report["injections"].append({**e, "quantity": q})
            if drop_uic.get(b):
                report["uic"] = ca.drop_uic(lines)
            dst = self.outdir / f"{b}_coop.cir"
            dst.write_text("\n".join(lines) + "\n")
            self.decks[b] = dst
            self.plan[b] = report

    def raw(self, block: str, params: Dict[str, float]) -> Dict[str, float]:
        rev = self.restricted.get(block)
        if rev is not None:
            rev.owned = list(self.prof_params.get(block, rev.owned))
            return rev.evaluate(params, None)
        base = self.prof.block_decks[block]
        d = self.decks.get(block) or base
        cls = SweepBlockEvaluator if self.sweep.get(block) else BlockEvaluator
        m = cls(block, base, d if d != base else None,
                param_rename=self.renames.get(block) or {}).evaluate(params,
                                                                     None)
        self.ledger.charge_block(block, category=CoopLedger.AGENT_LOCAL)
        return m

    def metric(self, metric_row: Dict[str, Any], raw: Dict[str, float],
               boundary: Dict[str, float]) -> Dict[str, Any]:
        """The metric's value, recomputed from the boundary when it depends on one."""
        lk = metric_row["local_key"]
        v = _f(raw.get(lk))
        dep = metric_row.get("depends_on_boundary") or []
        if not dep:
            return {"value": v, "source": "deck column", "recomputed": False,
                    "boundary_used": {}}
        used = {q: _f(boundary.get(q)) for q in dep}
        if any(x is None for x in used.values()) or v is None:
            return {"value": v, "source": "deck column (boundary missing)",
                    "recomputed": False, "boundary_used": used}
        name = metric_row["name"]
        if name.endswith("reference_accuracy"):
            base = _f(raw.get("refss"))
            vr = used.get("vreg")
            if base is None or vr is None:
                return {"value": v, "source": "deck column", "recomputed": False,
                        "boundary_used": used}
            return {"value": abs(base - 0.5 * vr), "recomputed": True,
                    "source": "abs(refss - 0.5*vreg_in)",
                    "deck_column_value": v, "boundary_used": used}
        if name.endswith(".dnl"):
            base = _f(raw.get("res"))
            vf = used.get("vref")
            if base is None or vf is None:
                return {"value": v, "source": "deck column", "recomputed": False,
                        "boundary_used": used}
            return {"value": abs(base - 0.5 * vf), "recomputed": True,
                    "source": "abs(res - 0.5*vref_in)",
                    "deck_column_value": v, "boundary_used": used}
        return {"value": v, "source": "deck column", "recomputed": False,
                "boundary_used": used}


def score_coalition(ev: "CoalitionEvaluator", blocks, active_rows, contracts,
                    params, boundary, ledger, conditions=None,
                    coalition_contracts=False) -> Dict[str, Any]:
    """J for one coalition: active local metrics + AGREED outgoing contracts."""
    raws = {b: ev.raw(b, {p: float(params[p]) for p in ev.prof_params[b]})
            for b in blocks
            if b in ev.decks or b in ev.prof.block_decks or b in ev.restricted}
    terms: List[Dict[str, Any]] = []
    if conditions:
        from anaagents.coop.profiles import CONVERSIONS
        from anaagents.coop import coop_multicond as mc
        for c in conditions:
            b = c.get("block")
            rb = raws.get(b) or {}
            used = None
            raw = None
            for k in (c.get("local_keys") or [c.get("local_metric")]):
                if k in rb and rb[k] is not None:
                    raw, used = rb[k], k
                    break
            conv = CONVERSIONS.get(c.get("conversion", "identity"),
                                   CONVERSIONS["identity"])
            val = None if raw is None else conv(float(raw))
            t = mc.condition_term(val, c.get("threshold"), c.get("direction"))
            terms.append({"metric": c["spec"], "local_key": c.get("local_metric"),
                          "unit": None, "direction": c.get("direction"),
                          "value": t["value"], "recomputed": False,
                          "value_source": (f"local {b}.{used} -> "
                                           f"{c.get('conversion')}" if used else
                                           f"local {b}: none of "
                                           f"{c.get('local_keys')} was measured"),
                          "local_key_used": used,
                          "boundary_used": None, "use": "constraint",
                          "threshold": c.get("threshold"), "term": t["term"],
                          "met": t.get("met"), "condition_source": c.get("source"),
                          "block": b, "rel_err": c.get("rel_err"),
                          "grade": c.get("grade")})
        if coalition_contracts:
            for c in contracts:
                if c.get("status") != cn.AGREED or c.get("producer") not in blocks:
                    continue
                lk, b = c.get("producer_local_key"), c.get("producer")
                v = _f((raws.get(b) or {}).get(lk))
                lo, hi = _f(c.get("low")), _f(c.get("high"))
                span = abs((hi or 0) - (lo or 0)) or max(abs(hi or 1), 1e-12)
                raw_t = 1.0 if v is None else (
                    (lo - v) / span if lo is not None and v < lo else
                    (v - hi) / span if hi is not None and v > hi else 0.0)
                t = raw_t / (1.0 + raw_t)
                terms.append({"metric": f"contract {c['interface']}",
                              "local_key": lk, "unit": c.get("unit"),
                              "direction": None, "value": v, "low": lo,
                              "high": hi, "use": "constraint", "term": t,
                              "raw_term": raw_t, "bounded": True,
                              "recomputed": False, "role": "contract",
                              "value_source": "deck column",
                              "why": "AGREED outgoing interface contract"})
        if any(c.get("role", "responsibility") != "guard" for c in conditions):
            return {"J": float(sum(x["term"] for x in terms)), "terms": terms,
                    "n_terms": len(terms), "raws": raws}
    for m in active_rows:
        b = m["block"]
        if b not in raws:
            continue
        got = ev.metric(m, raws[b], boundary)
        v = got["value"]
        use = creg.objective_use(m, None)
        row = {"metric": m["name"], "local_key": m["local_key"],
               "unit": m["unit"], "direction": m["direction"],
               "value": v, "recomputed": got["recomputed"],
               "value_source": got["source"],
               "boundary_used": got["boundary_used"], "use": use["use"]}
        if v is None:
            row["term"] = 1.0
            row["why"] = "no finite value from the adapted deck"
        elif use["use"] == "constraint":
            thr = _f(use.get("threshold"))
            viol = (v - thr) if m["direction"] == "max" else (thr - v)
            den = abs(v) + abs(thr)
            row["term"] = 0.0 if den < 1e-30 else max(0.0, viol) / den
            row["threshold"] = thr
        elif use["use"] == "performance_objective":
            a = abs(v)
            row["term"] = (a / (1.0 + a) if m["direction"] == "max"
                           else 1.0 / (1.0 + a))
            row["note"] = ("no threshold exists; pushed in its declared "
                           "direction with a bounded term")
        else:
            row["term"] = 0.0
            row["note"] = "observable only; not optimised"
        terms.append(row)
    for c in contracts:
        if c.get("status") != cn.AGREED or c.get("producer") not in blocks:
            continue
        lk = c.get("producer_local_key")
        b = c.get("producer")
        v = _f((raws.get(b) or {}).get(lk))
        lo, hi = _f(c.get("low")), _f(c.get("high"))
        span = abs((hi or 0) - (lo or 0)) or max(abs(hi or 1), 1e-12)
        t = 1.0 if v is None else (
            (lo - v) / span if lo is not None and v < lo else
            (v - hi) / span if hi is not None and v > hi else 0.0)
        terms.append({"metric": f"contract {c['interface']}",
                      "local_key": lk, "unit": c.get("unit"),
                      "direction": None, "value": v, "low": lo, "high": hi,
                      "use": "constraint", "term": t, "recomputed": False,
                      "value_source": "deck column",
                      "why": "AGREED outgoing interface contract"})
    return {"J": float(sum(t["term"] for t in terms)), "terms": terms,
            "n_terms": len(terms), "raws": raws}


def local_bo(ev, blocks, active_rows, contracts, x_before, bounds, boundary,
             n_evals, ledger, say, seed=0, exp=None, rnd=0, partition=(),
             conditions=None, coalition_contracts=False):
    """Per-coalition search over the FULL legal domain, 70/30 initialised."""
    rng = random.Random(seed)
    owned = [p for b in blocks for p in ev.prof_params[b]]
    base = {p: float(x_before[p]) for p in owned}
    pref = ev.preferred.get("+".join(blocks), {})
    n_pref = int(round(PREFERRED_FRAC * n_evals))
    plan = ["preferred"] * n_pref + ["global"] * (n_evals - n_pref)
    names = [m["name"] for m in active_rows]

    def _log(cand, s, source):
        if exp is None:
            return
        for b in blocks:
            exp.record_local_sample(
                round=rnd, members=blocks, block=b, partition=partition,
                simulation_id=None,
                x_local={p: float(cand[p]) for p in ev.prof_params.get(b, ())
                         if p in cand},
                boundary_context=boundary, active_metrics=names,
                raw_local_metrics=(s.get("raws") or {}).get(b) or {},
                local_objective_terms=[t for t in s["terms"]
                                       if str(t.get("metric", "")).startswith(b)
                                       or t.get("local_key") in
                                       ((s.get("raws") or {}).get(b) or {})],
                J_local=s["J"], source=source)

    s0 = score_coalition(ev, blocks, active_rows, contracts,
                         {**x_before, **base}, boundary, ledger,
                         conditions=conditions,
                         coalition_contracts=coalition_contracts)
    _log(base, s0, "incumbent_seed")
    best_x, best_j, trace = dict(base), s0["J"], []
    best_terms, best_raws = list(s0["terms"]), dict(s0.get("raws") or {})
    used = {"preferred": 0, "global": 0}
    for i, mode in enumerate(plan):
        cand = dict(base)
        for p in owned:
            lo, hi = bounds[p]
            if mode == "preferred" and p in pref:
                a, b_ = max(lo, pref[p][0]), min(hi, pref[p][1])
                cand[p] = float(rng.uniform(a, b_)) if a < b_ else base[p]
            elif rng.random() < 0.5:
                cand[p] = float(min(hi, max(lo,
                                            base[p] * rng.uniform(0.7, 1.4))))
        if ledger.stop_local_work():
            trace.append("stopped: local-work cap reached")
            break
        try:
            s = score_coalition(ev, blocks, active_rows, contracts,
                                {**x_before, **cand}, boundary, ledger,
                                conditions=conditions,
                                coalition_contracts=coalition_contracts)
        except Exception as exc:
            trace.append(f"eval{i} failed: {type(exc).__name__}: {exc}")
            continue
        used[mode] += 1
        trace.append(f"eval{i} ({mode}): J_local={s['J']:.6g}")
        _log(cand, s, "preferred_init" if mode == "preferred"
             else "global_init")
        if s["J"] < best_j:
            best_j, best_x = s["J"], cand
            best_terms, best_raws = list(s["terms"]), dict(s.get("raws") or {})
    if exp is not None:
        exp.mark_local_best(rnd, blocks, best_x)
    changed = sum(1 for p in owned if abs(best_x[p] - base[p]) > 0)
    st = cs.local_bo_run_status("+".join(blocks), s0["n_terms"], s0["J"],
                                best_j, sum(used.values()), changed,
                                has_semantic_interface=True)
    return {"coalition": "+".join(blocks), "blocks": list(blocks),
            "dim": len(owned),
            "J_local_before": s0["J"], "J_local_after": best_j,
            "delta_J_local": best_j - s0["J"],
            "j_before": s0["J"], "j_after": best_j,
            "terms_before": s0["terms"],
            "terms_after": best_terms, "raws_after": best_raws,
            "raws_before": dict(s0.get("raws") or {}),
            "best_x": best_x,
            "n_params_changed": changed, "trace": trace,
            "init": {"preferred_samples": used["preferred"],
                     "global_samples": used["global"],
                     "preferred_fraction": PREFERRED_FRAC,
                     "full_legal_domain_retained": True,
                     "preferred_region_is_hard_bound": False},
            "status": st}


def characterise_and_negotiate(evs, split, registry_ifaces, partition, x, bounds,
                               asm_iface, boundary, active, ledger, logger,
                               evidence, say, rounds=2) -> List[Dict[str, Any]]:
    """Ground every interface number in a simulation this round performed."""
    states: List[Dict[str, Any]] = []
    seen = set()
    for lbl, sides in split["by_coalition"].items():
        for f in sides["outgoing"]:
            k = (f["producer"], f["consumer"], f["quantity"])
            if k in seen:
                continue
            seen.add(k)
            pb, cb = f["producer"], f["consumer"]
            pgrp = cp.coalition_of(pb, partition) or [pb]
            cgrp = cp.coalition_of(cb, partition) or [cb]
            say(f"  --- {f['quantity']}: {cp.label(pgrp)} -> {cp.label(cgrp)}")
            cap = req = None
            cur = _f(asm_iface.get(f["assembled_key"])) if f.get("assembled_key") else None
            if cur is None:
                st = cn.reconcile(f"{pb}->{cb}", f["quantity"], None, None)
                st.update({"producer": pb, "consumer": cb,
                           "producer_local_key": f.get("producer_local_key"),
                           "unit": f.get("unit"),
                           "consumer_injectable":
                               bool(f.get("consumer_inject_param")),
                           "negotiability": (
                               "NUMERIC_CONTRACT_POSSIBLE"
                               if f.get("consumer_inject_param") else
                               "OBSERVATION_ONLY_NON_INJECTABLE"),
                           "why": "no assembled observable to ground either side"})
                states.append(st)
                say(f"      {st['status']} -- {st['why']}")
                continue

            pev = evs.get(cp.label(pgrp))
            plk = f.get("producer_local_key")
            if plk and pev is not None and pb in pev.decks:
                ev = pev
                owned = ev.prof_params[pb]
                basep = {p: float(x[p]) for p in owned}
                raw = ev.raw(pb, basep)
                sid = evidence.record(pb, f["quantity"], raw.get(plk), basep,
                                      "baseline", {})
                sids = [sid]
                say(f"      {sid} baseline {f['quantity']}={raw.get(plk)}")
                picks = _ask_producer(logger, pb, f, owned, bounds, basep,
                                      raw.get(plk), say)
                for e in picks:
                    p = e["parameter"]
                    lo, hi = bounds[p]
                    step = PERTURB * (hi - lo)
                    nv = float(min(hi, max(lo, basep[p] +
                                           (step if e["direction"].startswith("inc")
                                            else -step))))
                    if ledger.stop_local_work():
                        say("      local-work cap reached; stopping producer probes")
                        break
                    cand = {**basep, p: nv}
                    r2 = ev.raw(pb, cand)
                    s2 = evidence.record(pb, f["quantity"], r2.get(plk), cand,
                                         f"{p} {e['direction']}", {})
                    sids.append(s2)
                    say(f"      {s2} {p} -> {nv:.6g}  {f['quantity']}="
                        f"{r2.get(plk)}   why: {e['why'][:60]}")
                cap = cn.observed_capability(evidence, pb, f["quantity"], sids)
                if cap:
                    say(f"      observed_capability = [{cap['observed_low']:.6g}, "
                        f"{cap['observed_high']:.6g}] from {cap['evidence_ids']}")

            cev = evs.get(cp.label(cgrp)) or evs.get(cp.label(pgrp))
            crows = [m for m in active.get(cp.label(cgrp), [])
                     if m["block"] == cb and m["direction"] in ("min", "max")]
            injectable = bool(f.get("consumer_inject_param"))
            if not injectable:
                say(f"      consumer {cb} has no injection parameter for "
                    f"{f['quantity']}: OBSERVATION_ONLY, consumer side not "
                    f"characterised (no numeric contract is possible)")
            if crows and cev is not None and injectable:
                tgt = crows[0]
                resid, csids = {}, []
                for label, vv in (("low", cur * 0.90), ("current", cur),
                                  ("high", cur * 1.10)):
                    if ledger.stop_local_work():
                        say("      local-work cap reached; stopping consumer sweep")
                        break
                    sub = CoalitionEvaluator(cgrp, cev.prof, cev.benchmark,
                                             cev.outdir /
                                             f"cons_{cb}_{f['quantity']}_{label}",
                                             ledger, say,
                                             assembled_ev=getattr(cev, "assembled_ev", None),
                                             frozen=getattr(cev, "frozen", None),
                                             expose_specs=getattr(cev, "expose_specs", ()),
                                             observe=getattr(cev, "observe_fn", None))
                    sub.prof_params = cev.prof_params
                    sub.preferred = {}
                    sub.build(asm_iface, {**boundary, f["quantity"]: vv},
                              {b: False for b in cgrp})
                    r = sub.raw(cb, {p: float(x[p]) for p in cev.prof_params[cb]})
                    got = sub.metric(tgt, r, {**boundary, f["quantity"]: vv})
                    sid = evidence.record(cb, tgt["local_key"], got["value"],
                                          {}, f"{f['quantity']} {label}",
                                          {f["quantity"]: vv})
                    csids.append(sid)
                    resid[sid] = got["value"]
                    say(f"      {sid} {f['quantity']}={vv:.6g} ({label})  "
                        f"{tgt['name']}={got['value']}  "
                        f"recomputed={got['recomputed']}")
                if resid:
                    good = (min if tgt["direction"] == "max" else max)(
                        resid, key=lambda s: resid[s] if resid[s] is not None
                        else (1e30 if tgt["direction"] == "max" else -1e30))
                    inj = [evidence.rows[s]["boundary"].get(f["quantity"])
                           for s in resid]
                    req = {"low": min(inj), "high": max(inj),
                           "evidence_ids": csids,
                           "best_sim": good, "best_value": resid[good],
                           "best_injected":
                               evidence.rows[good]["boundary"].get(f["quantity"]),
                           "basis": (f"span of injected values measured; the "
                                     f"best {tgt['name']} was at "
                                     f"{evidence.rows[good]['boundary'].get(f['quantity'])}"),
                           "direction_evidence": ("from the measured metric, "
                                                  "not from response magnitude")}
                    bi = req["best_injected"]
                    req["low"] = req["high"] = bi
                    say(f"      acceptable_range = [{bi:.6g}, {bi:.6g}] "
                        f"({req['basis'][:70]})")
            st = cn.reconcile(f"{pb}->{cb}", f["quantity"], cap, req, 1)
            st.update({"producer": pb, "consumer": cb,
                       "producer_local_key": plk, "unit": f.get("unit"),
                       "producer_coalition": cp.label(pgrp),
                       "consumer_coalition": cp.label(cgrp),
                       "consumer_injectable": injectable,
                       "negotiability": (
                           "NUMERIC_CONTRACT_POSSIBLE" if injectable else
                           "OBSERVATION_ONLY_NON_INJECTABLE")})
            if not injectable:
                st["why"] = ("the consumer deck has no parameter that accepts "
                             "this quantity, so no numeric REQUEST/CAPABILITY "
                             "contract is possible; the quantity is observed "
                             "and reported only")
            st["round_plan"] = cn.round_plan(st, 1)
            states.append(st)
            say(f"      ROUND 1 {st['status']}  low={st['low']} high={st['high']}"
                f"  gap={st['gap']}  constrainable={st['constrainable']}")
    return states


def _ask_producer(logger, block, iface, owned, bounds, base, v0, say):
    bl = "\n".join(f"    {p:14s} legal [{bounds[p][0]:.6g}, {bounds[p][1]:.6g}]"
                   f"  now={base[p]:.6g}" for p in owned)
    prompt = f"""You are the BLOCK AGENT for `{block}`.

You PRODUCE the interface quantity `{iface['quantity']}`. Your local evaluator
measures it as {v0} at the current sizing.

Choose at most three experiments: which of YOUR OWN parameters to perturb, in
which direction, and why that direction should move {iface['quantity']}.

YOUR SIZING PARAMETERS:
{bl}

RULES
  * you choose the parameter and the direction; the framework fixes the
    magnitude ({PERTURB:.0%} of the legal span) and clips to the legal range;
  * do NOT state any numeric range for {iface['quantity']} -- you have not
    measured it yet, and the range is computed from the simulations.

Answer with JSON only:
{{"experiments": [{{"parameter": "...", "direction": "increase"|"decrease",
   "why": "one sentence"}}]}}
"""
    r = logger.call("block", prompt, block=block, phase="producer_experiments")
    par = r.get("parsed") if isinstance(r.get("parsed"), dict) else {}
    picks = [{"parameter": e["parameter"],
              "direction": str(e.get("direction", "increase")),
              "why": str(e.get("why", ""))[:160]}
             for e in (par.get("experiments") or [])
             if isinstance(e, dict) and e.get("parameter") in owned][:3]
    if not picks:
        wide = sorted(owned, key=lambda p: -(bounds[p][1] - bounds[p][0]))[:2]
        picks = [{"parameter": p, "direction": d,
                  "why": "framework fallback: the agent returned nothing usable"}
                 for p, d in zip(wide, ("increase", "decrease"))]
        say("      (agent gave no usable experiment; framework fallback)")
    return picks


def ask_active_metrics(logger, verified, partition, failing, aspec, thr, direc,
                       say) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The Coordinator picks WHICH measurable metrics matter this round."""
    lines = []
    for g in partition:
        lbl = cp.label(g)
        cands = creg.candidates(verified, g)
        lines.append(f"  coalition {lbl}:")
        for c in cands:
            lines.append(
                f"    {c['name']:28s} {str(c['unit']):13s} "
                f"direction={str(c['direction']):4s} role={c['role']}"
                + (f"  needs boundary {c['depends_on_boundary']}"
                   if c["depends_on_boundary"] else ""))
    fs = "\n".join(f"    {s:22s} measured {aspec.get(s)}  needs "
                   f"{'>=' if direc[s] == 'min' else '<='} {thr[s]}"
                   for s in failing)
    prompt = f"""You are the COORDINATOR of a cooperative analog-sizing team.

Every block is optimising this round. For EACH coalition below, choose which of
its MEASURABLE local metrics to make the active local objective now.

MEASURABLE LOCAL METRICS (this is the complete list; nothing else exists):
{chr(10).join(lines)}

TOP-LEVEL SPECS CURRENTLY FAILING on the full circuit:
{fs}

RULES
  * choose only names from the list above; you may use the short form
    (`load_reg`) when it is unambiguous inside that coalition;
  * do NOT invent a metric name;
  * do NOT supply a threshold or target for any metric. You decide WHICH metric
    matters. A target comes from the metric's own stated requirement or from an
    interface negotiation with another coalition;
  * a metric with no threshold is still useful: it is pushed in its declared
    direction.

Answer with JSON only:
{{"selection": {{"<coalition label>": [{{"metric": "...",
    "reason": "one sentence"}}]}}}}
"""
    t0 = time.time()
    r = logger.call("coordinator", prompt, phase="active_metric_selection")
    par = r.get("parsed") if isinstance(r.get("parsed"), dict) else {}
    sel = par.get("selection") or {}
    v = creg.validate_selection(verified, sel,
                                labels=[cp.label(g) for g in partition])
    say(f"  LLM gpt-oss:120b {time.time()-t0:.1f}s  parsed="
        f"{'yes' if par else 'NO'}")
    for lbl, rows in v["active"].items():
        say(f"    {lbl:20s} active={[x['name'] for x in rows]}")
    for rj in v["rejected"]:
        say(f"    REJECTED {rj['coalition']:18s} {rj['rule']:22s} "
            f"{rj['reason'][:70]}")
    for g in partition:
        lbl = cp.label(g)
        if v["active"].get(lbl):
            continue
        fallback = [c for c in creg.candidates(verified, g)
                    if c["direction"] in ("min", "max")]
        v["active"][lbl] = fallback
        say(f"    {lbl:20s} the Coordinator selected nothing usable; falling "
            f"back to all {len(fallback)} directional metrics so this "
            f"coalition still has an objective")
    return v, {"prompt": prompt, "response": r.get("text"), "parsed": par}


def ask_responsibility_specs(logger, partition, prof, bp, thr, direc, aspec,
                             failing, verified, rounds, say, rnd,
                             bottleneck=False, local_values=None,
                             blocks_all=(), guard_satisfied=False,
                             guard_capability=False):
    """Which GLOBAL specs is each coalition responsible for this round?"""
    labels = [cp.label(g) for g in partition]
    lv = dict(local_values or {})
    ball = list(blocks_all) or list(prof.chain)
    status = mc.spec_status(thr, direc, aspec)
    bn = {s: mc.bottleneck(s, direc.get(s), lv, prof, ball) for s in thr}
    spec_rows = []
    for s in thr:
        st, b = status[s], bn[s]
        row = (f"    {s:22s} {'>=' if direc[s] == 'min' else '<='} {thr[s]}"
               f"   now {aspec.get(s)}   {st['status']}")
        if bottleneck and b["kind"] == mc.AGG_WORST_OF_BLOCKS:
            row += (f"\n        aggregate over {b['owners']} (global value = "
                    f"the worst of them); measured locally {b['values']}"
                    f" -> CURRENT BOTTLENECK {b['bottleneck'] or 'unknown'}")
        spec_rows.append(row)
    lines = []
    for g in partition:
        lbl = cp.label(g)
        links = mc.local_links(prof, list(g))
        moved = mc.measured_effects(rounds, list(g))
        owned = sorted({p for b in g for p in bp.get(b, ())})
        prev = []
        for r in (rounds or ())[-2:]:
            eff = (r.get("system_spec_effects") or {}).get(lbl)
            if isinstance(eff, dict):
                imp = [k for k, e in eff.items()
                       if isinstance(e, dict) and e.get("effect") == "IMPROVED"]
                deg = [k for k, e in eff.items()
                       if isinstance(e, dict) and e.get("effect") == "DEGRADED"]
                prev.append(f"round {r.get('round')}: improved {imp}, degraded {deg}")
        lines.append(
            f"  [{lbl}]  blocks {list(g)}  owns {len(owned)} parameters\n"
            f"      specs a member can MEASURE locally (validated links): "
            f"{ {k: [(v['block'], v['local_metric'], v['grade']) for v in vs] for k, vs in links.items()} }\n"
            f"      specs these blocks were MEASURED to move in the assembled "
            f"circuit before: {sorted(moved) or 'none yet'}\n"
            f"      its own earlier per-spec effects: {prev or ['none yet']}")
    ifaces = [f"{i['producer']}->{i['consumer']} ({i['quantity']})"
              for i in verified.get("interfaces") or ()]
    _q = ("Which of the CURRENTLY FAILING global specs is this coalition "
          "PRESENTLY RESPONSIBLE for improving?" if bottleneck else
          "Which global specs is this coalition responsible for?")
    _rule_bn = """  * CAPABILITY IS NOT RESPONSIBILITY. "this coalition can move spec s" does
    NOT mean "this coalition should optimise s now". For a spec aggregated
    over several blocks (marked above), the assembled value is set by the
    WORST contributor, so only the block(s) currently limiting it can improve
    it -- giving the same spec to every capable coalition spends three Local
    BO budgets to move one number. Each proposed spec needs ONE of:
        1. DIRECT                  this coalition is its only producer;
        2. CURRENT_BOTTLENECK      the measurements above name a member as the
                                   current limiter of that aggregate spec;
        3. MEASURED_SYSTEM_EFFECT  an earlier round measured this coalition's
                                   patch improving that same, still-failing
                                   spec in the assembled circuit;
  * do NOT propose a spec that already PASSES -- responsibility is for what is
    failing NOW. Responsibility moves between rounds: when the current limiter
    improves past another block, that other block becomes responsible;
""" if bottleneck else """  * a coalition is responsible for a spec when its own parameters can
    meaningfully move that spec -- prefer specs a member can measure locally,
    and specs these blocks were already MEASURED to move;
"""
    prompt = f"""You are the COORDINATOR of a cooperative analog-sizing team,
round {rnd}. {_q.replace('this coalition', 'Each coalition')}
Its Local BO will then minimise the JOINT violation of those specs instead of
one local metric.

GLOBAL SPECIFICATIONS (the complete list; thresholds are fixed by the benchmark
and you may not change or invent one):
{chr(10).join(spec_rows)}

CURRENTLY FAILING: {failing or '(none)'}

INTERFACES (producer -> consumer): {ifaces or '(none)'}

COALITIONS OF THIS ROUND:
{chr(10).join(lines)}

RULES
  * choose ONLY from the global spec names listed above;
{_rule_bn}
  * do NOT give every coalition every spec. A responsibility set that covers
    the whole spec list turns the Local BO into a second Full BO and defeats
    the decomposition. Keep each set to the specs that coalition really owns;
  * a spec may be shared by two coalitions when both genuinely affect it;
  * if an earlier round shows this coalition improved spec A while degrading
    spec B, consider making it responsible for BOTH, so the next patch has to
    pay for its own damage;
  * do NOT state thresholds, targets or directions -- they are already fixed.

Answer with JSON only:
{{"responsibility": {{"<coalition label>": ["<spec name>", ...]}},
  "reason": {{"<coalition label>": "one sentence"}}}}"""
    t0 = time.time()
    r = logger.call("coordinator", prompt, phase="responsibility_specs")
    par = r.get("parsed") if isinstance(r.get("parsed"), dict) else {}
    props = par.get("responsibility") or {}
    reasons = par.get("reason") or {}
    out = {}
    say(f"  LLM gpt-oss:120b {time.time()-t0:.1f}s  parsed={'yes' if par else 'NO'}")
    for g in partition:
        lbl = cp.label(g)
        key = next((k for k in props
                    if creg.normalize_coalition_key(k, labels)["label"] == lbl),
                   None)
        proposed = [str(x) for x in (props.get(key) or [])] if key else []
        if bottleneck:
            v = mc.validate_responsibility(
                proposed, prof=prof, blocks=list(g), blocks_all=ball,
                rounds=rounds, target_specs=thr, spec_dir=direc,
                assembled=aspec, local_values=lv)
        else:
            v = mc.validate(proposed, prof=prof, blocks=list(g), rounds=rounds,
                            target_specs=thr)
        conds = mc.conditions(v["validated"], target_specs=thr, spec_dir=direc)
        guards = (mc.guard_conditions(
            prof, list(g), target_specs=thr, spec_dir=direc, assembled=aspec,
            exclude=[c["spec"] for c in conds],
            include_failing=bool(guard_capability))
            if guard_satisfied else [])
        out[lbl] = {"proposed": proposed, "validated": [x["spec"] for x in v["validated"]],
                    "validated_detail": v["validated"], "rejected": v["rejected"],
                    "conditions": conds + guards,
                    "responsibility_conditions": conds, "guard_conditions": guards,
                    "available_local": v["available_local"],
                    "moved_before": v["moved_before"],
                    "reason": reasons.get(key) if key else None,
                    "capability": sorted(mc.local_links(prof, list(g))),
                    "bottleneck_mode": bool(bottleneck),
                    "guard_mode": bool(guard_satisfied),
                    "fallback_single_metric": not (conds or guards)}
        say(f"    {lbl:22s} capability {sorted(mc.local_links(prof, list(g)))}")
        say(f"        proposed  {proposed or '(none)'}")
        say(f"        validated {[x['spec'] for x in v['validated']] or '(none)'}"
            + ("  -> no responsibility spec: keeps the guards and falls back to "
               "the single active metric" if not conds else ""))
        for kp in v["validated"]:
            say(f"        responsibility {kp['spec']:20s} "
                f"[{kp.get('why', mc.DIRECT)}] {kp.get('why_detail') or ''}")
        for rj in v["rejected"]:
            say(f"        excluded {rj['spec']:20s} [{rj['rule']}] {rj['reason'][:110]}")
        for c in conds + guards:
            say(f"        {c.get('role', 'responsibility')[:5]:5s} condition "
                f"{c['spec']:20s} {c['direction']} {c['threshold']}"
                f"  <- {c['block']}.{c['local_metric']} ({c['conversion']}, "
                f"rel_err {c['rel_err']}, {c['grade']})")
        if guard_satisfied:
            say(f"        guards ({'all capability' if guard_capability else 'pass now'}) "
                f"{[c['spec'] for c in guards] or '(none)'}")
    return out, {"prompt": prompt, "response": r.get("text"), "parsed": par}


def ask_local_bo_decisions(logger, partition, active, failing, aspec, thr,
                           direc, hists, costs, say, rnd):
    """Round >= 2: RUN or SKIP a Local BO per coalition, with evidence."""
    labels = [cp.label(g) for g in partition]

    def _sec(lbl):
        h = hists.get(lbl) or {}
        c = costs.get(lbl) or {}
        rows = (h.get("rows") or [])[-4:]
        hist_txt = "\n".join(
            f"        round {r['round']} as [{r['coalition']}]"
            f"{' (SAME grouping)' if r['exact'] else ' (different grouping)'}: "
            f"V_standalone={r['V_standalone']}, case={r['diagnostic_case']}, "
            f"local_improved={r['local_improved']}, "
            f"n_params_changed={r['n_params_changed']}, "
            f"metrics={r['active_metrics']}, "
            f"improved_specs={r['improved_specs']}, "
            f"degraded_specs={r['degraded_specs']}"
            for r in rows) or "        (never evaluated)"
        return (
            f"    [{lbl}]  active metrics: "
            f"{[m['name'] for m in active.get(lbl, [])] or 'none'}\n"
            f"      a RUN would spend {c.get('total_aes')} AES "
            f"({c.get('local_aes')} local + {c.get('standalone_aes')} "
            f"standalone)\n"
            f"      new grouping: {h.get('new_grouping')}   "
            f"ever_positive: {h.get('ever_positive')}   "
            f"ever_tradeoff: {h.get('ever_tradeoff')}   "
            f"ever_mismatch: {h.get('ever_mismatch')}\n"
            f"      nonpositive with THIS grouping: "
            f"{h.get('repeated_nonpositive_same_grouping')}   "
            f"no parameter movement last time: "
            f"{h.get('no_parameter_movement_last_time')}\n"
            f"      boundary changed since it was last searched: "
            f"{h.get('boundary_changed')}  rel_delta="
            f"{h.get('boundary_rel_delta')}\n"
            f"      measured history:\n{hist_txt}")

    prompt = f"""You are the Coordinator of a cooperative analog sizing run,
round {rnd}. The partition and the active metrics for this round are already
fixed. Decide, for EACH coalition, whether to spend a Local BO on it now.

CURRENT FAILING SYSTEM SPECS: {failing or '(none)'}
CURRENT SYSTEM SPEC VALUES vs THRESHOLDS:
{chr(10).join(f"    {s:22s} {aspec.get(s)}  {direc[s]} {thr[s]}" for s in thr)}

COALITIONS OF THIS ROUND:
{chr(10).join(_sec(l) for l in labels)}

RUN is justified by any ONE of:
  A POSITIVE HISTORY -- this coalition or a member block once produced
    V_standalone > 0, i.e. a measured full-system improvement.
  B CROSS_SPEC_TRADEOFF -- the intended system behaviour did improve and other
    specs degraded, so the local direction is system-useful and compensation
    is worth attempting.
  C LOCAL_SYSTEM_MISMATCH WITH CHANGED CONTEXT -- it was a mismatch before,
    but the coalition composition, the boundary/interface condition or the
    active metric has materially changed, or the problematic boundary is now
    internal to the coalition.
  D CURRENT REPAIR OPPORTUNITY -- a measurable local metric is tied to a spec
    that is failing NOW and you can state a concrete repair hypothesis.
  E NEW COALITION -- this grouping has not been evaluated and the reason it
    was formed is a measured tradeoff, interface mismatch or compensation need.

SKIP is allowed only when:
  A the last Local BO moved NO parameters and metric/context/coalition are
    effectively unchanged;
  B the same coalition with the same active metric and a similar boundary was
    repeatedly V_standalone <= 0 and there is no new system-level evidence;
  C no measurable local opportunity is tied to a currently failing spec and
    there is no positive / tradeoff / mismatch-repair evidence in its history;
  D the last intervention was UNRESOLVED and this round brings no new context,
    interface or metric evidence.

A SKIP is NOT a blacklist. It becomes a RUN again as soon as x_t, the
partition, the active metric, the boundary context, the failing specs or the
intervention history changes.

The diagnostic case is EVIDENCE, not a rule. Do not map POSITIVE -> RUN and
UNRESOLVED -> SKIP mechanically. UNRESOLVED with new context can be a RUN;
POSITIVE whose failure is already fixed and has no new repair target can be a
SKIP. LOCAL_SYSTEM_MISMATCH means the local direction is not yet trustworthy --
RUN it only if the fidelity problem itself is being addressed.
CROSS_SPEC_TRADEOFF is strong RUN evidence for compensation.

Answer with JSON only:
{{"decisions": [
   {{"coalition": ["block", ...],
     "local_bo_decision": "RUN" or "SKIP",
     "evidence": ["specific measured evidence, quoting a stored quantity"],
     "reason": "..."}}
 ]}}

The evidence MUST name something measured for that coalition: a previous
V_standalone value, a diagnostic_case, an improved or degraded system spec, a
threshold crossing, prior local parameter movement, an interface/boundary
state, what did or did not change, or a currently failing spec. A reason that
only says "not promising", "low priority" or "negative before" is rejected and
the coalition is RUN anyway."""
    t0 = time.time()
    r = logger.call("coordinator", prompt, phase="local_bo_decision")
    par = r.get("parsed") if isinstance(r.get("parsed"), dict) else None
    failed = par is None
    dec = csel.sanitize_decisions(
        par, labels, hists, failing,
        {l: [m["name"] for m in active.get(l, [])] for l in labels},
        llm_failed=failed)
    say(f"  LLM gpt-oss:120b {time.time()-t0:.1f}s  parsed={not failed}"
        + ("  (fallback: every coalition RUNs)" if failed else ""))
    for l in labels:
        d = dec[l]
        say(f"    {l:22s} {d['local_bo_decision']:4s} [{d['source']}]  "
            f"{str(d.get('reason'))[:110]}")
        if d.get("evidence_hits"):
            say(f"        cited: {d['evidence_hits']}")
    return dec, {"prompt": prompt, "response": r.get("text"), "parsed": par,
                 "llm_failed": failed}


def ask_next_partition(logger, partition, values, contribs, states, failing,
                       history, blocks, say, bos=None, cond_V=None,
                       accepted=(), cases=None, exp=None, rnd=0,
                       diags=None, effects=None, ifaces_of=None):
    """The Coordinator revises the partition from the MEASURED outcome."""
    bos, cond_V, cases = bos or {}, cond_V or {}, cases or {}

    def _v(x):
        return f"{x:+.7g}" if isinstance(x, (int, float)) else str(x)
    rows = []
    for k in values:
        b0 = bos.get(k) or {}
        st_ = (b0.get("status") or {})
        rows.append(
            f"    {k}\n"
            f"        active metric(s): "
            f"{', '.join(m for m in (b0.get('active_metric_names') or [])) or 'n/a'}\n"
            f"        J_local {_v(b0.get('J_local_before'))} -> "
            f"{_v(b0.get('J_local_after'))}   local_improved="
            f"{st_.get('improved')}   n_local_evals="
            f"{(b0.get('init') or {}).get('preferred_samples', 0) + (b0.get('init') or {}).get('global_samples', 0)}\n"
            f"        V_standalone = {_v(values[k])}\n"
            f"        V_conditional = {_v(cond_V.get(k, cx.NOT_MEASURED))}\n"
            f"        patch {'ACCEPTED' if k in accepted else 'REJECTED'} into "
            f"this round's candidate\n"
            f"        case {(cases.get(k) or {}).get('case', '-')}: "
            f"{(cases.get(k) or {}).get('reading', '-')}")
    vt = "\n".join(rows) or "    (none)"
    ct = "\n".join(f"    {k:22s} {v}" for k, v in contribs.items()) or "    (none)"
    st = "\n".join(f"    {s['interface']:20s} {s['status']:22s} gap={s['gap']}"
                   for s in states) or "    (none)"
    inter = [r for r in (exp.interactions if exp else [])
             if isinstance(r.get("interaction_delta"), (int, float))
             and abs(r["interaction_delta"]) > cx.INTERACTION_ZERO]
    ft = "\n".join(
        f"    {r['coalition']}: V_standalone {r['standalone_V']:+.6g} -> "
        f"V_conditional {r['conditional_V']:+.6g} given "
        f"{r['conditioning_coalitions']}, interaction_delta "
        f"{r['interaction_delta']:+.6g}"
        f"{', sign_flip' if r.get('sign_flip') else ''}  (round {r['round']})\n"
        f"        {r['reading']}" for r in inter) or "    (none measured)"
    rel = (exp.relevant_summary(round=rnd, partition=partition,
                                interfaces=states) if exp else "")
    diags, effects, ifaces_of = diags or {}, effects or {}, ifaces_of or {}
    sysh = "\n\n".join(
        sd.render_intervention(k, diags[k], effects.get(k, {}),
                               ifaces_of.get(k, ()))
        for k in diags) or "    (no intervention measured this round)"
    pol = "\n".join(
        f"  {c}: {sd.POLICY_OBJECTIVE[c]}"
        for c in sd.DIAGNOSTIC_CASES
        if c in {d.get("diagnostic_case") for d in diags.values()}) or \
        "  (none)"
    prev = (exp.system_effect_digest(round=rnd, partition=partition)
            if exp else "")
    prompt = f"""You are the COORDINATOR. Revise the block partition from the
MEASURED outcome of this round.

CURRENT PARTITION: {[cp.label(g) for g in partition]}
ALL BLOCKS: {list(blocks)}

PER-COALITION OUTCOME. `J_local` is that coalition's OWN objective (lower is
better). `V_standalone` is the measured full-circuit credit of its patch
applied alone to this round's incumbent (positive = the full circuit improved).
They are different quantities and a good J_local does not imply a positive V.
`V_conditional` is the credit measured after the patches accepted before it
were already applied; NOT_MEASURED / NOT_MEASURED_BUDGET means no simulation
was run and must NOT be read as zero or negative:
{vt}

ACCEPTED PATCH SET THIS ROUND: {list(accepted) or '(none)'}

INTERACTION EVIDENCE. `interaction_delta = V_conditional - V_standalone` is
how much the coalition's measured credit CHANGED because other patches were
already applied. A large positive delta is synergy; a large negative delta is
antagonism, and if it also flipped sign the coalition is not bad in itself but
coupled to what was accepted before it. A sign flip is one attribute of an
interaction, not its definition:
{ft}

WITHIN-COALITION CONTRIBUTION where it was measured. NOT_MEASURED means no
simulation was run for it and must not be read as zero or negative:
{ct}

INTERFACE STATE. Only AGREED constrains a Local BO:
{st}

RELEVANT PRIOR HISTORY (earlier rounds, only what touches this round):
{rel or '    (none)'}

TOP-LEVEL SPECS STILL FAILING: {failing}

SYSTEM-LEVEL INTERVENTION HISTORY. This is the MEASURED per-spec effect of each
coalition's patch on the full circuit, from the standalone evaluation this round
already performed -- no extra simulation exists behind it. `diagnostic_case` is
derived from those measurements only; a case is UNRESOLVED whenever no VERIFIED
local-system correspondence exists, and no correspondence is ever guessed:
{sysh}

WHAT EACH CASE MEANS FOR THE NEXT ROUND:
{pol}

PREVIOUS ROUNDS' SYSTEM-LEVEL EFFECTS (same measurements, earlier rounds):
{prev or '    (none)'}

HISTORY:
{history or '    (first round)'}

Choose the NEXT partition. You may keep it, split a coalition, merge two
connected ones, or regroup. Constraints:
  * every block appears EXACTLY once;
  * no empty coalition;
  * at most 3 blocks per coalition.

COORDINATOR INSTRUCTIONS:
 1. Do NOT use a negative V_standalone alone to drop a block or to stop working
    on it.
 2. Do NOT use a repeated negative V_standalone alone to merge blocks.
 3. Use the MEASURED per-spec intervention effects above.
 4. If LOCAL_SYSTEM_MISMATCH: prioritise restoring local-to-system fidelity --
    the local direction is not yet trustworthy.
 5. If CROSS_SPEC_TRADEOFF: the local direction HAS a demonstrated system-level
    improvement. Preserve it and seek compensation for the degraded specs;
    do not discard the direction.
 6. If UNRESOLVED: reason only from the measured system effects and the
    topology.
 7. Do NOT invent a local-metric/system-spec mapping.
 8. Do NOT invent a numeric interface contract. Numeric contracts come only
    from simulator-grounded negotiation, and an interface marked
    OBSERVATION_ONLY has no consumer injection parameter, so it can be observed
    and reasoned about but never given a numeric target.
 9. The coalition structure may change every round.
10. Every owned block must appear EXACTLY once in the partition.

You may also change which local metric a coalition should work on next, and
say which interface deserves re-characterisation.

Answer with JSON only:
{{"partition": [["block", "block"], ["block"]], "action": "keep"|"split"|
   "merge"|"regroup", "reason": "one or two sentences",
 "metric_hints": {{"<coalition>": "metric name to try next"}},
 "recharacterise": ["producer->consumer"]}}
"""
    r = logger.call("coordinator", prompt, phase="partition_revision")
    par = r.get("parsed") if isinstance(r.get("parsed"), dict) else {}
    prop = [[str(b) for b in g] for g in (par.get("partition") or []) if g]
    say(f"  LLM decision: action={par.get('action')}  proposed="
        f"{[cp.label(g) for g in prop]}")
    say(f"    reason: {str(par.get('reason'))[:150]}")
    return prop, {"prompt": prompt, "response": r.get("text"), "parsed": par}


class _Ledger:
    """Thin adapter so this module needs only four ledger operations."""

    def __init__(self, inner):
        self.inner = inner

    def charge_block(self, block, tag="coop_local", category=None):
        return self.inner.charge_block(block, tag, category=category)

    def charge_assembled(self, tag="coop_full", category=None):
        return self.inner.charge_assembled(tag, category=category)

    def stop_local_work(self):
        return self.inner.stop_local_work()

    def block_cost(self, block):
        """The ledger's own price for one block sim -- used to PRICE a Local BO before deciding whether to buy it, never to charge anything."""
        fn = getattr(self.inner, "block_cost", None)
        return float(fn(block)) if callable(fn) else 1.0

    def remaining(self):
        left = getattr(self.inner, "left", None)
        if callable(left):
            return float(left())
        if isinstance(left, (int, float)):
            return float(left)
        cap, used = getattr(self.inner, "cap", None), getattr(self.inner,
                                                              "used", None)
        if cap is not None and used is not None:
            return max(0.0, float(cap) - float(used))
        return float("inf")

    def snapshot(self):
        rep = getattr(self.inner, "report", None)
        if callable(rep):
            return rep()
        return {"cap": getattr(self.inner, "cap", None),
                "used": getattr(self.inner, "used", None)}


def characterisation_warmstart(budget, *, ctx, prof, benchmark, blocks, bp,
                               bounds, thr, direc, row0, fbo, verified, ledger,
                               out, say, local_evals=6, seed=0, max_probes=24):
    """Structured warm-start in place of a blind full-circuit BO segment."""
    x0 = dict(ctx.ev.nominal)
    boundary = {}
    for i in verified["interfaces"]:
        k = i.get("assembled_key")
        if k and (row0.get("iface") or {}).get(k) is not None:
            boundary[i["quantity"]] = float(row0["iface"][k])
    failing0 = [s for s, t in thr.items()
                if row0["specs"].get(s) is None
                or not (row0["specs"][s] >= t if direc[s] == "min"
                        else row0["specs"][s] <= t)]
    say(f"    x0 {row0['n_met']}/{len(thr)} met, "
        f"mean={row0['mean_violation']:.7g}; failing {failing0}")
    _u0 = float((ledger.snapshot() or {}).get("used_exact") or 0.0)
    _obs0 = len(fbo.obs)
    reserve = float(len(blocks) + 1)
    per_block = max(0.0, (float(budget) - reserve)) / max(1, len(blocks))
    recs, snapshot, joint = [], {}, dict(x0)
    for i, b in enumerate(blocks):
        if ledger.remaining() <= 1.0:
            say("    budget exhausted during characterisation")
            break
        e = CoalitionEvaluator([b], prof, benchmark, out / "warmstart" / b,
                               ledger, say, assembled_ev=ctx.ev, frozen=x0,
                               expose_specs=list(thr),
                               observe=fbo.backend.observe)
        e.prof_params = bp
        e.preferred = {}
        e.build(dict(row0.get("iface") or {}), boundary, {b: False})
        restricted = b in getattr(e, "restricted", {})
        price = 1.0 if restricted else max(1e-6, float(ledger.block_cost(b)))
        n = max(2, min(int(max_probes), int(per_block / price)))
        v = mc.validate([s for s in failing0], prof=prof, blocks=[b],
                        rounds=[], target_specs=thr)
        conds = mc.conditions(v["validated"], target_specs=thr, spec_dir=direc)
        say(f"    [{b}] {'restricted (assembled)' if restricted else 'block deck'}"
            f"  price={price:.4g} AES/eval  probes={n}  "
            f"conditions={[c['spec'] for c in conds] or '(none measurable)'}")
        if not conds:
            recs.append({"block": b, "probes": 0,
                         "skipped": "no failing spec is measurable on this block"})
            continue
        s_seed = score_coalition(e, [b], [], {}, x0, boundary, ledger,
                                 conditions=conds)
        snapshot.update({k: dict(vv or {})
                         for k, vv in (s_seed.get("raws") or {}).items()})
        if s_seed["J"] <= 0:
            say(f"      J_local(seed) = 0 -- every condition already met at "
                f"x0; no probe spent")
            recs.append({"block": b, "probes": 0, "restricted": restricted,
                         "conditions": [c["spec"] for c in conds],
                         "J_local_before": s_seed["J"],
                         "skipped": "seed objective already 0"})
            continue
        r = local_bo(e, [b], [], {}, x0, bounds, boundary, n, ledger, say,
                     seed=seed * 131 + i, exp=None, rnd=0, partition=[[b]],
                     conditions=conds)
        snapshot.update({k: dict(vv) for k, vv in (r.get("raws_before") or {}).items()})
        for k, vv in (r.get("raws_after") or {}).items():
            snapshot.setdefault(k, {})
        xb = {**x0, **(r.get("best_x") or {})}
        obs = fbo.observe(xb, "charwarm") if r["J_local_after"] < r["J_local_before"] \
            else None
        if obs is not None:
            joint.update({p: xb[p] for p in bp.get(b, ()) if p in xb})
        say(f"      J_local {r['J_local_before']:.6g} -> {r['J_local_after']:.6g}"
            f"  changed {r['n_params_changed']} params"
            + (f"  -> assembled {obs['n_met']}/{len(thr)} "
               f"mean={obs['mean_violation']:.7g} (eval {obs['eval_index']})"
               if obs else "  -> no improvement, not composed"))
        recs.append({"block": b, "probes": n, "restricted": restricted,
                     "price_aes": price, "conditions": [c["spec"] for c in conds],
                     "J_local_before": r["J_local_before"],
                     "J_local_after": r["J_local_after"],
                     "n_params_changed": r["n_params_changed"],
                     "composed": None if obs is None else
                     {"eval_index": obs["eval_index"], "n_met": obs["n_met"],
                      "mean_violation": obs["mean_violation"]}})
    jo = None
    if joint != x0 and ledger.remaining() > 0:
        jo = fbo.observe(joint, "charwarm_joint")
        say(f"    joint composition of every improved block -> "
            f"{jo['n_met']}/{len(thr)} mean={jo['mean_violation']:.7g} "
            f"(eval {jo['eval_index']})")
    inc = fbo.incumbent()
    _u1 = float((ledger.snapshot() or {}).get("used_exact") or 0.0)
    say(f"    AES spent by characterisation {_u1 - _u0:.3f} of the {budget} "
        f"granted; full-circuit observations {_obs0} -> {len(fbo.obs)}; "
        f"Full BO resets={fbo.resets}  one_dataset={fbo.state()['one_dataset']}")
    say(f"    starting incumbent of round 1 = Full BO eval {inc['eval_index']} "
        f"({inc['tag']})  {inc['n_met']}/{len(thr)} "
        f"mean={inc['mean_violation']:.7g}")
    return {"ran": True, "granted_aes": float(budget), "aes_spent": _u1 - _u0,
            "observations_before": _obs0, "observations_after": len(fbo.obs),
            "blocks": recs, "joint": None if jo is None else
            {"eval_index": jo["eval_index"], "n_met": jo["n_met"],
             "mean_violation": jo["mean_violation"]},
            "local_values": snapshot,
            "x_warm": {"eval_index": inc["eval_index"], "tag": inc["tag"],
                       "n_met": inc["n_met"],
                       "mean_violation": inc["mean_violation"],
                       "specs": inc["specs"], "x": inc["x"]},
            "nominal": {"n_met": row0["n_met"],
                        "mean_violation": row0["mean_violation"],
                        "eval_index": row0["eval_index"]}}


def run(ctx, prof, benchmark, seed, outdir, ledger, logger, say,
        thr, direc, fullbo_segment=40, local_evals=6, max_rounds=8,
        backend=None, credit_scalar=cs.NEG_FOM,
        fullbo_warmup=0, selective_local=False,
        coalition_multicond=False, char_warmstart=0,
        bottleneck_responsibility=False,
        guard_satisfied_specs=False, guard_capability=False,
        coalition_contracts=False, fixed_partition=False,
        no_composition=False, no_negotiation=False) -> Dict[str, Any]:
    """One AnaAgents run. Returns the report."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    _decl_iface = set()
    for _v in (getattr(prof, "produces", {}) or {}).values():
        if _v and len(_v) > 1 and _v[1]:
            _decl_iface.add(str(_v[1]))
    for _v in (getattr(prof, "injection", {}) or {}).values():
        if _v and len(_v) > 1 and _v[1]:
            _decl_iface.add(str(_v[1]))
    _decl_iface |= set(getattr(prof, "observable_not_negotiable", {}) or {})
    _asm_keys = sorted(set(thr) | {k[len("_iface_"):] if
                                   k.startswith("_iface_") else k
                                   for k in _decl_iface})
    verified = creg.verify(benchmark, prof.block_decks,
                           creg.adapted_params(benchmark),
                           restricted_blocks=list(
                               getattr(prof, "restricted_blocks", {}) or ()),
                           assembled_keys=_asm_keys)
    if not verified["ok"]:
        return {"error": "REGISTRY_NOT_VERIFIED", "details": verified["errors"]}

    blocks = list(prof.chain)
    bp = ctx.block_params
    bounds = ctx.base_bounds
    ledger = ledger if hasattr(ledger, "remaining") else _Ledger(ledger)
    fbo = FullBO(ctx.ev, thr, direc, ledger, say, backend,
                 credit_scalar=credit_scalar)
    _jc = cs.credit_fn(credit_scalar)
    _imp = cs.improved_fn(credit_scalar)
    say(f"  credit scalar: {credit_scalar}"
        + ("  (J = -FoM = mean_violation; accept iff mean_violation falls)"
           if credit_scalar == cs.NEG_FOM else
           "  (J = n_fail + m/(1+m); accept iff n_met rises, tie-break mean)"))
    exp = cx.ExperienceLedger(out)
    say(f"  Full BO backend: {type(backend).__name__}  "
        f"dim={len(backend.bounds)}  "
        f"constrained={bool(backend.constraints_from_spec)}")

    say(f"{SEP}\n=== STAGE 1  valid full-circuit point + structure")
    row0 = fbo.observe(dict(ctx.ev.nominal), "valid_point")
    say(f"  {row0['n_met']}/{len(thr)} met, mean={row0['mean_violation']:.7g}")
    for k, v in sorted(row0["iface"].items()):
        say(f"    {k:22s} {v}")
    say(f"  registry verified: {verified['counts']}")

    warmup: Dict[str, Any] = {
        "requested_aes": float(fullbo_warmup or 0),
        "nominal": {"n_met": row0["n_met"],
                    "mean_violation": row0["mean_violation"],
                    "eval_index": row0["eval_index"]},
        "ran": False}
    if fullbo_warmup and float(fullbo_warmup) > 0:
        _cap = (ledger.snapshot() or {}).get("cap")
        say(f"\n=== STAGE 1b  global Full BO warm-up "
            f"({int(fullbo_warmup)} AES, inside the {_cap} AES cap)")
        _u0 = float((ledger.snapshot() or {}).get("used_exact") or 0.0)
        _obs0, _cache0 = len(fbo.obs), len(fbo.cache)
        _wb = min(float(fullbo_warmup), max(0.0, ledger.remaining()))
        gotw = None
        if _wb >= 4:
            gotw = fbo.advance(int(_wb), "warmup")
            stw = fbo.state()
            say(f"    +{gotw['new_evals']} evaluations, {gotw['n_bo_iters']} BO "
                f"iterations over all {stw['backend_dim']} parameters "
                f"(GP train {gotw['gp_train_size']}, "
                f"tr_continued={gotw['tr_continued']})")
            if gotw["n_bo_iters"] == 0:
                say("    !! n_bo_iters=0 -- the warm-up was pure "
                    "initialisation, NOT model-based search")
        else:
            say(f"    skipped: only {_wb:.3f} AES of warm-up room left")
        _u1 = float((ledger.snapshot() or {}).get("used_exact") or 0.0)
        incw = fbo.incumbent()
        _cat = (ledger.snapshot() or {}).get("by_category") or {}
        say(f"    x_warm = Full BO eval {incw['eval_index']} ({incw['tag']})  "
            f"{incw['n_met']}/{len(thr)}  mean={incw['mean_violation']:.7g}"
            f"   <- FIRST AGENT DECISION CONTEXT (not the nominal point)")
        say(f"    nominal x0 was {row0['n_met']}/{len(thr)} "
            f"mean={row0['mean_violation']:.7g}")
        say(f"    AES spent by the warm-up {_u1 - _u0:.3f} "
            f"(charged {_cat}); Full BO resets={fbo.resets}  "
            f"one_dataset={fbo.state()['one_dataset']}  "
            f"observations {_obs0} -> {len(fbo.obs)}  "
            f"cache {_cache0} -> {len(fbo.cache)}")
        warmup.update({
            "ran": bool(gotw),
            "granted_aes": _wb,
            "aes_spent": _u1 - _u0,
            "aes_by_category_after": dict(_cat),
            "new_evals": (gotw or {}).get("new_evals"),
            "n_bo_iters": (gotw or {}).get("n_bo_iters"),
            "gp_train_size": (gotw or {}).get("gp_train_size"),
            "tr_continued": (gotw or {}).get("tr_continued"),
            "resets_after": fbo.resets,
            "observations_before": _obs0,
            "observations_after": len(fbo.obs),
            "cache_before": _cache0,
            "cache_after": len(fbo.cache),
            "x_warm": {"eval_index": incw["eval_index"], "tag": incw["tag"],
                       "n_met": incw["n_met"],
                       "mean_violation": incw["mean_violation"],
                       "specs": incw["specs"], "x": incw["x"]},
            "first_round_x_t_is_x_warm": None})

    local_values: Dict[str, Dict[str, Any]] = {}
    charwarm: Dict[str, Any] = {"requested_aes": float(char_warmstart or 0),
                                "ran": False}
    if char_warmstart and float(char_warmstart) > 0:
        _cw = min(float(char_warmstart), max(0.0, ledger.remaining()))
        say(f"\n=== STAGE 1c  characterisation warm-start "
            f"({int(_cw)} AES, inside the "
            f"{(ledger.snapshot() or {}).get('cap')} AES cap)")
        charwarm = characterisation_warmstart(
            _cw, ctx=ctx, prof=prof, benchmark=benchmark, blocks=blocks, bp=bp,
            bounds=bounds, thr=thr, direc=direc, row0=row0, fbo=fbo,
            verified=verified, ledger=ledger, out=out, say=say,
            local_evals=local_evals, seed=seed)
        charwarm["requested_aes"] = float(char_warmstart)
        local_values = dict(charwarm.get("local_values") or {})

    partition = cp.singleton_partition(blocks)
    _seed_groups = {("bandgap", "cdac", "comparator", "ldo", "refgen"):
                    [["bandgap"], ["ldo"], ["refgen"], ["cdac", "comparator"]]}
    _sg = _seed_groups.get(tuple(sorted(blocks)))
    if _sg and not fixed_partition:
        partition = _sg
    if fixed_partition:
        partition = cp.singleton_partition(blocks)
        say("  ABLATION fixed_partition: singleton coalitions, STAGE 8 disabled")
    pv = cp.validate_partition(partition, blocks, bp, verified["interfaces"],
                           canonical_params=list(bounds))
    if not pv["valid"]:
        partition = cp.singleton_partition(blocks)
        pv = cp.validate_partition(partition, blocks, bp, verified["interfaces"],
                           canonical_params=list(bounds))
    rounds, history, part_hist, val_hist = [], "", [], []

    for rnd in range(1, max_rounds + 1):
        if ledger.remaining() <= 0:
            say(f"\n  budget exhausted before round {rnd}")
            break
        inc = fbo.incumbent()
        x_t = dict(inc["x"])
        asm_iface = dict(inc["iface"])
        if rnd == 1 and warmup.get("ran"):
            _xw = (warmup.get("x_warm") or {})
            warmup["first_round_x_t_is_x_warm"] = bool(
                inc["eval_index"] == _xw.get("eval_index"))
            warmup["first_round_x_t_is_nominal"] = bool(
                inc["eval_index"] == row0["eval_index"])
        pv = cp.validate_partition(partition, blocks, bp, verified["interfaces"],
                           canonical_params=list(bounds))
        dims = cp.coalition_dims(partition, bp)
        split = cp.split_interfaces(partition, verified["interfaces"])
        say(f"\n{SEP}\n### ROUND {rnd}   partition "
            f"{[cp.label(g) for g in partition]}")
        say(f"  x_t = Full BO eval {inc['eval_index']} ({inc['tag']})  "
            f"{inc['n_met']}/{len(thr)}  mean={inc['mean_violation']:.7g}"
            f"   <- CURRENT GLOBAL INCUMBENT")
        dims_txt = ", ".join(f"{r['coalition']}: {r['dim']}" for r in dims["rows"])
        say(f"  partition valid={pv['valid']} {pv['failed_checks']}  dims="
            f"{{{dims_txt}}}"
            f"  total={dims['total_dim']}/{pv['expected_dims']}")
        part_hist.append({"round": rnd,
                          "partition": [cp.label(g) for g in partition],
                          "dims": dims["rows"], "total_dim": dims["total_dim"],
                          "valid": pv["valid"]})
        for lbl, sides in split["by_coalition"].items():
            say(f"    {lbl:20s} internal={[i['interface'] for i in sides['internal']]}"
                f"  in={[i['quantity'] for i in sides['incoming']]}"
                f"  out={[i['quantity'] for i in sides['outgoing']]}")

        boundary = {}
        for i in verified["interfaces"]:
            if i.get("assembled_key") and asm_iface.get(i["assembled_key"]) is not None:
                boundary[i["quantity"]] = float(asm_iface[i["assembled_key"]])

        say(f"\n=== STAGE 2  coalition-aware evaluators "
            f"(boundary {json.dumps({k: round(v, 6) for k, v in boundary.items()})})")
        evs = {}
        for g in partition:
            e = CoalitionEvaluator(g, prof, benchmark, out / f"r{rnd}" /
                                   cp.label(g), ledger, say,
                                   assembled_ev=ctx.ev, frozen=x_t,
                                   expose_specs=list(thr),
                                   observe=fbo.backend.observe)
            e.prof_params = bp
            e.preferred = {}
            e.build(asm_iface, boundary, {b: False for b in g})
            evs[cp.label(g)] = e
            plan = cp.joint_evaluation_plan(g, split["by_coalition"][cp.label(g)]
                                            ["internal"], prof.block_decks)
            say(f"    {cp.label(g):20s} mode={plan['mode']}"
                + (f"  internal={plan['internal_edges']}"
                   if plan.get("internal_edges") else ""))
            for b, rep in e.plan.items():
                for s in rep["internal_sources"]:
                    say(f"      [{b}] internal driver {s['driver_element']} cut "
                        f"for {s['node']}; {s['param']}={s['value']}  "
                        f"found={s['driver_found']}")
                for inj in rep["injections"]:
                    if inj["matched"]:
                        say(f"      [{b}] {inj['param']} {inj['old']} -> "
                            f"{inj['new']}  ({inj['quantity']})")

        failing = [s for s, t in thr.items()
                   if inc["specs"].get(s) is None
                   or not (inc["specs"][s] >= t if direc[s] == "min"
                           else inc["specs"][s] <= t)]
        say(f"\n=== STAGE 3  Coordinator active-metric selection")
        sel, sel_log = ask_active_metrics(logger, verified, partition, failing,
                                          inc["specs"], thr, direc, say)
        active = sel["active"]

        resp: Dict[str, Any] = {}
        resp_log: Dict[str, Any] = {"skipped_call": True}
        if coalition_multicond:
            say(f"\n=== STAGE 3b  Coordinator assigns responsibility specs "
                f"per coalition (multi-condition Local BO)")
            if bottleneck_responsibility:
                say("  responsibility = CURRENT bottleneck, not capability "
                    f"(local values measured for {sorted(local_values)})")
            resp, resp_log = ask_responsibility_specs(
                logger, partition, prof, bp, thr, direc, inc["specs"], failing,
                verified, rounds, say, rnd,
                bottleneck=bool(bottleneck_responsibility),
                local_values=local_values, blocks_all=blocks,
                guard_satisfied=bool(guard_satisfied_specs or guard_capability),
                guard_capability=bool(guard_capability))

        say(f"\n=== STAGE 4  cross-coalition characterisation + negotiation"
            + ("  [ABLATION no_negotiation: SKIPPED]" if no_negotiation else ""))
        evidence = cn.Evidence()
        if no_negotiation:
            states = []
        else:
            states = characterise_and_negotiate(
                evs, split,
                verified["interfaces"], partition, x_t, bounds, asm_iface,
                boundary, active, ledger, logger, evidence, say)
        n_agreed = sum(1 for s in states if s["status"] == cn.AGREED)
        say(f"  {len(states)} interface state(s), AGREED={n_agreed} "
            f"(only AGREED constrains a Local BO)")

        labels_r = [cp.label(g) for g in partition]
        costs = {}
        for g in partition:
            lbl = cp.label(g)
            e0 = evs[lbl]
            costs[lbl] = csel.planned_local_aes(
                list(g),
                price_of=lambda b: ledger.block_cost(b),
                is_restricted=lambda b, _e=e0: b in getattr(_e, "restricted", {}),
                has_deck=lambda b, _e=e0: (b in _e.decks
                                           or b in prof.block_decks),
                local_evals=local_evals,
                restricted_calls=int(getattr(evs[lbl], "restricted_calls", 8)))
        hists = {cp.label(g): csel.coalition_history(rounds, list(g), boundary)
                 for g in partition}
        if not selective_local:
            decisions = csel.all_run(labels_r, "selective Local BO disabled "
                                              "(--selective-local off)")
            dec_log = {"skipped_call": True}
        elif rnd == 1:
            say(f"\n=== STAGE 4c  Local BO RUN/SKIP  "
                f"(round 1 = screening round, every coalition RUNs)")
            decisions = csel.all_run(
                labels_r, "round 1 is the screening round: no system-level "
                          "intervention evidence exists yet, so every "
                          "coalition is evaluated")
            dec_log = {"skipped_call": True, "reason": "screening round"}
        else:
            say(f"\n=== STAGE 4c  Coordinator decides Local BO RUN/SKIP "
                f"per coalition")
            decisions, dec_log = ask_local_bo_decisions(
                logger, partition, active, failing, inc["specs"], thr, direc,
                hists, costs, say, rnd)
        run_lbls = [l for l in labels_r
                    if decisions[l]["local_bo_decision"] == csel.RUN]
        skip_lbls = [l for l in labels_r if l not in run_lbls]
        planned_total = sum(float(costs[l]["total_aes"]) for l in labels_r)
        skipped_total = sum(float(costs[l]["total_aes"]) for l in skip_lbls)
        for l in labels_r:
            decisions[l]["planned_local_AES"] = costs[l]["total_aes"]
            decisions[l]["aes_spent"] = (None if l in run_lbls else 0.0)
        say(f"  RUN {run_lbls or '(none)'}   SKIP {skip_lbls or '(none)'}   "
            f"planned {planned_total:.3f} AES, skipped {skipped_total:.3f} AES")

        say(f"\n=== STAGE 5  Local BO for EVERY coalition"
            + ("" if not skip_lbls else f"  (SKIP: {skip_lbls})"))
        _snap0 = ledger.snapshot() or {}
        _agent_aes0 = float(_snap0.get("used_exact") or 0.0)
        _cat0 = dict(_snap0.get("by_category") or {})
        patches, bos = {}, {}
        for g in partition:
            lbl = cp.label(g)
            if lbl in skip_lbls:
                say(f"    {lbl:20s} SKIP -- 0 simulations "
                    f"({costs[lbl]['total_aes']} AES not spent): "
                    f"{str(decisions[lbl].get('reason'))[:90]}")
                continue
            e = evs[lbl]
            for b in g:
                pr = {}
                for r in evidence.rows.values():
                    if r["block"] == b:
                        for p, v in (r["params"] or {}).items():
                            if p in bp[b]:
                                pr.setdefault(p, []).append(float(v))
                reg2 = {}
                for p, vals in pr.items():
                    if len(vals) < 2:
                        continue
                    lo, hi = min(vals), max(vals)
                    pad = 0.25 * (hi - lo or abs(hi) or 1.0)
                    blo, bhi = bounds[p]
                    reg2[p] = (max(blo, lo - pad), min(bhi, hi + pad))
                e.preferred.setdefault(lbl, {}).update(reg2)
            _u_before = float((ledger.snapshot() or {}).get("used_exact") or 0.0)
            _conds = ((resp.get(lbl) or {}).get("conditions")
                      if coalition_multicond else None) or None
            r = local_bo(e, g, active.get(lbl, []), states, x_t, bounds,
                         boundary, local_evals, ledger, say, seed=seed + rnd,
                         exp=exp, rnd=rnd, partition=partition,
                         conditions=_conds,
                         coalition_contracts=bool(coalition_contracts))
            r["responsibility_specs"] = [c["spec"] for c in (_conds or ())]
            r["objective_kind"] = ("multi_condition" if _conds
                                   else "single_active_metric")
            r["aes_spent"] = round(
                float((ledger.snapshot() or {}).get("used_exact") or 0.0)
                - _u_before, 6)
            r["planned_local_AES"] = costs[lbl]["total_aes"]
            r["local_bo_decision"] = csel.RUN
            decisions[lbl]["aes_spent"] = r["aes_spent"]
            r["active_metric_names"] = [m["name"] for m in active.get(lbl, [])]
            bos[lbl] = r
            for _b, _rw in (r.get("raws_before") or {}).items():
                local_values[_b] = dict(_rw or {})
            patches[lbl] = r["best_x"]
            say(f"    {lbl:20s} dim={r['dim']:2d}  J_local {r['j_before']:.6g}"
                f" -> {r['j_after']:.6g}  changed={r['n_params_changed']}  "
                f"init {r['init']['preferred_samples']}p/"
                f"{r['init']['global_samples']}g  {r['status']['run_status']} "
                f"improved={r['status']['improved']}  "
                f"AES {r['aes_spent']:.3f} of {costs[lbl]['local_aes']:.3f} "
                f"planned local")
            for t in r["terms_before"][:4]:
                say(f"        term {json.dumps({k: t[k] for k in ('metric','value','term','use','recomputed') if k in t}, default=str)}")
        say(f"  local search dimensions sum = {sum(b['dim'] for b in bos.values())}"
            f" / {pv['expected_dims']}"
            + ("" if not skip_lbls else
               f"  ({len(skip_lbls)} coalition(s) SKIPped, so the searched "
               f"dimensions are deliberately below the partition total)"))

        say(f"\n=== STAGE 6  standalone patch evaluation, ONE fixed x_t")
        jt = _jc(len(thr), inc["n_met"], inc["mean_violation"])
        values, patch_rows = {}, {}
        patch_rows_full: Dict[str, Any] = {}
        patch_unmeasured: Dict[str, Any] = {}
        def _h(x):
            """Short identity of a design point: a hash of the FULL canonical"""
            return hashlib.sha1(FullBO.key(x).encode()).hexdigest()[:12]

        _inc_hash = _h(x_t)
        for g in partition:
            lbl = cp.label(g)
            if lbl not in bos:
                continue
            xp = dict(x_t)
            xp.update(patches[lbl])
            _phash = _h(xp)
            _ndiff = sum(1 for p in xp
                         if float(xp[p]) != float(x_t.get(p, xp[p])))
            _rem0 = ledger.remaining()
            r = fbo.observe(xp, f"patch_{lbl}_r{rnd}",
                            category=CoopLedger.AGENT_PATCH)
            _rem1 = ledger.remaining()
            _audit = {"coalition": lbl,
                      "patch_hash": _phash, "incumbent_hash": _inc_hash,
                      "patch_diff_param_count": _ndiff,
                      "remaining_AES_before": round(_rem0, 6),
                      "requested_AES": 1.0,
                      "allowed": r is not None,
                      "simulator_called": bool(r is not None
                                               and not r.get("cache_hit")),
                      "cache_hit": (None if r is None else r.get("cache_hit")),
                      "eval_index": (None if r is None else r.get("eval_index")),
                      "remaining_AES_after": round(_rem1, 6),
                      "charged_category": CoopLedger.AGENT_PATCH,
                      "charged_AES": round(_rem0 - _rem1, 6)}
            if r is None:
                _audit["standalone_status"] = cx.NOT_MEASURED_BUDGET
                patch_unmeasured[lbl] = {
                    "standalone_status": cx.NOT_MEASURED_BUDGET,
                    "V_standalone": cx.NOT_MEASURED,
                    "measured": False, "reason": "budget_exhausted",
                    "eval_index": None, "n_met": None,
                    "mean_violation": None,
                    "system_after_standalone": None,
                    "system_spec_effects": None,
                    "diagnostic_case": cx.NOT_MEASURED,
                    "n_params_changed": bos[lbl]["n_params_changed"],
                    "audit": _audit}
                say(f"    V_standalone({lbl:20s}) = {cx.NOT_MEASURED_BUDGET}"
                    f"   no AES left for the composed simulation "
                    f"(remaining {_rem0:.3f}); this is NOT a zero or negative "
                    f"value and no diagnostic case is derived from it")
                continue
            _audit["standalone_status"] = "MEASURED"
            patch_rows_full[lbl] = r
            jc = _jc(len(thr), r["n_met"], r["mean_violation"])
            values[lbl] = jt - jc
            patch_rows[lbl] = {"eval_index": r["eval_index"],
                               "n_met": r["n_met"],
                               "mean_violation": r["mean_violation"],
                               "cache_hit": r["cache_hit"],
                               "j_credit": jc,
                               "V_standalone": jt - jc, "V": jt - jc,
                               "standalone_status": "MEASURED",
                               "measured": True,
                               "audit": _audit,
                               "n_params_changed": bos[lbl]["n_params_changed"]}
            if coalition_multicond:
                _rs = (resp.get(lbl) or {}).get("validated") or []
                _tr = mc.tradeoff_report(
                    _rs, sd.spec_effects(inc, r, thr, direc))
                patch_rows[lbl]["responsibility_specs"] = list(_rs)
                patch_rows[lbl]["tradeoff"] = _tr
                if (jt - jc) <= 0 and _tr["is_tradeoff"]:
                    say(f"        CROSS_SPEC_TRADEOFF: responsibility specs "
                        f"{_tr['responsibility_specs_improved']} improved, "
                        f"compensation needed for {_tr['compensation_needed']}")
            say(f"    V_standalone({lbl:20s}) = {jt - jc:+.7g}   "
                f"{r['n_met']}/{len(thr)} mean={r['mean_violation']:.7g} "
                f"cache_hit={r['cache_hit']}  eval {r['eval_index']}  "
                f"patch {_phash} vs x_t {_inc_hash} ({_ndiff} params differ)  "
                f"AES {_audit['charged_AES']:.3f}")

        say(f"\n=== STAGE 6b conditional composition (descending V_standalone)"
            + ("  [ABLATION no_composition: SKIPPED]" if no_composition else ""))
        order = [] if no_composition else cx.composition_order(values)
        say(f"    provisional (V_standalone > 0): {order or '(none)'}")
        cur_x = dict(x_t)
        cur_row = inc
        cond_rows: Dict[str, Any] = {}
        accepted, comp_trace = [], []
        cond_V = {}
        for k, lbl in enumerate(order):
            cand = dict(cur_x)
            cand.update(patches[lbl])
            if k == 0:
                rr, reused = patch_rows_full.get(lbl, patch_rows[lbl]), True
                cond_rows[lbl] = {"before": inc,
                                  "after": patch_rows_full.get(lbl),
                                  "reused_standalone": True}
                vcond = values[lbl]
            elif ledger.stop_local_work() or ledger.remaining() < 3.0:
                cond_V[lbl] = cx.NOT_MEASURED_BUDGET
                comp_trace.append({"coalition": lbl,
                                   "V_standalone": values[lbl],
                                   "V_conditional": cx.NOT_MEASURED_BUDGET,
                                   "decision": "NOT_EVALUATED",
                                   "reason": ("no AES left in the agent share "
                                              "for a conditional evaluation; "
                                              "this is NOT a zero or negative "
                                              "value")})
                say(f"    {lbl:20s} standalone {values[lbl]:+.7g}  "
                    f"conditional {cx.NOT_MEASURED_BUDGET}  NOT_EVALUATED")
                continue
            else:
                rr = fbo.observe(cand, f"cond_{lbl}_r{rnd}",
                                 category=CoopLedger.AGENT_CONDITIONAL)
                if rr is None:
                    cond_V[lbl] = cx.NOT_MEASURED_BUDGET
                    cond_rows[lbl] = {"before": cur_row, "after": None,
                                      "reused_standalone": False,
                                      "standalone_status":
                                          cx.NOT_MEASURED_BUDGET}
                    comp_trace.append({
                        "coalition": lbl, "order": k,
                        "V_standalone": values[lbl],
                        "V_conditional": cx.NOT_MEASURED_BUDGET,
                        "conditioning": list(accepted), "eval_index": None,
                        "decision": "NOT_EVALUATED",
                        "reason": ("the AES cap refused the conditional "
                                   "simulation; this is NOT a zero or "
                                   "negative value")})
                    say(f"    {lbl:20s} standalone {values[lbl]:+.7g}  "
                        f"conditional {cx.NOT_MEASURED_BUDGET}  NOT_EVALUATED")
                    continue
                reused = False
                cond_rows[lbl] = {"before": cur_row, "after": rr,
                                  "reused_standalone": False}
                vcond = (_jc(len(thr), cur_row["n_met"],
                             cur_row["mean_violation"])
                         - _jc(len(thr), rr["n_met"], rr["mean_violation"]))
            cond_V[lbl] = vcond
            step = _imp(
                {"n_specs": len(thr), "n_met": cur_row["n_met"],
                 "mean_violation": cur_row["mean_violation"]},
                {"n_specs": len(thr), "n_met": rr["n_met"],
                 "mean_violation": rr["mean_violation"]})
            if step["improved"]:
                cur_x, cur_row = cand, rr
                accepted.append(lbl)
                dec = "ACCEPT"
            else:
                dec = "REJECT"
            comp_trace.append({"coalition": lbl, "order": k,
                               "V_standalone": values[lbl],
                               "V_conditional": vcond,
                               "conditioning": list(accepted[:-1]) if
                               dec == "ACCEPT" else list(accepted),
                               "eval_index": rr["eval_index"],
                               "reused_standalone_evaluation": reused,
                               "n_met": rr["n_met"],
                               "mean_violation": rr["mean_violation"],
                               "decision": dec, "reason": step["reason"]})
            say(f"    {lbl:20s} standalone {values[lbl]:+.7g}  "
                f"conditional {vcond:+.7g}"
                f"{'' if k == 0 else ' given ' + str(accepted[:-1] if dec == 'ACCEPT' else accepted)}"
                f"  {dec}  ({step['reason']})")
            if exp is not None and k > 0:
                exp.record_interaction(
                    round=rnd, affected_coalition=lbl,
                    conditioning_coalitions=list(accepted[:-1] if
                                                 dec == "ACCEPT" else accepted),
                    standalone_V=values[lbl], conditional_V=vcond)
        say(f"    accepted patch set: {accepted or '(none)'}")

        rall = cur_row if accepted else None
        if accepted:
            ragent = fbo.observe(cur_x, f"agent_candidate_r{rnd}",
                                 category=CoopLedger.AGENT_CONDITIONAL)
            if ragent is None:
                ragent = {"eval_index": cur_row.get("eval_index"),
                          "n_met": cur_row["n_met"],
                          "mean_violation": cur_row["mean_violation"],
                          "cache_hit": True,
                          "standalone_status": cx.NOT_MEASURED_BUDGET,
                          "note": ("no AES left to re-simulate x_agent_t; the "
                                   "last measured composed row is reported "
                                   "instead and is flagged")}
        else:
            ragent = {"eval_index": inc["eval_index"], "n_met": inc["n_met"],
                      "mean_violation": inc["mean_violation"],
                      "cache_hit": True}
        jall = _jc(len(thr), ragent["n_met"], ragent["mean_violation"])
        imp = _imp(
            {"n_specs": len(thr), "n_met": inc["n_met"],
             "mean_violation": inc["mean_violation"]},
            {"n_specs": len(thr), "n_met": ragent["n_met"],
             "mean_violation": ragent["mean_violation"]})
        say(f"    x_agent_t ({len(accepted)} accepted patch(es)) "
            f"{ragent['n_met']}/{len(thr)} "
            f"mean={ragent['mean_violation']:.7g}  V={jt - jall:+.7g}  "
            f"improved={imp['improved']}")
        val_hist.append({"round": rnd, "x_t_eval": inc["eval_index"],
                         "x_t_n_met": inc["n_met"],
                         "x_t_mean": inc["mean_violation"],
                         "per_coalition": patch_rows,
                         "composition_order": order,
                         "composition_trace": comp_trace,
                         "accepted_patches": list(accepted),
                         "agent_candidate": {
                             "eval_index": ragent["eval_index"],
                             "n_met": ragent["n_met"],
                             "mean_violation": ragent["mean_violation"],
                             "V": jt - jall,
                             "note": ("the incumbent plus ONLY the patches "
                                      "accepted in the conditional pass; the "
                                      "old build composed every patch "
                                      "unconditionally")},
                         "improved": imp})

        contribs = {}
        for g in partition:
            lbl = cp.label(g)
            if lbl not in bos:
                contribs[lbl] = ("Local BO SKIPped this round; no patch and "
                                 "therefore no leave-one-out to measure")
                continue
            if lbl not in patch_rows:
                contribs[lbl] = (
                    f"standalone evaluation {cx.NOT_MEASURED_BUDGET}; a "
                    f"leave-one-out would have nothing to be measured against")
                continue
            if len(g) < 2:
                contribs[lbl] = ("singleton; its coalition value IS its "
                                 "contribution")
                continue
            inner = {}
            for b in g:
                moved = [p for p in bp[b]
                         if abs(float(patches[lbl].get(p, x_t[p])) -
                                float(x_t[p])) > 0]
                if not moved:
                    inner[b] = cs.contribution_record(b, None, 0, False)["status"]
                    continue
                if ledger.remaining() < 3.0:
                    inner[b] = cs.NOT_MEASURED
                    continue
                xw = dict(x_t)
                xw.update(patches[lbl])
                for p in bp[b]:
                    xw[p] = float(x_t[p])
                rw = fbo.observe(xw, f"loo_{b}_r{rnd}",
                                 category=CoopLedger.AGENT_LOO)
                if rw is None:
                    inner[b] = cs.NOT_MEASURED
                    say(f"    LOO {b:12s} NOT_MEASURED (the AES cap refused "
                        f"the simulation)")
                    continue
                cval = (_jc(len(thr), rw["n_met"], rw["mean_violation"])
                        - _jc(len(thr), patch_rows[lbl]["n_met"],
                              patch_rows[lbl]["mean_violation"]))
                inner[b] = cs.contribution_record(b, cval, len(moved), True)
                say(f"    LOO {b:12s} reverted {len(moved)} params to x_t -> "
                    f"contribution {cval:+.7g}")
            contribs[lbl] = inner

        cases = {}
        dcases: Dict[str, Any] = {}
        dsumm: Dict[str, Any] = {}
        deffects: Dict[str, Any] = {}
        ifaces_of: Dict[str, Any] = {}
        if exp is not None:
            rep = exp.repeated_negative(exclude_round=rnd)
            for g in partition:
                lbl = cp.label(g)
                if lbl not in patch_rows:
                    if lbl in patch_unmeasured:
                        dcases[lbl] = {"diagnostic_case": cx.NOT_MEASURED,
                                       "diagnostic_basis":
                                           "standalone evaluation not bought "
                                           "(budget_exhausted)",
                                       "measured": False}
                    continue
                b0 = bos[lbl]
                acc = lbl in accepted
                vcond = cond_V.get(lbl, cx.NOT_MEASURED)
                case = cx.mismatch_case(b0["status"]["improved"], values[lbl],
                                        vcond, rep.get(lbl, 0))
                cases[lbl] = case
                if acc:
                    rej = None
                elif values[lbl] <= 0:
                    rej = (f"V_standalone={values[lbl]:+.7g} <= 0: the patch "
                           f"was not applied to the round candidate. The "
                           f"search itself is kept as experience.")
                elif isinstance(vcond, str):
                    rej = (f"V_standalone={values[lbl]:+.7g} > 0 but the "
                           f"conditional evaluation was {vcond}")
                else:
                    rej = (f"V_standalone={values[lbl]:+.7g} > 0 but "
                           f"V_conditional={vcond:+.7g} given {accepted}: it "
                           f"did not improve the state already reached")
                _sb = sd.system_snapshot(inc, thr, jt)
                _pr = patch_rows_full.get(lbl)
                _sa = sd.system_snapshot(
                    _pr, thr, patch_rows[lbl].get("j_credit"))
                _eff = sd.spec_effects(inc, _pr, thr, direc)
                _le = sd.local_effects(active.get(lbl, []),
                                       b0.get("terms_before"),
                                       b0.get("terms_after"))
                _diag = sd.case_a_diagnostic(benchmark,
                                             b0["status"]["improved"],
                                             values[lbl], _eff, _le)
                _dc = sd.diagnostic_case(benchmark, b0["status"]["improved"],
                                         values[lbl], _eff, _le)
                _ifs = [{"interface": s["interface"], "status": s["status"],
                         "gap": s.get("gap"), "producer": s.get("producer"),
                         "consumer": s.get("consumer"),
                         "quantity": s.get("quantity"),
                         "negotiability": s.get("negotiability")}
                        for s in states
                        if s.get("producer") in g or s.get("consumer") in g]
                dcases[lbl] = _dc
                deffects[lbl] = _eff
                ifaces_of[lbl] = _ifs
                dsumm[lbl] = sd.intervention_summary(
                    list(g), [m["name"] for m in active.get(lbl, [])], _le,
                    values[lbl], _dc)
                say(f"    {lbl:22s} diagnostic_case={_dc['diagnostic_case']}"
                    f"  ({_dc['diagnostic_basis'][:110]})")
                _cr = cond_rows.get(lbl) or {}
                _cb = sd.system_snapshot(_cr.get("before"), thr) if _cr else \
                    sd.system_snapshot(None, thr)
                _ca = sd.system_snapshot(_cr.get("after"), thr) if _cr else \
                    sd.system_snapshot(None, thr)
                _ceff = (sd.spec_effects(_cr.get("before"), _cr.get("after"),
                                         thr, direc) if _cr else
                         sd.spec_effects(None, None, thr, direc))
                _dnl = sd.dnl_context(boundary, (b0.get("raws_after") or {}
                                                 ).get("cdac"), inc, _pr)
                exp.record_intervention(
                    round=rnd, coalition_members=list(g),
                    system_before=_sb,
                    system_after_standalone=_sa,
                    system_spec_effects=_eff,
                    local_before={k: v["before"] for k, v in _le.items()},
                    local_after={k: v["after"] for k, v in _le.items()},
                    local_effects=_le,
                    case_a_diagnostic=_diag,
                    diagnostic_case=_dc["diagnostic_case"],
                    diagnostic_basis=_dc["diagnostic_basis"],
                    policy_objective=_dc["policy_objective"],
                    intervention_summary=dsumm[lbl],
                    system_before_conditional=_cb,
                    system_after_conditional=_ca,
                    conditional_spec_effects=_ceff,
                    conditional_reused_standalone=_cr.get(
                        "reused_standalone", sd.NOT_AVAILABLE),
                    cdac_dnl_context=_dnl,
                    partition=[list(x) for x in partition],
                    active_metrics=[m["name"] for m in active.get(lbl, [])],
                    x_t_eval_index=inc["eval_index"],
                    best_local_patch={p: float(v) for p, v in
                                      b0["best_x"].items()},
                    J_local_before=b0["J_local_before"],
                    J_local_after=b0["J_local_after"],
                    delta_J_local=b0["delta_J_local"],
                    n_local_evals=(b0["init"]["preferred_samples"]
                                   + b0["init"]["global_samples"]),
                    local_improved=b0["status"]["improved"],
                    run_status=b0["status"]["run_status"],
                    V_standalone=values[lbl], conditional_V=vcond,
                    accepted_into_round_candidate=acc, rejection_reason=rej,
                    mismatch_case=case["case"], case_reading=case["reading"],
                    within_coalition_contribution=contribs.get(lbl),
                    interface_states=[{"interface": s["interface"],
                                       "status": s["status"],
                                       "gap": s.get("gap")}
                                      for s in states
                                      if s.get("producer") in g
                                      or s.get("consumer") in g],
                    boundary_context_at_search=dict(boundary),
                    boundary_context_at_conditional_eval=(
                        dict(boundary) if not accepted else
                        "changed by accepted patches; not re-measured this "
                        "round"),
                    stale_context=bool(accepted and lbl not in accepted[:1]),
                    n_params_changed=b0["n_params_changed"])
            for s in states:
                exp.record_interface(
                    round=rnd, partition=[list(x) for x in partition],
                    producer=s.get("producer"), consumer=s.get("consumer"),
                    quantity=s.get("quantity"), status=s.get("status"),
                    gap=s.get("gap"), constrainable=s.get("constrainable"),
                    observed_capability=s.get("observed_capability"),
                    acceptable_range=s.get("acceptable_range"),
                    evidence_ids=s.get("evidence_ids"),
                    boundary_context=dict(boundary))
            say(f"  experience ledger: {exp.counts()}")

        _cat1 = (ledger.snapshot() or {}).get("by_category") or {}
        _actual_local = (float(_cat1.get(CoopLedger.AGENT_LOCAL, 0.0)
                               - _cat0.get(CoopLedger.AGENT_LOCAL, 0.0))
                         + float(_cat1.get(CoopLedger.AGENT_PATCH, 0.0)
                                 - _cat0.get(CoopLedger.AGENT_PATCH, 0.0)))
        returned = min(skipped_total, max(0.0, ledger.remaining() - 6.0))
        selbudget = {
            "planned_local_AES": round(planned_total, 6),
            "actual_local_AES": round(_actual_local, 6),
            "skipped_local_AES": round(skipped_total, 6),
            "returned_to_full_bo_AES": round(returned, 6),
            "run_coalitions": list(run_lbls),
            "skip_coalitions": list(skip_lbls),
            "base_full_bo_segment": int(fullbo_segment),
            "per_coalition_planned": {l: costs[l] for l in labels_r}}
        if skip_lbls:
            say(f"\n  SKIP accounting: planned {planned_total:.3f} AES, "
                f"actual local+patch {_actual_local:.3f} AES, "
                f"skipped {skipped_total:.3f} AES -> "
                f"{returned:.3f} AES returned to the Full BO segment")

        say(f"\n=== STAGE 7  persistent 54-D Full BO segment")
        seg_budget = min(fullbo_segment + returned,
                         max(0.0, ledger.remaining() - 6.0))
        selbudget["full_bo_segment_budget"] = round(seg_budget, 6)
        if returned:
            say(f"    segment budget {fullbo_segment} + {returned:.3f} returned"
                f" = {seg_budget:.3f} AES (same optimizer, same dataset, "
                f"no reset)")
        if seg_budget >= 4:
            got = fbo.advance(int(seg_budget), f"coop_r{rnd}")
            st = fbo.state()
            say(f"    +{got['new_evals']} evaluations, {got['n_bo_iters']} BO "
                f"iterations over all {st['backend_dim']} parameters "
                f"(GP train {got['gp_train_size']}, "
                f"tr_continued={got['tr_continued']})")
            if got["n_bo_iters"] == 0:
                say("    !! n_bo_iters=0 -- this segment was pure "
                    "initialisation, NOT model-based search")
        else:
            say(f"    skipped: only {seg_budget:.3f} AES of segment room left")
        inc2 = fbo.incumbent()
        say(f"    incumbent now eval {inc2['eval_index']} ({inc2['tag']})  "
            f"{inc2['n_met']}/{len(thr)}  mean={inc2['mean_violation']:.7g}")
        say(f"    Full BO resets={fbo.resets}  one_dataset="
            f"{fbo.state()['one_dataset']}  observations="
            f"{fbo.state()['n_observations']}")

        say(f"\n=== STAGE 8  Coordinator revises the partition"
            + ("  [ABLATION fixed_partition: DISABLED, no LLM call]"
               if fixed_partition else ""))
        if fixed_partition:
            prop, rev_log = None, {"skipped_ablation": True}
        else:
            prop, rev_log = ask_next_partition(
                logger, partition, values, contribs, states, failing, history,
                blocks, say, bos=bos, cond_V=cond_V, accepted=accepted,
                cases=cases, exp=exp, rnd=rnd,
                diags=dsumm, effects=deffects, ifaces_of=ifaces_of)
        exp.record_coordinator(
            round=rnd, input_partition=[cp.label(g) for g in partition],
            active_metrics={k: [m["name"] for m in v]
                            for k, v in active.items()},
            V_standalone={k: v for k, v in values.items()},
            unmeasured_standalone={
                k: {"measured": False, "reason": v.get("reason"),
                    "standalone_status": v.get("standalone_status")}
                for k, v in patch_unmeasured.items()},
            V_conditional={k: v for k, v in cond_V.items()},
            delta_J_local={k: bos[k]["delta_J_local"] for k in bos},
            accepted_patches=list(accepted),
            mismatch_cases=cases,
            diagnostic_cases={k: v["diagnostic_case"]
                              for k, v in dcases.items()},
            intervention_summaries=dsumm,
            within_coalition_contribution=contribs,
            interface_conflicts=[s["interface"] for s in states
                                 if s["status"] in (cn.UNRESOLVED_CONFLICT,)],
            interactions=[{k: r[k] for k in
                           ("coalition", "conditioning_coalitions",
                            "standalone_V", "conditional_V",
                            "interaction_delta", "sign_flip")}
                          for r in exp.interactions if r.get("round") == rnd],
            output_partition=[cp.label(g) for g in
                              (prop or [list(g) for g in partition])],
            action=(rev_log.get("parsed") or {}).get("action"),
            reason=(rev_log.get("parsed") or {}).get("reason"),
            metric_hints=(rev_log.get("parsed") or {}).get("metric_hints"),
            recharacterise=(rev_log.get("parsed") or {}).get("recharacterise"))
        nxt = prop or [list(g) for g in partition]
        nv = cp.validate_partition(nxt, blocks, bp, verified["interfaces"],
                                 canonical_params=list(bounds))
        if not nv["valid"]:
            say(f"    proposal invalid ({nv['failed_checks']}); keeping the "
                f"current partition")
            nxt = [list(g) for g in partition]
            nv = cp.validate_partition(nxt, blocks, bp, verified["interfaces"],
                                 canonical_params=list(bounds))
        say(f"    next partition {[cp.label(g) for g in nxt]}  valid={nv['valid']}"
            f"  total_dim={nv['total_dims']}")

        rounds.append({
            "round": rnd, "partition": [cp.label(g) for g in partition],
            "dims": dims, "partition_valid": pv,
            "responsibility": resp,
            "responsibility_llm": resp_log,
            "local_bo_decisions": decisions,
            "local_bo_decision_llm": dec_log,
            "selective_budget": selbudget,
            "boundary": {k: float(v) for k, v in boundary.items()},
            "interface_split": {k: {s: [i["interface"] for i in v[s]]
                                    for s in ("internal", "incoming", "outgoing")}
                                for k, v in split["by_coalition"].items()},
            "active_metric_selection": {"result": sel, "llm": sel_log},
            "negotiation": states, "evidence": evidence.summary(),
            "local_bo": bos, "coalition_values": values,
            "patch_evaluations": patch_rows,
            "patch_unmeasured": patch_unmeasured,
            "standalone_values": {k: v for k, v in values.items()},
            "composition_order": order,
            "composition_trace": comp_trace,
            "accepted_patches": list(accepted),
            "conditional_values": {k: v for k, v in cond_V.items()},
            "mismatch_cases": cases,
            "diagnostic_cases": {k: v["diagnostic_case"]
                                 for k, v in dcases.items()},
            "diagnostic_detail": dcases,
            "intervention_summaries": dsumm,
            "system_before": {k: sd.system_snapshot(inc, thr, jt)
                              for k in patch_rows},
            "system_after_standalone": {
                k: sd.system_snapshot(patch_rows_full.get(k), thr,
                                      patch_rows[k].get("j_credit"))
                for k in patch_rows},
            "system_spec_effects": {
                k: sd.spec_effects(inc, patch_rows_full.get(k), thr, direc)
                for k in patch_rows},
            "local_effects": {
                k: sd.local_effects(active.get(k, []),
                                    bos[k].get("terms_before"),
                                    bos[k].get("terms_after"))
                for k in patch_rows},
            "case_a_diagnostics": {
                k: sd.case_a_diagnostic(
                    benchmark, bos[k]["status"]["improved"], values[k],
                    sd.spec_effects(inc, patch_rows_full.get(k), thr, direc),
                    sd.local_effects(active.get(k, []),
                                     bos[k].get("terms_before"),
                                     bos[k].get("terms_after")))
                for k in patch_rows},
            "conditional_spec_effects": {
                k: sd.spec_effects((cond_rows.get(k) or {}).get("before"),
                                   (cond_rows.get(k) or {}).get("after"),
                                   thr, direc)
                for k in cond_rows},
            "cdac_dnl_context": {
                k: sd.dnl_context(boundary,
                                  (bos[k].get("raws_after") or {}).get("cdac"),
                                  inc, patch_rows_full.get(k))
                for k in patch_rows},
            "agent_candidate": val_hist[-1]["agent_candidate"],
            "improved": imp,
            "within_coalition_contribution": contribs,
            "full_bo_state": fbo.state(),
            "next_partition": [cp.label(g) for g in nxt],
            "revision_llm": rev_log,
            "budget_after": ledger.snapshot()})
        history += (f"    round {rnd}: {[cp.label(g) for g in partition]} -> "
                    f"V_standalone={ {k: round(v, 6) for k, v in values.items()} }, "
                    f"accepted={list(accepted)}, "
                    f"agent candidate improved={imp['improved']}\n")
        partition = nxt

    inc = fbo.incumbent()
    return {"benchmark": benchmark, "seed": seed,
            "method_version": "anaagents",
            "registry": verified["counts"], "rounds": rounds,
            "credit_scalar": credit_scalar,
            "fullbo_warmup": warmup,
            "char_warmstart": charwarm,
            "bottleneck_responsibility": bool(bottleneck_responsibility),
            "guard_satisfied_specs": bool(guard_satisfied_specs),
            "guard_capability": bool(guard_capability),
            "coalition_contracts": bool(coalition_contracts),
            "fixed_partition": bool(fixed_partition),
            "no_composition": bool(no_composition),
            "no_negotiation": bool(no_negotiation),
            "local_values_final": local_values,
            "selective_local": bool(selective_local),
            "coalition_multicond": bool(coalition_multicond),
            "multicond_summary": (mc.summarise(rounds) if coalition_multicond
                                  else None),
            "selective_summary": csel.decision_summary(rounds),
            "partition_history": part_hist, "value_history": val_hist,
            "full_bo_state": fbo.state(),
            "case_a_summary": sd.case_a_summary(rounds),
            "diagnostic_summary": sd.diagnostic_summary(rounds),
            "experience": {"counts": exp.counts(),
                           "files": exp.flush(),
                           "interactions": exp.interactions,
                           "repeated_negative": exp.repeated_negative(),
                           "rule": ("every block simulation is kept, including "
                                    "the ones whose patch was rejected; patch "
                                    "reject != experience discard")},
            "final": {"n_met": inc["n_met"], "n_specs": len(thr),
                      "mean_violation": inc["mean_violation"],
                      "eval_index": inc["eval_index"], "tag": inc["tag"],
                      "specs": inc["specs"], "best_x": inc["x"]},
            "budget": ledger.snapshot(),
            "n_llm_calls": len(logger.records)}
