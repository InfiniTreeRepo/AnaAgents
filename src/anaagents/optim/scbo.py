"""SCBO-style constrained trust-region Bayesian optimization backend."""
from __future__ import annotations

import math
import warnings
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

try:
    import torch
    from botorch.acquisition.analytic import LogConstrainedExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.model_list_gp_regression import ModelListGP
    from botorch.models.transforms.outcome import Standardize
    from botorch.optim import optimize_acqf
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from gpytorch.mlls.sum_marginal_log_likelihood import SumMarginalLogLikelihood
    from torch.quasirandom import SobolEngine
except ImportError as exc:
    raise ImportError(
        "anaagents.optim.scbo requires the 'optim' extra (torch, botorch, gpytorch). "
        "Install with: pip install -e '.[optim]'"
    ) from exc

try:
    import os as _os
    torch.set_num_threads(int(_os.environ.get("ANAAGENTS_TORCH_THREADS", "6")))
except Exception:
    pass

_DTYPE = torch.double
_DEVICE = torch.device("cpu")


class _Space:
    """Maps between SI param dicts and a normalized [0,1]^d vector on base_bounds."""

    def __init__(
        self,
        base_bounds: Dict[str, Tuple[float, float]],
        log_params: Set[str],
        int_params: Set[str],
    ) -> None:
        self.names: List[str] = list(base_bounds.keys())
        self.log = set(log_params)
        self.integer = set(int_params)
        lo = np.empty(len(self.names), dtype=np.float64)
        hi = np.empty(len(self.names), dtype=np.float64)
        for i, n in enumerate(self.names):
            a, b = float(base_bounds[n][0]), float(base_bounds[n][1])
            if b < a:
                a, b = b, a
            if n in self.log:
                if a <= 0.0:
                    raise ValueError(
                        f"log-param {n!r} needs a strictly positive lower "
                        f"bound, got {a}"
                    )
                a, b = math.log10(a), math.log10(b)
            lo[i], hi[i] = a, b
        self._lo = lo
        self._hi = hi
        self._span = np.maximum(hi - lo, 1e-300)

    @property
    def dim(self) -> int:
        return len(self.names)

    def to_unit(self, params: Dict[str, float]) -> np.ndarray:
        """SI param dict -> [0,1]^d vector (clipped to the base box)."""
        v = np.empty(self.dim, dtype=np.float64)
        for i, n in enumerate(self.names):
            x = float(params[n])
            if n in self.log:
                x = math.log10(x)
            v[i] = x
        return np.clip((v - self._lo) / self._span, 0.0, 1.0)

    def to_params(self, x_unit: np.ndarray) -> Dict[str, float]:
        """[0,1]^d vector -> SI param dict (int_params rounded, base-box clipped)."""
        x = np.clip(np.asarray(x_unit, dtype=np.float64), 0.0, 1.0)
        raw = self._lo + x * self._span
        out: Dict[str, float] = {}
        for i, n in enumerate(self.names):
            val = raw[i]
            if n in self.log:
                val = 10.0 ** val
            if n in self.integer:
                val = float(int(round(val)))
            out[n] = float(val)
        return out


class _TRState:
    """One axis-aligned trust region, per-axis half-widths in unit space."""

    def __init__(
        self,
        half: np.ndarray,
        allow_expansion: bool,
        outer_lb: np.ndarray,
        outer_ub: np.ndarray,
        succ_tol: int = 3,
        fail_tol: int = 3,
    ) -> None:
        self.half0 = np.array(half, dtype=np.float64)
        self.half = np.array(half, dtype=np.float64)
        self.allow_expansion = allow_expansion
        self.outer_lb = np.array(outer_lb, dtype=np.float64)
        self.outer_ub = np.array(outer_ub, dtype=np.float64)
        self.succ_tol = succ_tol
        self.fail_tol = fail_tol
        self.succ = 0
        self.fail = 0
        self.best = float("inf")
        self.half_min = 0.5 ** 7

    def _cap(self) -> np.ndarray:
        return np.full_like(self.half, 0.5)

    def update(self, new_best: float) -> None:
        improved = new_best < self.best - 1e-9 * (abs(self.best) + 1e-12)
        if improved:
            self.succ += 1
            self.fail = 0
        else:
            self.succ = 0
            self.fail += 1
        if self.succ >= self.succ_tol:
            if self.allow_expansion:
                self.half = np.minimum(2.0 * self.half, self._cap())
            self.succ = 0
        if self.fail >= self.fail_tol:
            self.half = self.half / 2.0
            self.fail = 0
        self.best = min(self.best, new_best)

    @property
    def collapsed(self) -> bool:
        return float(np.mean(self.half)) < self.half_min

    def box(self, center: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """TR bounds around `center`, clipped to the outer containment region."""
        half = np.minimum(self.half, self._cap())
        c = np.clip(center, self.outer_lb, self.outer_ub)
        lb = np.clip(c - half, self.outer_lb, self.outer_ub)
        ub = np.clip(c + half, self.outer_lb, self.outer_ub)
        deg = ub - lb < 1e-9
        ub[deg] = np.minimum(self.outer_ub[deg], lb[deg] + 1e-6)
        lb[deg] = np.maximum(self.outer_lb[deg], ub[deg] - 1e-6)
        return lb, ub


def run_scbo(
    objective: Callable[[Dict[str, float]], float],
    constraints: Callable[[Dict[str, float]], Dict[str, float]],
    base_bounds: Dict[str, Tuple[float, float]],
    soft_prior: Optional[Dict[str, Dict[str, float]]] = None,
    log_params: Optional[Set[str]] = None,
    int_params: Optional[Set[str]] = None,
    budget: int = 200,
    allow_expansion: bool = True,
    n_init: Optional[int] = None,
    seed: int = 0,
    prior_evals: Optional[List[Dict[str, Any]]] = None,
    resume_state: Optional[Any] = None,
    orchestration_hook: Optional[Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
    orchestration_points: Tuple[int, ...] = (),
    aux_log: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Constrained trust-region BO over a reduced (soft-prior) design space."""
    log_params = set(log_params or ())
    int_params = set(int_params or ())
    space = _Space(base_bounds, log_params, int_params)
    d = space.dim

    torch.manual_seed(seed)

    con_names: List[str] = []
    history: List[Dict[str, Any]] = []
    X_unit: List[np.ndarray] = []
    F_obj: List[float] = []
    C_vals: List[List[float]] = []

    best_x: Optional[Dict[str, float]] = None
    best_obj = float("inf")
    best_feasible = False

    def _feasible(cvec: List[float]) -> bool:
        return all(c <= 0.0 for c in cvec) if cvec else True

    def _max_viol(cvec: List[float]) -> float:
        return max((c for c in cvec), default=0.0)

    def evaluate(x_unit: np.ndarray) -> Tuple[float, List[float]]:
        nonlocal con_names, best_x, best_obj, best_feasible
        params = space.to_params(x_unit)
        obj = float(objective(params))
        cdict = constraints(params) or {}
        if not con_names and cdict:
            con_names = list(cdict.keys())
        cvec = [float(cdict[n]) for n in con_names]
        feas = _feasible(cvec)
        x_snap = space.to_unit(params)
        X_unit.append(x_snap)
        F_obj.append(obj)
        C_vals.append(cvec)
        history.append(
            {
                "x": params,
                "obj": obj,
                "feasible": feas,
                "max_viol": _max_viol(cvec),
                "cons": dict(zip(con_names, cvec)),
            }
        )
        _consider_incumbent(params, obj, cvec, feas)
        return obj, cvec

    def _consider_incumbent(
        params: Dict[str, float], obj: float, cvec: List[float], feas: bool
    ) -> None:
        nonlocal best_x, best_obj, best_feasible
        if best_x is None:
            best_x, best_obj, best_feasible = params, obj, feas
            return
        if feas and not best_feasible:
            best_x, best_obj, best_feasible = params, obj, feas
        elif feas and best_feasible:
            if obj < best_obj:
                best_x, best_obj = params, obj
        elif (not feas) and (not best_feasible):
            if _max_viol(cvec) < _max_viol(_con_of(best_x)):
                best_x, best_obj, best_feasible = params, obj, feas

    _con_cache: Dict[int, List[float]] = {}

    def _con_of(params: Optional[Dict[str, float]]) -> List[float]:
        if params is None:
            return []
        return _con_cache.get(id(params), [])

    def _eval(x_unit: np.ndarray) -> Tuple[float, List[float]]:
        params_before = len(history)
        obj, cvec = evaluate(x_unit)
        _con_cache[id(history[params_before]["x"])] = cvec
        return obj, cvec

    def _merit(obj: float, cvec: List[float]) -> float:
        v = _max_viol(cvec)
        if v <= 0.0:
            return obj
        return abs(best_obj if math.isfinite(best_obj) else 0.0) + 1.0 + v

    if soft_prior:
        sp_lo = np.empty(d)
        sp_hi = np.empty(d)
        center_params: Dict[str, float] = {}
        for i, n in enumerate(space.names):
            if n in soft_prior:
                sp = soft_prior[n]
                lo_u = space.to_unit(_fill(space, n, float(sp["lo"])))[i]
                hi_u = space.to_unit(_fill(space, n, float(sp["hi"])))[i]
                sp_lo[i] = min(lo_u, hi_u)
                sp_hi[i] = max(lo_u, hi_u)
                center_params[n] = float(sp["center"])
            else:
                sp_lo[i], sp_hi[i] = 0.0, 1.0
                center_params[n] = space.to_params(_mid_unit(d))[n]
        init_lb, init_ub = sp_lo, sp_hi
        init_half = np.maximum((sp_hi - sp_lo) / 2.0, 1e-6)
        warm_center = space.to_unit(center_params)
    else:
        init_lb = np.zeros(d)
        init_ub = np.ones(d)
        init_half = np.full(d, 0.5)
        warm_center = None

    if allow_expansion:
        outer_lb = np.zeros(d)
        outer_ub = np.ones(d)
    else:
        outer_lb = np.array(init_lb, dtype=np.float64)
        outer_ub = np.array(init_ub, dtype=np.float64)

    if resume_state is not None:
        state = resume_state
        warm_center = None
    else:
        state = _TRState(
            half=init_half,
            allow_expansion=allow_expansion,
            outer_lb=outer_lb,
            outer_ub=outer_ub,
        )

    if resume_state is not None:
        n_init = 0
    elif n_init is None:
        n_init = min(2 * d + 2, max(4, budget // 3))
    if resume_state is None:
        n_init = max(1, min(n_init, budget))

    init_pts: List[np.ndarray] = []
    if warm_center is not None:
        init_pts.append(np.clip(warm_center, 0.0, 1.0))
    n_prior_avail = len(prior_evals or [])
    if n_prior_avail and resume_state is None:
        n_init = max(1, n_init - n_prior_avail)
    n_sobol = max(0, n_init - len(init_pts))
    if n_sobol > 0:
        sob = SobolEngine(dimension=d, scramble=True, seed=seed)
        u = sob.draw(n_sobol).numpy().astype(np.float64)
        u = init_lb + u * (init_ub - init_lb)
        init_pts.extend(list(u))

    for x in init_pts:
        if len(history) >= budget:
            break
        obj, cvec = _eval(x)
        state.best = min(state.best, _merit(obj, cvec))

    n_prior = 0
    for pe in (prior_evals or []):
        if not isinstance(pe, dict):
            continue
        try:
            params = dict(pe["x"])
            obj = float(pe["obj"])
            cdict = dict(pe.get("cons") or {})
        except Exception:
            continue
        if any(n not in cdict for n in con_names):
            continue
        cvec = [float(cdict[n]) for n in con_names]
        try:
            x_u = space.to_unit(params)
        except Exception:
            continue
        X_unit.append(x_u)
        F_obj.append(obj)
        C_vals.append(cvec)
        _consider_incumbent(params, obj, cvec, _feasible(cvec))
        n_prior += 1

    def _aux_box_from_proposal(prop: Dict[str, Any]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Turn an agent proposal into a unit-space box."""
        if not isinstance(prop, dict):
            return None
        bnds = prop.get("bounds") or {}
        if not bnds:
            return None
        base_params = dict(best_x) if best_x is not None else space.to_params(_mid_unit(d))
        base_params.update({k: float(v) for k, v in (prop.get("center") or {}).items()
                            if k in base_params})
        try:
            c_unit = np.clip(space.to_unit(base_params), 0.0, 1.0)
        except Exception:
            return None
        lb_a = c_unit.copy()
        ub_a = c_unit.copy()
        names = space.names if hasattr(space, "names") else list(base_bounds.keys())
        idx_of = {n: i for i, n in enumerate(names)}
        for n, rng in bnds.items():
            i = idx_of.get(n)
            if i is None:
                continue
            try:
                lo, hi = float(rng[0]), float(rng[1])
            except Exception:
                continue
            p_lo = dict(base_params); p_lo[n] = lo
            p_hi = dict(base_params); p_hi[n] = hi
            try:
                u_lo = float(np.clip(space.to_unit(p_lo)[i], 0.0, 1.0))
                u_hi = float(np.clip(space.to_unit(p_hi)[i], 0.0, 1.0))
            except Exception:
                continue
            lb_a[i], ub_a[i] = min(u_lo, u_hi), max(u_lo, u_hi)
        ub_a = np.maximum(ub_a, lb_a + 1e-9)
        return lb_a, ub_a

    n_bo_iters = 0
    n_acqf_fallbacks = 0
    aux_box: Optional[Tuple[np.ndarray, np.ndarray]] = None
    _orch_done: Set[int] = set()
    _orch_pts = set(int(p) for p in orchestration_points)
    n_agent_sel = 0
    while len(history) < budget:
        if state.collapsed:
            state = _restart(allow_expansion, init_half, outer_lb, outer_ub)

        if orchestration_hook is not None:
            _ne = len(history)
            _due = [p for p in _orch_pts if p <= _ne and p not in _orch_done]
            if _due:
                for p in sorted(_due):
                    _orch_done.add(p)
                try:
                    prop = orchestration_hook({
                        "n_eval": _ne,
                        "incumbent_x": dict(best_x) if best_x is not None else {},
                        "best_obj": float(best_obj),
                        "best_feasible": bool(best_feasible),
                        "con_names": list(con_names),
                        "history": history,
                    })
                except Exception:
                    prop = None
                new_box = _aux_box_from_proposal(prop) if prop else None
                if new_box is not None:
                    aux_box = new_box

        center = _incumbent_center(X_unit, F_obj, C_vals)
        lb, ub = state.box(center)
        boxes = [(lb, ub)]
        if aux_box is not None:
            boxes.append(aux_box)
        x_next, ok, box_idx, avals = _propose_multi(
            np.asarray(X_unit), np.asarray(F_obj), C_vals, con_names, boxes, seed
        )
        if not ok:
            n_acqf_fallbacks += 1
        source = "AGENT" if (box_idx == 1 and aux_box is not None) else "MAIN"
        _inc_before = best_obj
        obj, cvec = _eval(x_next)
        if source == "MAIN":
            state.update(_merit(obj, cvec))
        else:
            n_agent_sel += 1
        n_bo_iters += 1
        if aux_log is not None:
            aux_log.append({
                "eval_index": len(history),
                "source": source,
                "acq_main": (avals[0] if len(avals) > 0 else None),
                "acq_agent": (avals[1] if len(avals) > 1 else None),
                "aux_active": aux_box is not None,
                "obj": float(obj),
                "incumbent_improved": bool(best_obj < _inc_before - 1e-12),
                "best_obj": float(best_obj),
            })

    n_eval = len(history)
    return {
        "best_x": best_x if best_x is not None else {},
        "best_obj": best_obj,
        "best_feasible": bool(best_feasible),
        "history": history,
        "n_eval": n_eval,
        "n_bo_iters": n_bo_iters,
        "n_init": len(init_pts),
        "n_prior_evals": n_prior,
        "n_acqf_fallbacks": n_acqf_fallbacks,
        "n_agent_selected": n_agent_sel,
        "tr_state": state,
    }


def _fill(space: "_Space", name: str, value: float) -> Dict[str, float]:
    """A full param dict at the base-box midpoint, with one axis overridden."""
    params = dict(space.to_params(_mid_unit(space.dim)))
    params[name] = value
    return params


def _mid_unit(d: int) -> np.ndarray:
    """Unit-space midpoint of the base box (all axes at 0.5)."""
    return np.full(d, 0.5)


def _incumbent_center(
    X_unit: List[np.ndarray], F_obj: List[float], C_vals: List[List[float]]
) -> np.ndarray:
    """Unit-space center for the trust region: the best feasible point if any, else the least-infeasible point."""
    feas_idx = [
        i for i, c in enumerate(C_vals) if (not c) or all(v <= 0.0 for v in c)
    ]
    if feas_idx:
        i = min(feas_idx, key=lambda k: F_obj[k])
    else:
        i = min(range(len(C_vals)), key=lambda k: max(C_vals[k], default=0.0))
    return np.asarray(X_unit[i], dtype=np.float64)


def _propose_multi(
    X: np.ndarray,
    Y: np.ndarray,
    C_vals: List[List[float]],
    con_names: List[str],
    boxes: List[Tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> Tuple[np.ndarray, bool, int, List[float]]:
    """Constrained-BO candidate arbitration across one OR MORE boxes."""
    d = X.shape[1]
    _CAP = 160
    n_hist = X.shape[0]
    if n_hist > _CAP:
        _feas = {
            i for i, c in enumerate(C_vals)
            if (not c) or all(v <= 0.0 for v in c)
        }
        _order = sorted(range(n_hist), key=lambda k: (0 if k in _feas else 1, Y[k]))
        _keep = set(_order[: _CAP // 2])
        _keep |= set(range(n_hist - (_CAP - _CAP // 2), n_hist))
        _idx = sorted(_keep)
        X = X[_idx]
        Y = Y[_idx]
        C_vals = [C_vals[i] for i in _idx]
    try:
        Xt = torch.tensor(X, dtype=_DTYPE, device=_DEVICE)
        Yt = torch.tensor(-Y, dtype=_DTYPE, device=_DEVICE).unsqueeze(-1)
        obj_gp = SingleTaskGP(Xt, Yt, outcome_transform=Standardize(m=1))

        if con_names:
            C = np.asarray(C_vals, dtype=np.float64)
            con_gps = []
            for j in range(C.shape[1]):
                Cj = torch.tensor(C[:, j], dtype=_DTYPE, device=_DEVICE).unsqueeze(-1)
                con_gps.append(
                    SingleTaskGP(Xt, Cj, outcome_transform=Standardize(m=1))
                )
            model = ModelListGP(obj_gp, *con_gps)
            mll = SumMarginalLogLikelihood(model.likelihood, model)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit_gpytorch_mll(mll)
            acq = LogConstrainedExpectedImprovement(
                model=model,
                best_f=float((-Y).max()),
                objective_index=0,
                constraints={j + 1: (None, 0.0) for j in range(C.shape[1])},
                maximize=True,
            )
        else:
            mll = ExactMarginalLogLikelihood(obj_gp.likelihood, obj_gp)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit_gpytorch_mll(mll)
            from botorch.acquisition.analytic import LogExpectedImprovement

            acq = LogExpectedImprovement(model=obj_gp, best_f=float((-Y).max()))

        cands: List[np.ndarray] = []
        avals: List[float] = []

        def _solve(blb, bub):
            bounds_t = torch.tensor(np.stack([blb, bub]), dtype=_DTYPE, device=_DEVICE)
            cand, aval = optimize_acqf(
                acq_function=acq,
                bounds=bounds_t,
                q=1,
                num_restarts=5,
                raw_samples=256,
                timeout_sec=45.0,
            )
            x = cand.detach().cpu().numpy().reshape(-1).astype(np.float64)
            return np.clip(x, blb, bub), float(aval.detach().cpu().reshape(-1)[0])

        x0, a0 = _solve(*boxes[0])
        cands.append(x0); avals.append(a0)
        if len(boxes) > 1:
            _rng_after_main = torch.get_rng_state()
            for (blb, bub) in boxes[1:]:
                xi, ai = _solve(blb, bub)
                cands.append(xi); avals.append(ai)
            torch.set_rng_state(_rng_after_main)
        best_idx = int(max(range(len(avals)), key=lambda i: avals[i]))
        return cands[best_idx], True, best_idx, avals
    except Exception:
        blb, bub = boxes[0]
        rng = np.random.default_rng(seed + len(X))
        return rng.uniform(blb, bub), False, 0, []


def _restart(
    allow_expansion: bool,
    init_half: np.ndarray,
    outer_lb: np.ndarray,
    outer_ub: np.ndarray,
) -> "_TRState":
    """Collapsed trust region -> fresh region at the initial half-widths."""
    return _TRState(
        half=init_half,
        allow_expansion=allow_expansion,
        outer_lb=outer_lb,
        outer_ub=outer_ub,
    )
