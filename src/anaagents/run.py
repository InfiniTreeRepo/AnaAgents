"""AnaAgents -- run the cooperative multi-agent sizing method on one benchmark."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

from anaagents.paths import REPO, AES_WEIGHTS


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--benchmark", required=True,
                    choices=("refdac_big", "afe_chain", "bgr_ldo_sar"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aes-cap", type=float, default=500.0,
                    help="total simulation budget in AES (paper: 500)")
    ap.add_argument("--outdir", default=None,
                    help="default: results/anaagents/<benchmark>_s<seed>")
    ap.add_argument("--segment", type=int, default=70,
                    help="assembled evaluations per full-circuit BO segment")
    ap.add_argument("--local-budget", type=int, default=8,
                    help="local evaluations per coalition-level BO")
    ap.add_argument("--max-rounds", type=int, default=6)
    ap.add_argument("--fixed-partition", action="store_true",
                    help="ABLATION: every block is its own coalition and the "
                         "partition is never revised")
    ap.add_argument("--ablate-negotiation", action="store_true",
                    help="ABLATION: skip interface negotiation entirely")
    args = ap.parse_args(argv)

    from anaagents.coop import coop_v3
    from anaagents.coop.budget import CoopLedger
    from anaagents.coop.full_bo import PersistentFullBO
    from anaagents.coop.llm_log import LLMLogger
    from anaagents.coop.profiles import apply_coop_ownership, profile_for
    from anaagents.orchestrator.agentic_loop import _setup

    bench, seed = args.benchmark, args.seed
    out = Path(args.outdir or REPO / "results" / "anaagents" / f"{bench}_s{seed}")
    out.mkdir(parents=True, exist_ok=True)
    logger = LLMLogger(out / "llm_calls.jsonl")
    lines: List[str] = []

    def say(msg=""):
        print(msg, flush=True)
        lines.append(str(msg))

    ctx = _setup(bench, "hard", str(AES_WEIGHTS))
    prof = profile_for(bench)
    own = apply_coop_ownership(bench, ctx.block_params,
                               canonical=list(ctx.base_bounds))
    ctx.block_params.clear()
    ctx.block_params.update(own["block_params"])
    thr = {s: float(v) for s, v in ctx.ev.target_specs.items()}
    direc = dict(ctx.ev._spec_dir)
    ledger = CoopLedger(cap=float(args.aes_cap), block_weights=ctx.aes_weights,
                        non_fullbo_target_frac=0.30)
    say(f"=== AnaAgents  {bench} seed {seed}  AES cap {args.aes_cap}  "
        f"thresholds {ctx.ev.threshold_mode}")
    say(f"  ownership: {own['owned_dim']} parameters over {len(own['dims'])} "
        f"blocks  dims={own['dims']}")
    backend = PersistentFullBO(ctx.ev, ctx.base_bounds, ctx.target_specs,
                               ctx.ev._spec_dir, ledger, ctx.log_params,
                               ctx.int_params, seed, 25, say,
                               constraints_from_spec=None)
    rep = coop_v3.run(ctx, prof, bench, seed, out, ledger, logger, say, thr,
                      direc,
                      fullbo_segment=int(args.segment),
                      local_evals=int(args.local_budget),
                      max_rounds=int(args.max_rounds),
                      backend=backend,
                      credit_scalar="lexicographic",
                      selective_local=True,
                      coalition_multicond=True,
                      bottleneck_responsibility=True,
                      guard_capability=True,
                      coalition_contracts=True,
                      fixed_partition=bool(args.fixed_partition),
                      no_negotiation=bool(args.ablate_negotiation))
    rep["threshold_mode"] = ctx.ev.threshold_mode
    (out / "coop_report.json").write_text(
        json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    (out / "coop_log.txt").write_text("\n".join(lines) + "\n")
    if "error" in rep:
        say(f"\n!! {rep['error']}: {rep.get('details')}")
        return 1
    f = rep["final"]
    say(f"\n[AnaAgents] FINAL {f['n_met']}/{f['n_specs']} specs  "
        f"FoM={-float(f['mean_violation']):.4f}  "
        f"AES={rep['budget'].get('used')}  -> {out}/coop_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
