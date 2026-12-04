"""Measure AES block weights = (block-alone sim time) / (composed sim time)."""
import time, json, statistics as st, sys
from anaagents.eval.composed import ComposedEvaluator
from anaagents.subblocks import bgr_ldo, sar, afe_chain as afe_b
from anaagents.subblocks import refdac_big as refdac_b

BLOCKS = {
  "bgr_ldo_sar": {"bandgap": bgr_ldo.eval_bandgap, "ldo": bgr_ldo.eval_ldo,
                  "refgen": sar.eval_refgen, "cdac": sar.eval_cdac, "comparator": sar.eval_comparator},
  "afe_chain": {"lna": afe_b.eval_lna, "pga1": afe_b.eval_pga1, "pga2": afe_b.eval_pga2,
                "filt": afe_b.eval_filt, "comp": getattr(afe_b, "eval_comp", getattr(afe_b, "eval_comparator", None))},
  "refdac_big": {"ref": refdac_b.eval_ref, "dac_channel": refdac_b.eval_dac_channel},
}
BENCH = sys.argv[1:] if len(sys.argv) > 1 else ["refdac_big", "afe_chain", "bgr_ldo_sar"]


def timed(fn, x, reps=3, retries=1):
    """min over `reps` successful calls; retries the whole set on failure."""
    for _ in range(retries):
        ts = []
        ok = True
        for _r in range(reps):
            t = time.perf_counter()
            try:
                fn(x)
            except Exception as e:
                ok = False
                break
            ts.append(time.perf_counter() - t)
        if ok and ts:
            return min(ts)
    return None


path = "configs/aes_weights.json"
try:
    out = json.load(open(path))
except (OSError, ValueError):
    out = {}
out.setdefault("W_BLOCK_per_benchmark", {})
out.setdefault("composed_sim_sec", {})
out.setdefault("block_sim_sec", {})
out.setdefault("failed", [])
out["point"] = "nominal"
out["failed"] = [f for f in out["failed"] if f.split(":")[0] not in BENCH]
for b in BENCH:
    ev = ComposedEvaluator(b, spec_target="hard")
    nom = ev.nominal
    ct = timed(ev.evaluate, nom, reps=3, retries=8)
    if ct is None:
        out["failed"].append(f"{b}:composed"); print(f"{b:12s} composed FAILED"); continue
    out["composed_sim_sec"][b] = round(ct, 3)
    bts = {}
    for bn, fn in BLOCKS[b].items():
        if fn is None:
            continue
        bt = timed(fn, None, reps=3, retries=4)
        if bt is None:
            out["failed"].append(f"{b}:block:{bn}")
        else:
            bts[bn] = round(bt, 3)
    out["block_sim_sec"][b] = bts
    if bts:
        weights = {bn: round(v / ct, 4) for bn, v in bts.items()}
        out["W_BLOCK_per_benchmark"][b] = {"per_block": weights, "mean": round(st.mean(weights.values()), 4)}
        print(f"{b:12s} composed={ct:.2f}s blocks={bts} weight_mean={out['W_BLOCK_per_benchmark'][b]['mean']}")
    else:
        out["failed"].append(f"{b}:all_blocks"); print(f"{b:12s} composed={ct:.2f}s but ALL blocks FAILED")

json.dump(out, open(path, "w"), indent=2)
print("\nsaved", path)
print("FAILED:", out["failed"] if out["failed"] else "none")
