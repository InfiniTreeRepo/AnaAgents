#!/usr/bin/env bash
# Every AnaAgents run in the paper: 3 benchmarks x 3 seeds (Table I) and the
# two ablations on bgr_ldo_sar (Table III). Finished cells are skipped, so the
# script can be re-run after an interruption.
#
#   bash scripts/run_paper.sh            # everything
#   JOBS=1 bash scripts/run_paper.sh     # one run at a time
#
# Each run uses 500 AES of SPICE and 23-53 LLM calls. Runs write to
# results/anaagents/ and results/ablation/, the same layout as paper_results/,
# so `RESULTS_DIR=results python scripts/make_tables_figs.py` tabulates them.
set -u
cd "$(dirname "$0")/.."
JOBS=${JOBS:-2}
SEEDS=${SEEDS:-"0 1 2"}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
mkdir -p results/logs

cell () {  # cell <benchmark> <seed> <outdir> [ablation flag]
  local b=$1 s=$2 out=$3 flag=${4:-}
  if [ -e "$out/coop_report.json" ]; then echo "skip  $out"; return; fi
  echo "start $out $flag"
  python -m anaagents.run --benchmark "$b" --seed "$s" --outdir "$out" $flag \
    > "results/logs/$(basename "$out").log" 2>&1
  echo "done  $out rc=$? :: $(grep -E 'FINAL' "results/logs/$(basename "$out").log" | tail -1)"
}

queue () {
  for s in $SEEDS; do
    for b in refdac_big afe_chain bgr_ldo_sar; do
      echo "$b $s results/anaagents/${b}_s$s"
    done
    echo "bgr_ldo_sar $s results/ablation/bgr_ldo_sar_no_negotiation_s$s --ablate-negotiation"
    echo "bgr_ldo_sar $s results/ablation/bgr_ldo_sar_fixed_partition_s$s --fixed-partition"
  done
}

queue | while read -r b s out flag; do
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 10; done
  cell "$b" "$s" "$out" "$flag" &
  sleep 5
done
wait
