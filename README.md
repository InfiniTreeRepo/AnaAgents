# AnaAgents

**LLM-Orchestrated Cooperative Optimization for Multi-Block Analog Sizing**

AnaAgents sizes analog circuits that are built from several interacting blocks
(a bandgap feeding an LDO feeding a SAR ADC, an amplifier chain, a reference
shared by several DAC channels). A Coordinator LLM groups the blocks into
coalitions and tells each coalition which failing system specifications it is
responsible for. Coalitions negotiate the operating ranges of the signals that
cross between them, optimize their own parameters with local Bayesian
optimization (BO), and only keep an update if it improves the assembled
circuit. One persistent full-circuit BO runs alongside and is fed every
assembled simulation.

This repository contains the method, the three benchmarks used in the paper,
the raw results of every AnaAgents run in the paper, and the scripts that turn
those results into tables and figures.

```
round t
  Coordinator ──► coalitions Π_t + assigned specs S_C           (LLM)
      │
      ▼
  interface negotiation on boundaries between coalitions        (LLM + SPICE)
      │   producer: attainable range   consumer: acceptable range
      ▼
  coalition-level BO on each coalition's own testbenches         (SPICE)
      │
      ▼
  assembled-circuit check: keep the patch only if V_C > 0        (SPICE)
      │
      ▼
  persistent full-circuit BO segment                             (SPICE)
      │
      └──► credits, interface ranges, J(x_{t+1}) ──► Coordinator (next round)
```

## Results in the paper

Best FoM and specifications met at 500 assembled-equivalent simulations (AES),
median over seeds 0, 1, 2. FoM is the mean normalized shortfall over all specs:
it is ≤ 0, higher is better, and 0 means every spec is met.

| Benchmark | FoM | Specs met |
|---|---:|---:|
| `refdac_big` | −0.0078 | 10/11 |
| `afe_chain` | −0.0033 | 8/9 |
| `bgr_ldo_sar` | −0.0026 | 10/11 |

Ablation on `bgr_ldo_sar` (mean ± sd over three seeds):

| Configuration | FoM | Specs met |
|---|---:|---:|
| No interface negotiation | −0.0386 ± 0.0299 | 8.00 ± 1.41 |
| Fixed coalitions | −0.0192 ± 0.0271 | 9.33 ± 2.36 |
| Full AnaAgents | −0.0100 ± 0.0106 | 9.67 ± 0.47 |

Both tables are rebuilt from the files in `paper_results/` by
`scripts/make_tables_figs.py` (see [Reproduce the tables and figures](#reproduce-the-tables-and-figures)).

## Requirements

- Linux, Python 3.9
- [ngspice](https://ngspice.sourceforge.io/) on `PATH` (the paper used
  ngspice-44.2 built with KLU)
- An OpenAI-compatible chat endpoint serving the LLM. The paper used
  `gpt-oss:120b` through [Ollama](https://ollama.com/) at temperature 0 with an
  8,000-token output limit.

The SKY130 device models the benchmarks need are included under
`layout-aware/eval_engines/pdk/sky130A`.

## Installation

```bash
git clone https://github.com/InfiniTreeRepo/AnaAgents.git
cd AnaAgents
conda env create -f environment.yml
conda activate anaagents
pip install -e .

# Netlists include the PDK by absolute path (ngspice runs them from a scratch
# directory). Rewrite those paths for this checkout -- after every clone or move.
python scripts/fix_netlist_paths.py
python scripts/fix_netlist_paths.py --check     # exit 0 = every path resolves
```

Point the code at your LLM server:

```bash
ollama pull gpt-oss:120b
export ANAAGENTS_LOCAL_LLM_BASE_URL=http://localhost:11434/v1   # Ollama's OpenAI-compatible API
export ANAAGENTS_LLM_FORCE_MODEL=local:gpt-oss:120b
```

## Run AnaAgents

```bash
python -m anaagents.run --benchmark bgr_ldo_sar --seed 0
```

The defaults are the paper's configuration: 500 AES, 6 rounds, full-circuit BO
segments of 70, local BO of 8 evaluations per coalition. Output goes to
`results/anaagents/<benchmark>_s<seed>/`:

| File | Contents |
|---|---|
| `coop_report.json` | final design and specs, every round's partition, credits, negotiation outcomes, budget ledger |
| `coop_log.txt` | human-readable log of every stage |
| `llm_calls.jsonl` | one record per LLM call (phase, model, latency, hashes) |
| `llm_calls.texts.jsonl` | full prompt and response of every LLM call |

The two ablations of the paper:

```bash
python -m anaagents.run --benchmark bgr_ldo_sar --seed 0 --ablate-negotiation  # no interface negotiation
python -m anaagents.run --benchmark bgr_ldo_sar --seed 0 --fixed-partition     # fixed singleton coalitions
```

`scripts/run_paper.sh` runs all of them (3 benchmarks × 3 seeds, plus the
ablations), two at a time by default. A run makes 23–53 LLM calls.

A re-run is not bit-for-bit identical to the stored run with the same seed. Even
with the LLM answers held fixed, the Bayesian-optimization steps can take a
different path, so the trajectory and final FoM can differ from
`paper_results/`. The paper's tables are built from the stored runs (see
below).

## Benchmarks

| Benchmark | Blocks (parameters) | Params | Specs |
|---|---|---:|---:|
| `refdac_big` | beta-multiplier reference (11), shared cascode bias (6), 3 × DAC channel (9 each) | 44 | 11 |
| `afe_chain` | LNA (8), PGA1 (8), PGA2 (8), anti-alias filter (10), comparator (8) | 42 | 9 |
| `bgr_ldo_sar` | bandgap (13), LDO (13), reference generator (5), CDAC (6), comparator (17) | 54 | 11 |

All three are SKY130, TT corner, 1.8 V. The spec targets are in [`configs/thresholds.json`](configs/thresholds.json); a spec
ending in `_min` must be at least its target, `_max` at most.

**Simulation budget (AES).** One assembled-circuit simulation costs 1 AES. A
standalone block simulation costs its measured wall-clock time relative to the
assembled circuit (paper Table II), stored in
[`configs/aes_weights.json`](configs/aes_weights.json). These ratios depend on
the machine; re-measure them on an idle machine with

```bash
python scripts/measure_aes_weights.py bgr_ldo_sar refdac_big afe_chain
```

Without the file, runs stop with an error rather than charge every block
simulation as a full assembled one.

## Reproduce the tables and figures

```bash
python scripts/make_tables_figs.py      # result and ablation tables, per-benchmark figures
cd scripts && python make_panels.py     # three-benchmark and ablation panels
```

Both read `paper_results/` and write to `figures/`:

| Output | Paper |
|---|---|
| `main_results.tex`, `main_results.md` | AnaAgents rows of Table I (per seed and median) |
| `ablation.tex`, `ablation.md` | Table III |
| `fom_vs_aes_all.pdf` | AnaAgents curves of Fig. 4 |
| `ablation_bgr_panels.pdf` | Fig. 5 |

To make the same tables from your own runs, point `RESULTS_DIR` at a directory
with the same layout as `paper_results/`.

## Repository layout

```
configs/              spec targets, AES weights
src/anaagents/
  run.py              entry point of the method
  coop/               coalitions, negotiation, coalition-level and full-circuit BO
  eval/               assembled-circuit evaluator and FoM
  subblocks/          standalone block testbenches
  benchdefs/          benchmark and block definitions
layout-aware/         SPICE netlists, testbench YAMLs and SKY130 models
paper_results/        raw output of every AnaAgents run in the paper
scripts/              run, measure and plot scripts
```

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `ANAAGENTS_LOCAL_LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible endpoint |
| `ANAAGENTS_LLM_FORCE_MODEL` | `local:gpt-oss:120b` | model used by AnaAgents |
| `ANAAGENTS_LLM_TEMPERATURE` | `0.0` | sampling temperature |
| `ANAAGENTS_LLM_MAX_TOKENS` | `8000` | output token limit |
| `ANAAGENTS_THRESHOLD_OVERRIDE` | — | JSON `{benchmark: {spec: value}}` replacing targets for one run; recorded in the report |
| `TMPDIR` | system | ngspice scratch directory |

## Citation

```bibtex
@inproceedings{anaagents2027,
  title     = {{AnaAgents}: {LLM}-Orchestrated Cooperative Optimization for Multi-Block Analog Sizing},
  author    = {Oh, Youngmin and Park, Yuntae and Won, Jihwan and Hwang, Bosun and Kim, Suwan},
  booktitle = {Design, Automation \& Test in Europe Conference (DATE)},
  year      = {2027}
}
```

## License

AnaAgents is released under the Apache License 2.0 (see [LICENSE](LICENSE) and
[NOTICE](NOTICE)); the authors are listed in [AUTHORS](AUTHORS). Third-party
components keep their own licenses; see [THIRD_PARTY.md](THIRD_PARTY.md).
