"""Tables and figures of AnaAgents' runs -- no simulation."""
from __future__ import annotations

import glob
import json
import os
import re
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.environ.get("FIG_OUT", "figures")
RES = os.environ.get("RESULTS_DIR", "paper_results")
os.makedirs(OUT, exist_ok=True)
SEEDS = (0, 1, 2)
GRID = [float(x) for x in range(0, 501, 2)]

BENCH_META = {
    "refdac_big": ("", "full"),
    "afe_chain": ("", "full"),
    "bgr_ldo_sar": ("", "full"),
}


def run_dir(bench: str, tag: str, seed: int) -> str:
    """Where one run of ours is stored: the full method or one ablation."""
    if tag == "full":
        return f"{RES}/anaagents/{bench}_s{seed}"
    return f"{RES}/ablation/{bench}_{tag}_s{seed}"
OURS = "Ours (AnaAgents)"


_THR: Dict[str, Tuple[Dict[str, float], Dict[str, str]]] = {}


def thresholds(bench: str):
    """Targets every method is scored against: configs/thresholds.json."""
    if bench not in _THR:
        cfg = json.load(open(os.path.join(os.path.dirname(__file__), "..",
                                          "configs", "thresholds.json")))[bench]
        _THR[bench] = ({k: float(v) for k, v in cfg.items()},
                       {k: ("max" if k.endswith("_max") else "min") for k in cfg})
    return _THR[bench]


def score(spec: Dict[str, float], bench: str) -> Tuple[int, float]:
    """(specs met, FoM) of one design under the benchmark's thresholds."""
    thr, d = thresholds(bench)
    terms = []
    met = 0
    for k, t in thr.items():
        v = spec.get(k)
        if v is None:
            terms.append(-1.0)
            continue
        num = (t - v) if d[k] == "min" else (v - t)
        den = abs(v) + abs(t)
        viol = max(0.0, num / den) if den else 0.0
        terms.append(-viol)
        if viol == 0.0:
            met += 1
    return met, sum(terms) / len(terms)


def read_ours(bench: str, tag: str, seed: int):
    """-> (specs met, FoM, [(AES, best FoM so far)])"""
    p = f"{run_dir(bench, tag, seed)}/coop_report.json"
    if not os.path.exists(p):
        return None, None, []
    r = json.load(open(p))
    f = r.get("final") or {}
    curve, best = [], None
    log = f"{run_dir(bench, tag, seed)}/coop_log.txt"
    if os.path.exists(log):
        for line in open(log, errors="ignore"):
            m = re.search(r"\[fullBO\] eval=\d+ AES=([\d.]+) n_met=\d+/\d+ "
                          r"mean=([\d.eE+-]+)", line)
            if m:
                aes, fom = float(m.group(1)), -float(m.group(2))
                best = fom if best is None else max(best, fom)
                curve.append((aes, best))
    mv = f.get("mean_violation")
    return f.get("n_met"), (None if mv is None else -mv), curve


def bench_title(bench: str, tag: str) -> str:
    """`refdac_big (# Blocks=5, # Parameters=44, 11 specs)` -- every number is"""
    for s_ in SEEDS:
        p_ = f"{run_dir(bench, tag, s_)}/coop_report.json"
        if not os.path.exists(p_):
            continue
        r_ = json.load(open(p_))
        ph = (r_.get("partition_history") or [{}])[0]
        blocks = set()
        for lbl in ph.get("partition", []):
            blocks |= set(str(lbl).split("+"))
        return "%s (# Blocks=%d, # Parameters=%s, %d specs)" % (
            bench, len(blocks), ph.get("total_dim"), len(r_["final"]["specs"]))
    return bench


def stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    m = sum(xs) / len(xs)
    return m, (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5


def median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = len(xs)
    return xs[k // 2] if k % 2 else 0.5 * (xs[k // 2 - 1] + xs[k // 2])


def resample(cur, grid):
    out, i, last = [], 0, None
    for g in grid:
        while i < len(cur) and cur[i][0] <= g:
            last = cur[i][1]
            i += 1
        out.append(last)
    return out


def mean_std(seed_curves, grid):
    cols = [resample(c, grid) for c in seed_curves]
    mu, sd = [], []
    for k in range(len(grid)):
        vals = [c[k] for c in cols if c[k] is not None]
        if not vals:
            mu.append(None); sd.append(None); continue
        m = sum(vals) / len(vals)
        mu.append(m)
        sd.append((sum((x - m) ** 2 for x in vals) / len(vals)) ** 0.5)
    return mu, sd, cols


def rank_marks(values: List[Optional[float]]) -> List[str]:
    """'b' for the best value in the row, 'u' for the second best; ties share."""
    vs = sorted({v for v in values if v is not None}, reverse=True)
    best = vs[0] if vs else None
    second = vs[1] if len(vs) > 1 else None
    out = []
    for v in values:
        out.append("b" if (v is not None and v == best) else
                   ("u" if (v is not None and v == second) else ""))
    return out


def wrap(txt: str, mark: str) -> str:
    if mark == "b":
        return r"$\mathbf{%s}$" % txt
    if mark == "u":
        return r"$\underline{%s}$" % txt
    return "$%s$" % txt


DATA: Dict[str, Dict[str, List[Tuple[Optional[int], Optional[float], list]]]] = {}
TITLES = {}
for bench, (sfx, ourtag) in BENCH_META.items():
    TITLES[bench] = bench_title(bench, ourtag)
    DATA[bench] = {}
    DATA[bench][OURS] = [read_ours(bench, ourtag, s) for s in SEEDS]

NSPEC = {b: len(thresholds(b)[0]) for b in BENCH_META}

methods = [OURS]
md = ["# AnaAgents -- FoM (higher is better, 0 = all specs met), 500 AES, 3 seeds\n",
      "Each cell is one design: its FoM and how many specs it meets."]
for bench in BENCH_META:
    md.append("\n### %s\n" % TITLES[bench])
    md.append("| run | " + " | ".join(methods) + " |")
    md.append("|---" * (len(methods) + 1) + "|")
    for si, s in enumerate(SEEDS):
        md.append("| seed %d FoM | " % s + " | ".join(
            "--" if DATA[bench][m][si][1] is None else "%.4f" % DATA[bench][m][si][1]
            for m in methods) + " |")
        md.append("| seed %d specs | " % s + " | ".join(
            "--" if DATA[bench][m][si][0] is None
            else "%d/%d" % (DATA[bench][m][si][0], NSPEC[bench]) for m in methods) + " |")
    md.append("| **median FoM** | " + " | ".join(
        "--" if median([DATA[bench][m][i][1] for i in range(3)]) is None
        else "%.4f" % median([DATA[bench][m][i][1] for i in range(3)])
        for m in methods) + " |")
    md.append("| **median specs** | " + " | ".join(
        "--" if median([DATA[bench][m][i][0] for i in range(3)]) is None
        else "%g/%d" % (median([DATA[bench][m][i][0] for i in range(3)]), NSPEC[bench])
        for m in methods) + " |")
open(os.path.join(OUT, "main_results.md"), "w").write("\n".join(md) + "\n")

tex = [r"\begin{table}[t]", r"\centering",
       r"\caption{AnaAgents at 500 AES: best FoM and specifications met per seed,",
       r"and the median over seeds. Higher FoM is better; 0 means every",
       r"specification is met.}",
       r"\label{tab:anaagents_results}", r"\small",
       r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
       r"Benchmark & Seed 0 & Seed 1 & Seed 2 & Median \\", r"\midrule"]
for bench in BENCH_META:
    rows = DATA[bench][OURS]
    foms = [r[1] for r in rows]
    mets = [r[0] for r in rows]
    cells = ["--" if f is None else "$%.4f$ (%d/%d)" % (f, n, NSPEC[bench])
             for f, n in zip(foms, mets)]
    mf, mn = median(foms), median(mets)
    cells.append("--" if mf is None else "$%.4f$ (%g/%d)" % (mf, mn, NSPEC[bench]))
    tex.append(r"\texttt{%s} & %s \\" % (bench.replace("_", r"\_"), " & ".join(cells)))
tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(OUT, "main_results.tex"), "w").write("\n".join(tex) + "\n")

PALETTE = {OURS: "crimson"}
for bench in BENCH_META:
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for name in methods:
        cur = [c for _, _, c in DATA[bench][name] if c]
        if not cur:
            continue
        ours = name == OURS
        col = PALETTE.get(name, "#999999")
        mu, sd, _ = mean_std(cur, GRID)
        xs = [g for g, v in zip(GRID, mu) if v is not None]
        if not xs:
            continue
        ys = [v for v in mu if v is not None]
        ss = [t for t in sd if t is not None]
        ax.fill_between(xs, [m - t for m, t in zip(ys, ss)],
                        [min(0.0, m + t) for m, t in zip(ys, ss)],
                        color=col, alpha=0.18 if ours else 0.12, lw=0,
                        zorder=4 if ours else 1)
        ax.plot(xs, ys, color=col, lw=2.4 if ours else 1.4, alpha=0.95,
                label=name, zorder=6 if ours else 2)
    ax.set_xlabel("AES (simulation budget)")
    ax.set_ylabel("FoM  (higher is better)")
    ax.set_title(TITLES[bench], fontsize=10)
    ax.set_xlim(0, 500)
    ax.set_ylim(-0.30, 0.012)
    ax.axhline(0.0, color="black", lw=0.6, alpha=0.4)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=7, loc="lower right", frameon=False, ncol=2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, "fom_vs_aes_%s.%s" % (bench, ext)), dpi=200)
    plt.close(fig)

ABL_BENCH = "bgr_ldo_sar"
ABL = [("no_negotiation", r"$-$ interface negotiation"),
       ("fixed_partition", r"$-$ dynamic coalitions"),
       ("full", "Ours (full)")]
abl = []
for tag, label in ABL:
    cells = [read_ours(ABL_BENCH, tag, s) for s in SEEDS]
    abl.append((label, [c[0] for c in cells], [c[1] for c in cells],
                [c[2] for c in cells if c[2]]))

amd = ["# Ablation -- %s, 3 seeds, 500 AES each\n" % TITLES[ABL_BENCH],
       "FoM is higher-is-better (0 = all specs met). Each variant is the full",
       "method with exactly one mechanism removed. Only this benchmark is shown:",
       "its blocks are the only ones that reach an AGREED interface contract, so",
       "it is the only benchmark where removing negotiation can mean anything.\n",
       "| variant | seed 0 | seed 1 | seed 2 | FoM mean +/- sd | specs met mean +/- sd |",
       "|---|---|---|---|---|---|"]
for label, ns, fs, _ in abl:
    mf, sf = stats(fs)
    mn, sn = stats(ns)
    amd.append("| %s | %s | %s | %s | %s | %s |" % (
        label.replace("$-$", "--"),
        *["--" if n is None else "%.4f (%d/%d)" % (f, n, NSPEC[ABL_BENCH])
          for n, f in zip(ns, fs)],
        "--" if mf is None else "%.4f +/- %.4f" % (mf, sf),
        "--" if mn is None else "%.2f +/- %.2f" % (mn, sn)))
open(os.path.join(OUT, "ablation.md"), "w").write("\n".join(amd) + "\n")

atex = [r"\begin{table}[t]", r"\centering",
        r"\caption{Ablation of the cooperative mechanisms on \texttt{bgr\_ldo\_sar}",
        r"(the only benchmark whose blocks reach an agreed interface contract).",
        r"Each variant removes exactly one mechanism from the full method.",
        r"FoM is higher-is-better; the last columns are mean $\pm$ standard",
        r"deviation over three seeds. Best per row in bold.}",
        r"\label{tab:ablation}", r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{0.94}",
        r"\begin{tabular}{@{}ll ccc@{}}", r"\toprule",
        r"Metric & Run & $-$\,negotiation & $-$\,dyn.\ coalitions & \coin\ (full) \\",
        r"\midrule"]
for metric, idx, f_fmt, m_fmt in (("FoM", 2, "%.4f", "%.4f"),
                                  ("Specs met", 1, "%g", "%.2f")):
    for si, s in enumerate(SEEDS):
        vals = [a[idx][si] for a in abl]
        mk = rank_marks([float(v) if v is not None else None for v in vals])
        cells = []
        for v, m in zip(vals, mk):
            if v is None:
                cells.append("--")
            elif metric == "FoM":
                cells.append(wrap(f_fmt % v, m))
            else:
                cells.append(wrap("%g/%d" % (v, NSPEC[ABL_BENCH]), m))
        lead = metric if si == 0 else ""
        atex.append("%s & %d & %s \\\\" % (lead, s, " & ".join(cells)))
    ms = [stats(a[idx])[0] for a in abl]
    ss = [stats(a[idx])[1] for a in abl]
    mk = rank_marks(ms)
    atex.append(r"& \textbf{Mean} & %s \\" % " & ".join(
        "--" if m is None else wrap((m_fmt + r" \pm " + m_fmt) % (m, sd), k)
        for m, sd, k in zip(ms, ss, mk)))
    atex.append(r"\midrule" if metric == "FoM" else r"\bottomrule")
atex += [r"\end{tabular}", r"\end{table}"]
open(os.path.join(OUT, "ablation.tex"), "w").write("\n".join(atex) + "\n")

fig, ax = plt.subplots(figsize=(4.2, 3.0))
colors = ["#bdbdbd", "#7f7f7f", "crimson"]
vals = [stats(a[2])[0] for a in abl]
errs = [stats(a[2])[1] for a in abl]
ax.bar(range(len(abl)), vals, yerr=errs, capsize=4, width=0.6,
       color=colors, edgecolor="black", lw=0.5)
ax.set_xticks(range(len(abl)))
ax.set_xticklabels(["− interface\nnegotiation", "− dynamic\ncoalitions",
                    "Ours\n(full)"], fontsize=8)
ax.set_ylabel("FoM  (higher is better)")
ax.axhline(0.0, color="black", lw=0.6, alpha=0.4)
ax.grid(axis="y", alpha=0.25, lw=0.5)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, "ablation_bgr_fom.%s" % ext), dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(5.0, 3.4))
for (label, ns, fs, cur), col in zip(abl, colors):
    if not cur:
        continue
    mu, sd, cols = mean_std(cur, GRID)
    for c in cols:
        xs = [g for g, v in zip(GRID, c) if v is not None]
        ys = [v for v in c if v is not None]
        if xs:
            ax.plot(xs, ys, color=col, lw=0.8, alpha=0.28, zorder=1)
    xs = [g for g, v in zip(GRID, mu) if v is not None]
    ys = [v for v in mu if v is not None]
    ax.plot(xs, ys, color=col, lw=2.2, alpha=0.95,
            label=label.replace("$-$", "−"), zorder=5)
ax.set_xlabel("AES (simulation budget)")
ax.set_ylabel("FoM  (higher is better)")
ax.set_xlim(0, 500)
ax.set_ylim(-0.30, 0.012)
ax.axhline(0.0, color="black", lw=0.6, alpha=0.4)
ax.grid(alpha=0.25, lw=0.5)
ax.legend(fontsize=8, frameon=False, loc="lower right")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, "ablation_bgr_fom_vs_aes.%s" % ext), dpi=200)
plt.close(fig)

print("wrote:")
for f in sorted(glob.glob(os.path.join(OUT, "main_results.*"))
                + glob.glob(os.path.join(OUT, "ablation*"))
                + glob.glob(os.path.join(OUT, "fom_vs_aes_*"))):
    print("  ", f)
