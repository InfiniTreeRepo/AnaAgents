"""Multi-panel paper figures, in the layout of the reference PDF."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import make_tables_figs as M

OUT = M.OUT
GRID = M.GRID
SEEDS = M.SEEDS

def ylim_for(series):
    """Bottom edge from the bands, ignoring the first 25 AES of free fall."""
    lo = []
    for mu, sd in series:
        for g, m, t in zip(GRID, mu, sd):
            if g >= 25 and m is not None:
                lo.append(m - (t or 0.0))
    return (max(-0.55, (min(lo) if lo else -0.3) - 0.01), 0.012)


PALETTE = M.PALETTE
ORDER = [M.OURS]

plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 13,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11.5,
})

fig, axes = plt.subplots(1, 3, figsize=(18.0, 4.4))
for ax, bench in zip(axes, M.BENCH_META):
    for name in ORDER:
        cur = [c for _, _, c in M.DATA[bench][name] if c]
        if not cur:
            continue
        ours = name == M.OURS
        col = PALETTE.get(name, "#999999")
        mu, sd, _ = M.mean_std(cur, GRID)
        xs = [g for g, v in zip(GRID, mu) if v is not None]
        if not xs:
            continue
        ys = [v for v in mu if v is not None]
        ss = [t for t in sd if t is not None]
        ax.fill_between(xs, [m - t for m, t in zip(ys, ss)],
                        [min(0.0, m + t) for m, t in zip(ys, ss)],
                        color=col, alpha=0.18 if ours else 0.12, lw=0,
                        zorder=4 if ours else 1)
        ax.plot(xs, ys, color=col, lw=3.0 if ours else 1.8, alpha=0.95,
                label=name, zorder=6 if ours else 2)
    ax.set_title(M.TITLES[bench])
    ax.set_xlabel("AES (simulation budget)")
    ax.set_xlim(0, 500)
    ax.set_ylim(-0.30, 0.012)
    ax.axhline(0.0, color="black", lw=0.7, alpha=0.4)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(loc="lower right", frameon=False, ncol=2, handlelength=1.8,
              columnspacing=1.0, labelspacing=0.35)
axes[0].set_ylabel("FoM  (higher is better)")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, "fom_vs_aes_all.%s" % ext), dpi=200)
plt.close(fig)

ABL = [("no_negotiation", "− interface negotiation", "#1f77b4"),
       ("fixed_partition", "− dynamic coalitions", "#e8a13a"),
       ("full", "Ours (full)", "#e8112d")]
rows = []
for tag, label, col in ABL:
    cells = [M.read_ours("bgr_ldo_sar", tag, s) for s in SEEDS]
    rows.append((label, col, [c[0] for c in cells], [c[1] for c in cells],
                 [c[2] for c in cells if c[2]]))

fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
ax = axes[1]
series = []
for label, col, ns, fs, cur in rows:
    if not cur:
        continue
    mu, sd, _ = M.mean_std(cur, GRID)
    xs = [g for g, v in zip(GRID, mu) if v is not None]
    ys = [v for v in mu if v is not None]
    ss = [t for t in sd if t is not None]
    ax.fill_between(xs, [m - t for m, t in zip(ys, ss)],
                    [min(0.0, m + t) for m, t in zip(ys, ss)],
                    color=col, alpha=0.16, lw=0, zorder=1)
    ax.plot(xs, ys, color=col, lw=3.0 if col == "#e8112d" else 2.2,
            ls="-" if col == "#e8112d" else ("--" if col == "#1f77b4" else "-."),
            label=label, zorder=5 if col == "#e8112d" else 3)
    series.append((mu, sd))
ax.set_xlabel("AES (simulation budget)")
ax.set_ylabel("FoM  (higher is better)")
ax.set_xlim(0, 500)
ax.set_ylim(*ylim_for(series))
ax.axhline(0.0, color="black", lw=0.7, alpha=0.5)
ax.grid(alpha=0.25, lw=0.5)
ax.legend(loc="lower right", frameon=True, framealpha=0.9,
          handlelength=1.8, labelspacing=0.35)

ax = axes[0]
vals = [M.stats(r[3])[0] for r in rows]
errs = [M.stats(r[3])[1] for r in rows]
ax.bar(range(len(rows)), vals, yerr=errs, capsize=6, width=0.6,
       color=[r[1] for r in rows], edgecolor="black", lw=0.5)
ax.set_xticks(range(len(rows)))
ax.set_xticklabels(["− interface\nnegotiation", "− dynamic\ncoalitions",
                    "Ours\n(full)"], fontsize=12.5)
ax.set_ylabel("FoM  (mean $\\pm$ sd, higher is better)")
ax.axhline(0.0, color="black", lw=0.7, alpha=0.5)
ax.grid(axis="y", alpha=0.25, lw=0.5)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, "ablation_bgr_panels.%s" % ext), dpi=200)
plt.close(fig)

print("wrote %s/fom_vs_aes_all.{pdf,png} and %s/ablation_bgr_panels.{pdf,png}" % (OUT, OUT))
