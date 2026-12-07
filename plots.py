"""Figures for the README from results/dqo.csv (and results/qaoa.csv if present)."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {  # reference categorical palette, fixed order
    "DAQO": ("#257de0", "-", "o"),
    "DCQO shipped (Y and YZY)": ("#f47230", "--", "s"),
    "DCQO-Y corrected": ("#00b894", "-", "^"),
    "DCQO-YZY corrected": ("#f2a600", "-", "D"),
}
FAMILY_TITLES = {
    "random_qubo": "Random QUBOs, 12 qubits",
    "maxcut": "Weighted Max-Cut, 12 qubits",
    "portfolio": "TNO portfolio QUBOs, 12 qubits",
}


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)


def fig_dqo():
    df = pd.read_csv("results/dqo.csv")
    df = df[df.n == 12]
    m = df.groupby(["family", "layers", "variant"]).p_ground.mean().unstack("variant")
    m["DCQO shipped (Y and YZY)"] = m["DCQO-Y shipped"]
    m["DCQO-Y corrected"] = m["DCQO-Y all fixed"]
    m["DCQO-YZY corrected"] = m["DCQO-YZY all fixed"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
    for ax, fam in zip(axes, FAMILY_TITLES):
        sub = m.loc[fam]
        for name, (color, ls, mk) in SERIES.items():
            ax.plot(sub.index, sub[name], ls, color=color, marker=mk, markersize=6,
                    linewidth=2, label=name, zorder=3 if "shipped" in name else 2)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([2, 4, 8, 16], ["2", "4", "8", "16"])
        ax.set_title(FAMILY_TITLES[fam], color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("Trotter steps (n_layers)", color=TEXT2, fontsize=9)
        style(ax)
    axes[0].set_ylabel("Ground-state probability (mean of 10)", color=TEXT2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9,
               labelcolor=TEXT, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.01, -0.04, "Exact output distributions (no shots). Shipped DCQO (orange, dashed) "
             "lies on top of DAQO (blue). Max-Cut has no linear fields, so the Y layer is empty and DCQO-Y equals DAQO there.",
             color=TEXT2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig("results/dcqo_vs_daqo.png", dpi=200, bbox_inches="tight", facecolor="white")


def fig_qaoa():
    p = Path("results/qaoa.csv")
    if not p.exists():
        return
    df = pd.read_csv(p)
    q = df[(df.n == 8) & (df.config != "simulated annealing")]
    m = q.groupby(["family", "config", "layers"]).p_ground.mean().unstack("layers")
    configs = {"shipped": ("QAOA, shipped defaults", "#257de0"),
               "normalised": ("QAOA, normalised + Adam", "#f47230"),
               "daqo-init": ("QAOA, started from DAQO schedule", "#00b894")}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    width = 0.26
    for ax, fam in zip(axes, FAMILY_TITLES):
        for k, (cfg, (label, color)) in enumerate(configs.items()):
            vals = m.loc[(fam, cfg)]
            xs = [i + (k - 1) * width for i in range(len(vals))]
            ax.bar(xs, vals.values, width=width - 0.03, color=color, label=label)
        ax.set_xticks(range(len(vals)), [f"p = {v}" for v in vals.index])
        ax.set_title(FAMILY_TITLES[fam].replace("12", "8"), color=TEXT, fontsize=11, loc="left")
        style(ax)
    axes[0].set_ylabel("Ground-state probability (mean)", color=TEXT2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9,
               labelcolor=TEXT, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig("results/qaoa_configs.png", dpi=200, bbox_inches="tight", facecolor="white")


def _rename(m):
    m["DCQO shipped (Y and YZY)"] = m["DCQO-Y shipped"]
    m["DCQO-Y corrected"] = m["DCQO-Y all fixed"]
    m["DCQO-YZY corrected"] = m["DCQO-YZY all fixed"]
    return m


def fig_scale(steps=4):
    p = Path("results/dqo_large.csv")
    if not p.exists():
        return
    df = pd.concat([pd.read_csv("results/dqo.csv"), pd.read_csv(p)])
    df = df[df.layers == steps]
    m = _rename(df.groupby(["family", "n", "variant"]).p_ground.mean().unstack("variant"))
    rnd = df.groupby(["family", "n"]).p_random.mean()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
    for ax, fam in zip(axes, FAMILY_TITLES):
        sub = m.loc[fam]
        for name, (color, ls, mk) in SERIES.items():
            ax.plot(sub.index, sub[name], ls, color=color, marker=mk, markersize=6,
                    linewidth=2, label=name, zorder=3 if "shipped" in name else 2)
        ax.plot(rnd.loc[fam].index, rnd.loc[fam].values, ":", color=TEXT2, linewidth=1.5,
                label="Random bitstring")
        ax.set_yscale("log")
        ax.set_xticks(sub.index)
        ax.set_title(FAMILY_TITLES[fam].replace(", 12 qubits", f", {steps} steps"), color=TEXT,
                     fontsize=11, loc="left")
        ax.set_xlabel("Qubits", color=TEXT2, fontsize=9)
        style(ax)
    axes[0].set_ylabel("Ground-state probability (mean)", color=TEXT2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=9,
               labelcolor=TEXT, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.01, -0.04, "Exact output distributions. 10 instances per point (5 at 18 qubits). "
             "Shipped DCQO lies on top of DAQO at every size; on Max-Cut, DCQO-Y corrected does too (no linear fields).", color=TEXT2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig("results/scale.png", dpi=200, bbox_inches="tight", facecolor="white")


def fig_noisy(n=8):
    p = Path("results/noisy.csv")
    if not p.exists():
        return
    df = pd.read_csv(p)
    df = df[df.n == n]
    if df.empty:
        return
    noisy = df.groupby(["family", "layers", "variant"]).p_ground_noisy.mean().unstack("variant")
    exact = df.groupby(["family", "layers", "variant"]).p_ground_exact.mean().unstack("variant")
    noisy["DCQO shipped (Y and YZY)"] = noisy["DCQO-Y shipped"]
    exact["DCQO shipped (Y and YZY)"] = exact["DCQO-Y shipped"]
    for t in (noisy, exact):
        t["DCQO-Y corrected"] = t["DCQO-Y all fixed"]
        t["DCQO-YZY corrected"] = t["DCQO-YZY all fixed"]
    fams = [f for f in FAMILY_TITLES if f in noisy.index.get_level_values(0)]
    fig, axes = plt.subplots(1, len(fams), figsize=(4 * len(fams), 3.9), sharey=True, squeeze=False)
    for ax, fam in zip(axes[0], fams):
        for name, (color, ls, mk) in SERIES.items():
            ax.plot(noisy.loc[fam].index, noisy.loc[fam][name], ls, color=color, marker=mk,
                    markersize=6, linewidth=2, label=name, zorder=3 if "shipped" in name else 2)
            ax.plot(exact.loc[fam].index, exact.loc[fam][name], ":", color=color, linewidth=1.2,
                    alpha=0.7)
        ax.plot(noisy.loc[fam].index, [df[df.family == fam].p_random.mean()] * len(noisy.loc[fam]),
                "-", color=GRID, linewidth=2, label="Random bitstring", zorder=1)
        ax.set_xticks(noisy.loc[fam].index)
        ax.set_title(FAMILY_TITLES[fam].replace("12 qubits", f"{n} qubits"), color=TEXT,
                     fontsize=11, loc="left")
        ax.set_xlabel("Trotter steps (n_layers)", color=TEXT2, fontsize=9)
        style(ax)
    axes[0][0].set_ylabel("Share of optimal shots (mean of 5)", color=TEXT2, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=9,
               labelcolor=TEXT, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.01, -0.04, "Solid: Qiskit Aer with the noise model of IBM's Heron r2 fake_marrakesh, "
             "4,000 shots, compiled at optimisation level 3. Dotted: the same circuits without noise.",
             color=TEXT2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(f"results/noisy_{n}q.png", dpi=200, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    fig_dqo()
    fig_qaoa()
    fig_scale()
    fig_noisy()
