"""Build PDF figures and LaTeX table snippets from the CSV results.

Reads results/*.csv (or --results) and writes
    paper/figures/*.pdf
    paper/tables/*.tex      (booktabs tabular bodies; red marks coverage below 1-alpha-0.01)
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

METHOD_ORDER = ["oracle", "pi_crc", "pi_ucb", "pseudo", "soft", "mixreg"]
METHOD_LABEL = {
    "oracle": "Oracle",
    "pi_crc": r"$\pi$-CRC",
    "pi_ucb": r"$\pi$-UCB",
    "pseudo": "Pseudo",
    "soft": "Soft",
    "mixreg": "MixReg",
}
# Okabe-Ito colorblind-friendly palette.
METHOD_COLOR = {
    "oracle": "#000000",
    "pi_crc": "#0072B2",
    "pi_ucb": "#56B4E9",
    "pseudo": "#E69F00",
    "soft": "#009E73",
    "mixreg": "#CC79A7",
}
DATASET_LABEL = {
    "satimage": "Satimage",
    "pendigits": "Pendigits",
    "covertype": "Covertype",
    "fashion": "Fashion-MNIST",
    "synthetic": "Synthetic",
}
REGIME_LABEL = {"random": "random", "cluster": "cluster", "predclass": "predclass", "purity": "purity"}

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
SINGLE_COL = (3.3, 2.4)


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def _load(results, name):
    path = os.path.join(results, name)
    if not os.path.exists(path):
        print(f"skip: {path} not found")
        return None
    return pd.read_csv(path)


def _agg(df, keys):
    return df.groupby(keys).agg(
        cov=("coverage", "mean"),
        cov_sd=("coverage", "std"),
        size=("size", "mean"),
        size_sd=("size", "std"),
    ).reset_index()


# ------------------------------------------------------------------ figures

def fig_e1_coverage(df, figdir, alpha=0.1):
    """Mean coverage per dataset and method, random regime at n=8."""
    sub = df[df["regime"] == "random"]
    if sub.empty:
        return
    agg = _agg(sub, ["dataset", "method"])
    datasets = [d for d in DATASET_LABEL if d in set(agg["dataset"])]
    fig, ax = plt.subplots(figsize=SINGLE_COL)
    width = 0.13
    for i, m in enumerate(METHOD_ORDER):
        xs, ys, es = [], [], []
        for j, d in enumerate(datasets):
            row = agg[(agg["dataset"] == d) & (agg["method"] == m)]
            if row.empty:
                continue
            xs.append(j + (i - 2.5) * width)
            ys.append(float(row["cov"].iloc[0]))
            es.append(float(row["cov_sd"].iloc[0]))
        ax.errorbar(xs, ys, yerr=es, fmt="o", ms=2.5, lw=0.6, capsize=0,
                    color=METHOD_COLOR[m], label=METHOD_LABEL[m])
    ax.axhline(1 - alpha, color="gray", ls="--", lw=0.8)
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels([DATASET_LABEL[d] for d in datasets], rotation=20, ha="right")
    ax.set_ylabel("Test coverage")
    ax.legend(ncol=3, frameon=False, loc="lower right")
    _save(fig, os.path.join(figdir, "fig_e1_coverage.pdf"))


def fig_e2_nsweep(df, figdir):
    for dataset in sorted(df["dataset"].unique()):
        sub = df[df["dataset"] == dataset]
        agg = _agg(sub, ["regime", "n", "method"])
        fig, axes = plt.subplots(2, 1, figsize=(SINGLE_COL[0], 3.9), sharex=True)
        for ax, col, ylabel in [(axes[0], "cov", "Test coverage"), (axes[1], "size", "Mean set size")]:
            for m in METHOD_ORDER:
                for regime, ls in [("random", "-"), ("cluster", "--")]:
                    row = agg[(agg["method"] == m) & (agg["regime"] == regime)].sort_values("n")
                    if row.empty:
                        continue
                    ax.plot(row["n"], row[col], ls=ls, marker="o", ms=2, lw=0.9,
                            color=METHOD_COLOR[m],
                            label=f"{METHOD_LABEL[m]} ({regime})" if col == "cov" else None)
            ax.set_ylabel(ylabel)
            ax.set_xscale("log", base=2)
        axes[0].axhline(0.9, color="gray", ls=":", lw=0.8)
        axes[1].set_xlabel("Bag size $n$")
        axes[0].legend(ncol=2, frameon=False, fontsize=5.5, loc="lower right")
        fig.align_ylabels(axes)
        _save(fig, os.path.join(figdir, f"fig_e2_nsweep_{dataset}.pdf"))


def fig_e3_size(df, figdir):
    agg = _agg(df, ["dataset", "rho", "method"])
    fig, ax = plt.subplots(figsize=SINGLE_COL)
    styles = {"pendigits": "-", "synthetic": "--"}
    for dataset in sorted(agg["dataset"].unique()):
        for m in ["oracle", "pi_crc", "pi_ucb", "soft"]:
            row = agg[(agg["dataset"] == dataset) & (agg["method"] == m)].sort_values("rho")
            if row.empty:
                continue
            ax.plot(row["rho"], row["size"], ls=styles.get(dataset, "-"), marker="o", ms=2,
                    lw=0.9, color=METHOD_COLOR[m],
                    label=f"{METHOD_LABEL[m]} ({DATASET_LABEL.get(dataset, dataset)})")
    ax.set_xlabel(r"Label purity $\rho$")
    ax.set_ylabel("Mean set size")
    ax.legend(ncol=2, frameon=False, fontsize=5.5)
    _save(fig, os.path.join(figdir, "fig_e3_size_vs_rho.pdf"))


def fig_e3_slack(slack, figdir, max_points=5000, seed=0):
    rng = np.random.default_rng(seed)
    if len(slack) > max_points:
        slack = slack.iloc[rng.choice(len(slack), max_points, replace=False)]
    fig, ax = plt.subplots(figsize=SINGLE_COL)
    ax.scatter(slack["bound"], slack["slack"], s=2, alpha=0.3, color="#0072B2", linewidths=0)
    lim = [0, 1.02]
    ax.plot(lim, lim, color="gray", ls="--", lw=0.8, label="$y=x$")
    ax.set_xlim(lim)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r"Bound $\min(1,\,2(1-p_{\max,j}))$")
    ax.set_ylabel(r"Slack $L_j - \ell_j$")
    ax.legend(frameon=False, loc="upper left")
    _save(fig, os.path.join(figdir, "fig_e3_slack.pdf"))


def fig_e5_alpha(df, figdir):
    sub = df[df["regime"] == "random"]
    if sub.empty:
        return
    agg = _agg(sub, ["alpha", "method"])
    fig, ax = plt.subplots(figsize=SINGLE_COL)
    for m in METHOD_ORDER:
        row = agg[agg["method"] == m].sort_values("alpha")
        ax.plot(row["alpha"], row["cov"], marker="o", ms=2.5, lw=0.9,
                color=METHOD_COLOR[m], label=METHOD_LABEL[m])
    alphas = np.sort(agg["alpha"].unique())
    ax.plot(alphas, 1 - alphas, color="gray", ls="--", lw=0.8, label=r"$1-\alpha$")
    ax.set_xlabel(r"Miscoverage $\alpha$")
    ax.set_ylabel("Test coverage (mean over datasets)")
    ax.legend(ncol=2, frameon=False, fontsize=5.5, loc="lower left")
    _save(fig, os.path.join(figdir, "fig_e5_alpha.pdf"))


# ------------------------------------------------------------------ tables

def _cell(cov, size, alpha):
    text = f"{cov:.3f} / {size:.2f}"
    if cov < 1 - alpha - 0.01:
        text = r"\textcolor{red}{" + text + "}"
    return text


def write_table(df, row_cols, path, caption_note=""):
    """Write a booktabs tabular body: rows = row_cols, columns = methods, cell = coverage / size."""
    agg = df.groupby(row_cols + ["method"]).agg(cov=("coverage", "mean"), size=("size", "mean")).reset_index()
    methods = [m for m in METHOD_ORDER if m in set(agg["method"])]
    header = ["Dataset", "Regime"] if "dataset" in row_cols else []
    if "alpha" in row_cols:
        header.append(r"$\alpha$")
    header += [METHOD_LABEL[m] for m in methods]
    lines = []
    lines.append("% Cells: mean coverage / mean set size. Red: coverage < 1-alpha-0.01.")
    if caption_note:
        lines.append(f"% {caption_note}")
    lines.append(r"\begin{tabular}{" + "l" * (len(row_cols)) + "c" * len(methods) + "}")
    lines.append(r"\toprule")
    lines.append(" & ".join(header) + r" \\")
    lines.append(r"\midrule")
    keys = agg[row_cols].drop_duplicates().sort_values(row_cols)
    for _, key in keys.iterrows():
        cells = []
        alpha = key["alpha"] if "alpha" in row_cols else 0.1
        labels = []
        for c in row_cols:
            v = key[c]
            if c == "dataset":
                labels.append(DATASET_LABEL.get(v, str(v)))
            elif c == "regime":
                labels.append(REGIME_LABEL.get(v, str(v)))
            elif c == "alpha":
                labels.append(f"{v:.2f}")
            else:
                labels.append(str(v))
        mask = np.ones(len(agg), dtype=bool)
        for c in row_cols:
            mask &= (agg[c] == key[c]).values
        for m in methods:
            r = agg[mask & (agg["method"] == m).values]
            if r.empty:
                cells.append("--")
            else:
                cells.append(_cell(float(r["cov"].iloc[0]), float(r["size"].iloc[0]), alpha))
        lines.append(" & ".join(labels + cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=os.path.join(PROJECT_ROOT, "results"))
    parser.add_argument("--paper", default=os.path.join(PROJECT_ROOT, "paper"))
    args = parser.parse_args()
    figdir = os.path.join(args.paper, "figures")
    tabdir = os.path.join(args.paper, "tables")

    e1 = _load(args.results, "E1_main.csv")
    if e1 is not None:
        fig_e1_coverage(e1, figdir)
        write_table(e1, ["dataset", "regime"], os.path.join(tabdir, "tab_e1_main.tex"),
                    caption_note="E1: n=8, alpha=0.1")
    e2 = _load(args.results, "E2_nsweep.csv")
    if e2 is not None:
        fig_e2_nsweep(e2, figdir)
    e3 = _load(args.results, "E3_purity.csv")
    if e3 is not None:
        fig_e3_size(e3, figdir)
    e3s = _load(args.results, "E3_slack.csv")
    if e3s is not None:
        fig_e3_slack(e3s, figdir)
    e5 = _load(args.results, "E5_alpha.csv")
    if e5 is not None:
        fig_e5_alpha(e5, figdir)
        write_table(e5, ["dataset", "regime", "alpha"], os.path.join(tabdir, "tab_e5_alpha.tex"),
                    caption_note="E5: n=8, alpha sweep")


if __name__ == "__main__":
    sys.exit(main())
