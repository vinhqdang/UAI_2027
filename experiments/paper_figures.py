"""Figures and tables used in the manuscript (reads results/*.csv)."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figures")
TAB = os.path.join(ROOT, "paper", "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

plt.rcParams.update({
    "font.size": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "lines.linewidth": 1.2,
    "lines.markersize": 3.5,
})
# Okabe-Ito palette
COL = {"oracle": "#000000", "pi_crc": "#D55E00", "pi_ucb": "#E69F00", "pseudo": "#0072B2",
       "soft": "#56B4E9", "mixreg": "#009E73"}
NAME = {"oracle": "Oracle (labels)", "pi_crc": "PI-CRC (ours)", "pi_ucb": "PI-UCB (ours)",
        "pseudo": "Pseudo-label", "soft": "Soft-label", "mixreg": "Mixture reg."}
DSN = {"satimage": "Satimage", "pendigits": "Pendigits", "covertype": "Covertype",
       "fashion": "Fashion-MNIST", "synthetic": "Synthetic", "satimage_weak": "Satimage",
       "covertype_weak": "Covertype", "fashion_weak": "Fashion-MNIST"}
REG = {"random": "Random", "cluster": "Cluster", "predclass": "Pred.-class"}
ORDER = ["pseudo", "soft", "mixreg", "pi_crc", "pi_ucb"]


def _read(name):
    p = os.path.join(RES, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def main_table(df, path, label, caption, alpha=0.1):
    g = df.groupby(["dataset", "regime", "method"]).agg(
        cov=("coverage", "mean"), sd=("coverage", "std"), size=("size", "mean")).reset_index()
    datasets = [d for d in DSN if d in set(g.dataset)]
    lines = [r"\begin{table*}[t]", r"\centering", r"\caption{" + caption + "}", r"\label{" + label + "}",
             r"\small", r"\setlength{\tabcolsep}{3.2pt}",
             r"\begin{tabular}{ll" + "rr" * (len(ORDER) + 1) + "}", r"\toprule",
             r" & & \multicolumn{2}{c}{" + NAME["oracle"] + "}" +
             "".join(r" & \multicolumn{2}{c}{" + NAME[m] + "}" for m in ORDER) + r" \\",
             "".join(r"\cmidrule(lr){%d-%d}" % (3 + 2 * i, 4 + 2 * i) for i in range(len(ORDER) + 1)),
             r"Data & Bags" + r" & Cov. & Size" * (len(ORDER) + 1) + r" \\", r"\midrule"]
    for d in datasets:
        for k, r in enumerate(["random", "cluster", "predclass"]):
            cells = []
            for m in ["oracle"] + ORDER:
                row = g[(g.dataset == d) & (g.regime == r) & (g.method == m)]
                if row.empty:
                    cells += ["--", "--"]
                    continue
                c, s = float(row["cov"].iloc[0]), float(row["size"].iloc[0])
                cs = f"{c:.3f}"
                if c < 1 - alpha - 0.005:
                    cs = r"\textcolor{red}{" + cs + "}"
                cells += [cs, f"{s:.2f}"]
            dn = (r"\multirow{3}{*}{" + DSN[d] + "}") if k == 0 else ""
            lines.append(dn + " & " + REG[r] + " & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if d != datasets[-1] else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table*}"]
    open(path, "w").write("\n".join(lines) + "\n")


def fig_nsweep(df):
    datasets = [d for d in ["pendigits", "synthetic"] if d in set(df.dataset)]
    regs = ["random", "cluster", "predclass"]
    fig, axes = plt.subplots(2, len(regs), figsize=(3.4, 2.6), sharex=True)
    for j, r in enumerate(regs):
        sub = df[(df.dataset == datasets[0]) & (df.regime == r)]
        g = sub.groupby(["n", "method"]).agg(cov=("coverage", "mean"), size=("size", "mean")).reset_index()
        for m in ["oracle"] + ORDER:
            h = g[g.method == m]
            axes[0, j].plot(h.n, h["cov"], marker="o", color=COL[m], label=NAME[m])
            axes[1, j].plot(h.n, h["size"], marker="o", color=COL[m], label=NAME[m])
        axes[0, j].axhline(0.9, ls="--", lw=0.7, color="grey")
        axes[0, j].set_ylim(0.6, 1.01)
        axes[0, j].set_title(REG[r], fontsize=7.5)
        axes[1, j].set_xscale("log", base=2)
        axes[1, j].set_yscale("log")
        axes[1, j].set_xlabel("bag size $n$")
    axes[0, 0].set_ylabel("coverage")
    axes[1, 0].set_ylabel("set size")
    for ax in axes.ravel():
        ax.tick_params(length=2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(h_pad=0.4, w_pad=0.3)
    fig.savefig(os.path.join(FIG, "fig_nsweep.pdf"), bbox_inches="tight")
    plt.close(fig)
    # appendix version for the second dataset
    if len(datasets) > 1:
        fig, axes = plt.subplots(2, len(regs), figsize=(6.5, 3.0), sharex=True)
        for j, r in enumerate(regs):
            sub = df[(df.dataset == datasets[1]) & (df.regime == r)]
            g = sub.groupby(["n", "method"]).agg(cov=("coverage", "mean"), size=("size", "mean")).reset_index()
            for m in ["oracle"] + ORDER:
                h = g[g.method == m]
                axes[0, j].plot(h.n, h["cov"], marker="o", color=COL[m], label=NAME[m])
                axes[1, j].plot(h.n, h["size"], marker="o", color=COL[m])
            axes[0, j].axhline(0.9, ls="--", lw=0.7, color="grey")
            axes[0, j].set_title(REG[r])
            axes[1, j].set_xscale("log", base=2)
            axes[1, j].set_yscale("log")
            axes[1, j].set_xlabel("bag size $n$")
        axes[0, 0].set_ylabel("coverage")
        axes[1, 0].set_ylabel("set size")
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.06))
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig_nsweep_synthetic.pdf"), bbox_inches="tight")
        plt.close(fig)


def fig_purity(e3, slack):
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.55))
    ax = axes[0]
    for d, mk in [("pendigits", "o"), ("synthetic", "s")]:
        sub = e3[e3.dataset == d]
        g = sub.groupby(["rho", "method"])["size"].mean().reset_index()
        for m in ["oracle", "pi_crc", "pi_ucb"]:
            h = g[g.method == m]
            ax.plot(h.rho, h["size"], marker=mk, color=COL[m],
                    label=NAME[m] if d == "pendigits" else None, ls="-" if d == "pendigits" else ":")
    ax.set_xlabel(r"purity parameter $\rho$")
    ax.set_ylabel("set size ($n=16$)")
    ax.set_yscale("log")
    ax.legend(frameon=False, loc="lower left", fontsize=5.5)
    ax = axes[1]
    s = slack.copy()
    s["gap"] = s.L_worst - s.l_true
    s["imp"] = 1 - s.pmax
    bins = np.linspace(0, 0.75, 16)
    s["bin"] = pd.cut(s.imp, bins, include_lowest=True)
    g = s.groupby("bin", observed=True).agg(imp=("imp", "mean"), gap=("gap", "mean"),
                                            q90=("gap", lambda x: np.quantile(x, 0.9)),
                                            mx=("gap", "max")).reset_index()
    xs = np.linspace(0, 0.75, 50)
    ax.plot(xs, np.minimum(1, 2 * xs), color="grey", lw=3.0, alpha=0.35, label=r"bound $\min\{1,2(1-p_j)\}$")
    ax.plot(g.imp, g.mx, color=COL["pi_ucb"], marker="^", lw=0, label="max (binned)")
    ax.plot(g.imp, g.gap, color=COL["pi_crc"], marker="o", lw=0.8, label="mean (binned)")
    ax.set_xlabel(r"bag impurity $1-p_j$")
    ax.set_ylabel(r"$\overline{L}_j-\ell_j$")
    ax.legend(frameon=False, fontsize=5.5, loc="lower right")
    for a in axes:
        a.tick_params(length=2)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(os.path.join(FIG, "fig_purity.pdf"), bbox_inches="tight")
    plt.close(fig)


def alpha_table(df, path):
    g = df.groupby(["dataset", "regime", "alpha", "method"]).agg(
        cov=("coverage", "mean"), size=("size", "mean")).reset_index()
    lines = [r"\begin{tabular}{lll" + "rr" * 6 + "}", r"\toprule",
             r" & & & \multicolumn{2}{c}{Oracle}" + "".join(r" & \multicolumn{2}{c}{" + NAME[m] + "}" for m in ORDER) + r" \\",
             r"Data & Bags & $\alpha$" + r" & Cov. & Size" * 6 + r" \\", r"\midrule"]
    for d in [x for x in DSN if x in set(g.dataset)]:
        for r in ["random", "cluster"]:
            for a in sorted(g.alpha.unique()):
                cells = []
                for m in ["oracle"] + ORDER:
                    row = g[(g.dataset == d) & (g.regime == r) & (g.alpha == a) & (g.method == m)]
                    c, s = float(row["cov"].iloc[0]), float(row["size"].iloc[0])
                    cs = f"{c:.3f}"
                    if c < 1 - a - 0.005:
                        cs = r"\textcolor{red}{" + cs + "}"
                    cells += [cs, f"{s:.2f}"]
                lines.append(f"{DSN[d]} & {REG[r]} & {a:.2f} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    open(path, "w").write("\n".join(lines) + "\n")


def timing_table(df, path):
    g = df.groupby(["K", "n", "method"])["seconds"].mean().unstack("method")
    cols = [c for c in ["zeta", "maxflow_loop"] if c in g.columns]
    g = g[cols].dropna()
    lines = [r"\begin{tabular}{rr" + "r" * len(cols) + "}", r"\toprule",
             r"$K$ & $n$ & " + " & ".join({"zeta": "Zeta (ours)", "maxflow_loop": "Max-flow",
                                             "brute": "Enumeration"}[c] for c in cols) + r" \\", r"\midrule"]
    for (K, n), row in g.iterrows():
        vals = ["--" if pd.isna(row[c]) else f"{row[c]:.4f}" for c in cols]
        lines.append(f"{K} & {n} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    e1 = _read("E1_main.csv")
    if e1 is not None:
        main_table(e1, os.path.join(TAB, "tab_main.tex"), "tab:main",
                   r"Marginal coverage (target $0.9$) and mean set size at bag size $n=8$, averaged over 100 repetitions. "
                   r"Red: mean coverage below $0.895$. Oracle uses instance labels and is not available in practice.")
    e6 = _read("E6_weak.csv")
    if e6 is not None:
        main_table(e6, os.path.join(TAB, "tab_weak.tex"), "tab:weak",
                   r"Weak classifiers trained on 500 instances ($n=8$, target $0.9$, 100 repetitions). Red: mean coverage below $0.895$.")
    e2 = _read("E2_nsweep.csv")
    if e2 is not None:
        fig_nsweep(e2)
    e3 = _read("E3_purity.csv")
    sl = _read("slack_fixed.csv")
    if e3 is not None and sl is not None:
        fig_purity(e3, sl)
    e5 = _read("E5_alpha.csv")
    if e5 is not None:
        alpha_table(e5, os.path.join(TAB, "tab_alpha.tex"))
    e4 = _read("E4_timing.csv")
    if e4 is not None:
        timing_table(e4, os.path.join(TAB, "tab_timing.tex"))


if __name__ == "__main__":
    main()


def fig_budget(df):
    dsets = [d for d in ["pendigits", "satimage", "covertype", "fashion"] if d in set(df.dataset)]
    cols = {"pendigits": "#0072B2", "satimage": "#009E73", "covertype": "#D55E00", "fashion": "#CC79A7"}
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.6))
    for d in dsets:
        for r, ls in [("cluster", "-"), ("random", ":")]:
            sub = df[(df.dataset == d) & (df.regime == r)]
            g = sub.groupby("gamma").mean(numeric_only=True).reset_index()
            axes[0].plot(g.gamma, g.budget_cov, ls=ls, marker="o", color=cols[d],
                         label=DSN[d] if r == "cluster" else None)
            axes[1].plot(g.gamma, g.budget_size / g.oracle_size, ls=ls, marker="o", color=cols[d])
    axes[0].axhline(0.9, color="grey", lw=0.7, ls="--")
    axes[0].set_xlabel(r"budget $\gamma$")
    axes[0].set_ylabel("coverage")
    axes[1].set_xlabel(r"budget $\gamma$")
    axes[1].set_ylabel("size / oracle size")
    axes[1].set_yscale("log")
    axes[0].legend(frameon=False, fontsize=5.5, loc="lower right")
    for a in axes:
        a.tick_params(length=2)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(os.path.join(FIG, "fig_budget.pdf"), bbox_inches="tight")
    plt.close(fig)


def leakage_table(df, path, n=8):
    sub = df[df.n == n].copy()
    sub["best"] = sub[["acc_majority", "acc_count"]].max(axis=1)
    g = sub.groupby(["dataset", "regime"]).mean(numeric_only=True)
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Data & Model acc. & Random & Cluster & Pred.-class \\", r"\midrule"]
    for d in [x for x in DSN if x in set(sub.dataset)]:
        cells = [f"{g.loc[(d, 'random'), 'acc_model']:.3f}"]
        for r in ["random", "cluster", "predclass"]:
            gain = g.loc[(d, r), "best"] - g.loc[(d, r), "acc_model"]
            cells.append(f"{gain:+.3f}")
        lines.append(DSN[d] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")


def extra_main():
    e7 = _read("E7_budget.csv")
    if e7 is not None:
        fig_budget(e7)
    lk = _read("leakage.csv")
    if lk is not None:
        leakage_table(lk, os.path.join(TAB, "tab_leakage.tex"))


if __name__ == "__main__":
    extra_main()
