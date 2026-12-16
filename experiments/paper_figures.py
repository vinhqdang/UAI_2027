"""Figures and tables used in the manuscript (reads results/*.csv)."""

import argparse
import io
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import ticker  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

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
NAME = {"oracle": "Oracle", "pi_crc": "PI-CRC", "pi_ucb": "PI-UCB",
        "pseudo": "Pseudo", "soft": "Soft", "mixreg": "Mix.-reg."}
DSN = {"satimage": "Satimage", "pendigits": "Pendigits", "covertype": "Covertype",
       "fashion": "Fashion-MNIST", "synthetic": "Synthetic", "satimage_weak": "Satimage",
       "covertype_weak": "Covertype", "fashion_weak": "Fashion-MNIST"}
REG = {"random": "Random", "group": "Group sample", "cluster": "Cluster", "predclass": "Pred.-class"}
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
             r"$K$ & $n$ & " + " & ".join({"zeta": "Zeta", "maxflow_loop": "Max-flow",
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


SAMP_NAME = {"oracle": "Oracle", "lab_crc": "Labeled (mean)", "lab_ucb": "Labeled", "sm_crc": "SC-CP (mean)",
             "sm_ucb": "SC-CP", "ad_crc": "AC-CP (mean)", "ad_ucb": "AC-CP", "wc_crc": "WC-CP (mean)",
             "wc_ucb": "WC-CP", "rc_ucb": "RC-CP", "ad3_ucb": "AC-CP+U", "pi_crc": "PI-CRC", "pi_ucb": "PI-UCB",
             "mixreg": "Mix.-reg.", "pseudo": "Pseudo", "soft": "Soft", "sm_c0": "$\\eta=0$", "sm_c4": "$\\eta=4$",
             "sm_noenv": "No envelope", "sm_nocf": "No cross-fit."}
SAMP_COL = {"oracle": "#000000", "lab_ucb": "#888888", "mixreg": "#009E73", "pi_crc": "#D55E00",
            "pi_ucb": "#E69F00", "sm_ucb": "#0072B2", "ad_ucb": "#CC79A7", "wc_ucb": "#E69F00",
            "rc_ucb": "#44AA99", "ad3_ucb": "#882255"}
DS_COL = {"satimage": "#0072B2", "pendigits": "#009E73", "covertype": "#D55E00", "fashion": "#E69F00",
          "synthetic": "#56B4E9"}
SAMP_REGS = ["random", "group", "cluster", "predclass"]
TAB_METHODS = ["oracle", "lab_ucb", "mixreg", "wc_ucb", "sm_ucb", "ad_ucb"]
TAB_BOLD = ["mixreg", "wc_ucb", "sm_ucb", "ad_ucb"]
VIOL_METHODS = ["lab_ucb", "wc_ucb", "sm_ucb", "ad_ucb", "pi_ucb", "mixreg", "pseudo"]
VIOL_DS_METHODS = ["lab_ucb", "ad_ucb"]
MSWEEP_LINES = ["lab_ucb", "sm_ucb", "ad_ucb", "wc_ucb", "mixreg"]
NSWEEP_LINES = ["oracle", "lab_ucb", "mixreg", "wc_ucb", "sm_ucb", "ad_ucb"]
MSWEEP_LS = {"fashion": "-", "covertype": ":"}
TARGET = 0.9      # 1 - alpha; cells with mean coverage below TARGET are red


def _read_partial(path):
    """Read a CSV that may still be being written: drop an unterminated last line, return None if no rows."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        text = f.read()
    if not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1] if "\n" in text else ""
    if len(text.strip()) == 0:
        return None
    try:
        df = pd.read_csv(io.StringIO(text))
    except (pd.errors.ParserError, pd.errors.EmptyDataError):
        return None
    df = df.dropna(subset=["coverage", "size"])
    return df if len(df) else None


def _ds_order(df):
    return [d for d in DSN if d in set(df.dataset)]


def sampling_table(df, path):
    df = df[df.n == 8]
    g = df.groupby(["dataset", "regime", "method"]).agg(
        cov=("coverage", "mean"), size=("size", "mean")).reset_index()
    datasets = _ds_order(g)
    M = TAB_METHODS
    lines = [r"\begin{tabular}{ll" + "rr" * len(M) + "}", r"\toprule",
             r" & & " + " & ".join(r"\multicolumn{2}{c}{" + SAMP_NAME[m] + "}" for m in M) + r" \\",
             "".join(r"\cmidrule(lr){%d-%d}" % (3 + 2 * i, 4 + 2 * i) for i in range(len(M))),
             r"Data & Bags" + r" & Cov. & Size" * len(M) + r" \\", r"\midrule"]
    for d in datasets:
        for k, r in enumerate(SAMP_REGS):
            vals = {}
            for m in M:
                row = g[(g.dataset == d) & (g.regime == r) & (g.method == m)]
                if not row.empty:
                    vals[m] = (float(row["cov"].iloc[0]), float(row["size"].iloc[0]))
            ok = [vals[m][1] for m in TAB_BOLD if m in vals and vals[m][0] >= TARGET]
            best = min(ok) if ok else None
            cells = []
            for m in M:
                if m not in vals:
                    cells += ["--", "--"]
                    continue
                c, s = vals[m]
                cs = f"{c:.3f}"
                if c < TARGET:
                    cs = r"\textcolor{red}{" + cs + "}"
                ss = f"{s:.2f}"
                if best is not None and m in TAB_BOLD and c >= TARGET and s == best:
                    ss = r"\textbf{" + ss + "}"
                cells += [cs, ss]
            dn = (r"\multirow{4}{*}{" + DSN[d] + "}") if k == 0 else ""
            lines.append(dn + " & " + REG[r] + " & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if d != datasets[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    open(path, "w").write("\n".join(lines) + "\n")


def violation_table(df, path):
    df = df[df.n == 8]
    lines = [r"\begin{tabular}{l" + "r" * len(VIOL_METHODS) + "}", r"\toprule",
             r"Bags & " + " & ".join(SAMP_NAME[m] for m in VIOL_METHODS) + r" \\", r"\midrule"]
    for r in SAMP_REGS:
        cells = []
        for m in VIOL_METHODS:
            sub = df[(df.regime == r) & (df.method == m)]
            if sub.empty:
                cells.append("--")
                continue
            rate = (sub.coverage < TARGET - 1e-9).mean()
            cells.append(str(int(np.floor(100 * rate + 0.5))) + r"\%")
        lines.append(REG[r] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")


def violation_ds_table(df, path):
    """Percent of runs with coverage < TARGET per dataset, regime and method (Labeled vs AC-CP)."""
    df = df[df.n == 8]
    ds = _ds_order(df)
    M = VIOL_DS_METHODS
    lines = [r"\begin{tabular}{l" + "r" * (len(SAMP_REGS) * len(M)) + "}", r"\toprule",
             " & " + " & ".join(r"\multicolumn{%d}{c}{%s}" % (len(M), REG[r]) for r in SAMP_REGS) + r" \\",
             "".join(r"\cmidrule(lr){%d-%d}" % (2 + len(M) * i, 1 + len(M) * (i + 1)) for i in range(len(SAMP_REGS))),
             "Data & " + " & ".join(SAMP_NAME[m] for _ in SAMP_REGS for m in M) + r" \\", r"\midrule"]
    for d in ds:
        cells = []
        for r in SAMP_REGS:
            for m in M:
                sub = df[(df.dataset == d) & (df.regime == r) & (df.method == m)]
                if sub.empty:
                    cells.append("--")
                    continue
                rate = (sub.coverage < TARGET - 1e-9).mean()
                cells.append(str(int(np.floor(100 * rate + 0.5))) + r"\%")
        lines.append(DSN[d] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")


def _log_y(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())


def _cov_ylim(ax, vals):
    lo = min([TARGET] + [v for v in vals if np.isfinite(v)]) - 0.02
    ax.set_ylim(max(0.0, lo), 1.01)


def fig_msweep(df, path):
    datasets = [d for d in ["fashion", "covertype"] if d in set(df.dataset)]
    regs = ["random", "group"]
    g = df.groupby(["dataset", "regime", "m_cal", "method"]).agg(
        cov=("coverage", "mean"), size=("size", "mean")).reset_index()
    orc = g[g.method == "oracle"][["dataset", "regime", "m_cal", "size"]].rename(columns={"size": "osize"})
    g = g.merge(orc, on=["dataset", "regime", "m_cal"], how="left")
    g["rel"] = g["size"] / g["osize"]
    ms = sorted(g.m_cal.unique())
    fig, axes = plt.subplots(2, 2, figsize=(3.3, 2.6), sharex=True)
    cov_vals = []
    for j, r in enumerate(regs):
        for d in datasets:
            for m in MSWEEP_LINES:
                h = g[(g.dataset == d) & (g.regime == r) & (g.method == m)].sort_values("m_cal")
                if h.empty:
                    continue
                cov_vals += list(h["cov"])
                kw = dict(ls=MSWEEP_LS.get(d, "-"), marker="o", ms=2.5, color=SAMP_COL[m], lw=1.0)
                axes[0, j].plot(h.m_cal, h["cov"], **kw)
                axes[1, j].plot(h.m_cal, h["rel"], **kw)
        axes[0, j].axhline(TARGET, ls="--", lw=0.7, color="grey")
        axes[1, j].axhline(1.0, ls="-", lw=0.4, color="grey")
        axes[0, j].set_title(REG[r], fontsize=7)
        axes[1, j].set_xscale("log", base=2)
        axes[1, j].set_xticks(ms)
        axes[1, j].set_xlabel("calibration bags $m$")
        _log_y(axes[1, j])
    for j in range(2):
        axes[0, j].xaxis.set_minor_formatter(ticker.NullFormatter())
        axes[1, j].xaxis.set_major_formatter(ticker.FixedFormatter([str(int(x)) for x in ms]))
        axes[1, j].xaxis.set_minor_formatter(ticker.NullFormatter())
    _cov_ylim(axes[0, 0], cov_vals)
    axes[0, 1].set_ylim(axes[0, 0].get_ylim())
    for ax in axes.ravel():
        ax.tick_params(length=2)
    axes[0, 0].set_ylabel("coverage")
    axes[1, 0].set_ylabel("size / oracle")
    handles = [Line2D([], [], color=SAMP_COL[m], marker="o", ms=2.5, lw=1.0, label=SAMP_NAME[m])
               for m in MSWEEP_LINES]
    handles += [Line2D([], [], color="black", ls=MSWEEP_LS.get(d, "-"), lw=1.0, label=DSN[d]) for d in datasets]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0),
               columnspacing=0.9, handlelength=1.8, fontsize=6)
    fig.tight_layout(rect=(0, 0, 1, 0.85), h_pad=0.4, w_pad=0.5)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_sampling_nsweep(df, path):
    ds = "satimage" if "satimage" in set(df.dataset) else df.dataset.iloc[0]
    sub = df[df.dataset == ds]
    g = sub.groupby(["regime", "n", "method"]).agg(cov=("coverage", "mean"), size=("size", "mean")).reset_index()
    fig, axes = plt.subplots(2, len(SAMP_REGS), figsize=(6.8, 3.0), sharex=True)
    cov_vals = []
    for j, r in enumerate(SAMP_REGS):
        for m in NSWEEP_LINES:
            h = g[(g.regime == r) & (g.method == m)].sort_values("n")
            if h.empty:
                continue
            cov_vals += list(h["cov"])
            kw = dict(marker="o", ms=2.5, color=SAMP_COL[m], lw=1.0)
            axes[0, j].plot(h.n, h["cov"], **kw)
            axes[1, j].plot(h.n, h["size"], **kw)
        axes[0, j].axhline(TARGET, ls="--", lw=0.7, color="grey")
        axes[0, j].set_title(REG[r], fontsize=7.5)
        axes[1, j].set_xscale("log", base=2)
        axes[1, j].set_xticks([2, 4, 8, 16, 32])
        axes[1, j].xaxis.set_major_formatter(ticker.FixedFormatter(["2", "4", "8", "16", "32"]))
        axes[1, j].xaxis.set_minor_formatter(ticker.NullFormatter())
        axes[1, j].set_xlabel("bag size $n$")
        _log_y(axes[1, j])
        axes[0, j].tick_params(length=2)
        axes[1, j].tick_params(length=2)
    _cov_ylim(axes[0, 0], cov_vals)
    for j in range(1, len(SAMP_REGS)):
        axes[0, j].set_ylim(axes[0, 0].get_ylim())
    axes[0, 0].set_ylabel("coverage")
    axes[1, 0].set_ylabel("set size")
    handles = [Line2D([], [], color=SAMP_COL[m], marker="o", ms=2.5, lw=1.0, label=SAMP_NAME[m])
               for m in NSWEEP_LINES]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.2, handlelength=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.9), h_pad=0.4, w_pad=0.4)
    fig.text(0.005, 0.995, DSN[ds], ha="left", va="top", fontsize=7, fontweight="bold")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


UNIT_BARS = ["lab_ucb", "wc_ucb", "ad_ucb", "ad3_ucb"]
UNIT_TAB = ["lab_ucb", "wc_ucb", "sm_ucb", "ad_ucb", "rc_ucb", "ad3_ucb"]
ABL_TAB = ["lab_ucb", "sm_ucb", "sm_c0", "sm_c4", "sm_noenv", "sm_nocf"]


def _ratio_axis(ax, vals, top=1.1):
    """Log y axis for size ratios: limits from the data, readable ticks, reference line at 1."""
    vals = np.asarray(vals, dtype=float)
    lo, hi = min(0.9, 0.95 * np.nanmin(vals)), top * np.nanmax(vals)
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(ticker.FixedLocator([t for t in (0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10, 15, 20)
                                                    if lo <= t <= hi]))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.yaxis.set_minor_locator(ticker.NullLocator())


def fig_units(df, path):
    """Left: size / oracle at n=8 per dataset. Right: size / oracle over bag size n (AC-CP, AC-CP+U)."""
    df = df[df.regime == "group"]
    g = df.groupby(["dataset", "n", "method"])["size"].mean().unstack("method")
    rel = g.div(g["oracle"], axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 2.3), gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax = axes[0]
    ds8 = [d for d in _ds_order(df) if (d, 8) in rel.index]
    x, w = np.arange(len(ds8)), 0.2
    for j, m in enumerate(UNIT_BARS):
        vals = np.array([rel.loc[(d, 8), m] for d in ds8])
        ax.bar(x + (j - 1.5) * w, vals - 1, width=w, bottom=1, color=SAMP_COL[m], label=SAMP_NAME[m])
    ax.axhline(1.0, ls="--", lw=0.7, color="grey")
    ax.set_xticks(x)
    ax.set_xticklabels([DSN[d] for d in ds8], rotation=30, ha="right")
    ax.set_ylabel("size / oracle size")
    _ratio_axis(ax, [rel.loc[(d, 8), m] for d in ds8 for m in UNIT_BARS])
    ax = axes[1]
    for d in _ds_order(df):
        if d not in set(rel.index.get_level_values("dataset")):
            continue
        h = rel.xs(d, level="dataset").sort_index()
        for m, ls in (("ad_ucb", "--"), ("ad3_ucb", "-")):
            ax.plot(h.index, h[m], ls=ls, marker="o", ms=2.5, color=DS_COL[d], lw=1.0)
    ax.axhline(1.0, ls="--", lw=0.7, color="grey")
    ax.set_xscale("log", base=2)
    ax.set_xticks([4, 8, 16, 32])
    ax.xaxis.set_major_formatter(ticker.FixedFormatter(["4", "8", "16", "32"]))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xlabel("bag size $n$")
    lines_rel = rel.reindex(columns=["ad_ucb", "ad3_ucb"]).dropna()
    _ratio_axis(ax, lines_rel.values.ravel(), top=1.6)
    ax.legend(handles=[Line2D([], [], color="black", ls="--", lw=1.0, label=SAMP_NAME["ad_ucb"]),
                       Line2D([], [], color="black", ls="-", lw=1.0, label=SAMP_NAME["ad3_ucb"])],
              frameon=False, fontsize=5.5, loc="upper left", handlelength=1.8)
    fig.legend(handles=[Line2D([], [], color=DS_COL[d], lw=1.5, label=DSN[d]) for d in _ds_order(df)],
               loc="lower right", ncol=3, frameon=False, bbox_to_anchor=(1.0, -0.12), fontsize=5.5,
               handlelength=1.2, columnspacing=0.8)
    handles = [Line2D([], [], color=SAMP_COL[m], marker="s", ms=3, lw=0, label=SAMP_NAME[m]) for m in UNIT_BARS]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0),
               columnspacing=0.9, handletextpad=0.3, fontsize=6)
    for a in axes:
        a.tick_params(length=2)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.6)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _viol_pct(x):
    return str(int(np.floor(100 * (x < TARGET - 1e-9).mean() + 0.5))) + r"\%"


def tab_units(df, path):
    df = df[(df.n == 8) & (df.regime == "group")]
    g = df.groupby(["dataset", "method"]).agg(cov=("coverage", "mean"), size=("size", "mean")).reset_index()
    M = UNIT_TAB
    lines = [r"\begin{tabular}{l" + "rr" * len(M) + "r}", r"\toprule",
             "Data & " + " & ".join(r"\multicolumn{2}{c}{" + SAMP_NAME[m] + "}" for m in M) + r" & viol \\",
             "".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i) for i in range(len(M))),
             " & " + " & ".join("Cov. & Size" for _ in M) + r" & \\", r"\midrule"]
    for d in _ds_order(df):
        vals = {m: (float(r["cov"].iloc[0]), float(r["size"].iloc[0]))
                for m in M for r in [g[(g.dataset == d) & (g.method == m)]] if not r.empty}
        free = [s for m, (c, s) in vals.items() if m != "lab_ucb" and c >= TARGET]
        best = min(free) if free else None
        cells = []
        for m in M:
            if m not in vals:
                cells += ["--", "--"]
                continue
            c, s = vals[m]
            cs = f"{c:.3f}"
            if c < TARGET:
                cs = r"\textcolor{red}{" + cs + "}"
            ss = f"{s:.2f}"
            if m != "lab_ucb" and c >= TARGET and s == best:
                ss = r"\textbf{" + ss + "}"
            cells += [cs, ss]
        sub = df[(df.dataset == d) & (df.method == "ad3_ucb")]
        viol = _viol_pct(sub.coverage) if not sub.empty else "--"
        lines.append(DSN[d] + " & " + " & ".join(cells) + " & " + viol + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")


ACS_TAB = ["lab_ucb", "mixreg", "wc_ucb", "ad_ucb", "rc_ucb", "ad3_ucb"]
ACS_PROTO = [("same", "Same units"), ("new", "New units")]


def tab_acs(df, path):
    """Rows: protocol and bag size; per method coverage, size and violation rate; oracle size first."""
    g = df.groupby(["protocol", "n", "method"]).agg(cov=("coverage", "mean"), size=("size", "mean"),
                                                   viol=("coverage", _viol_pct)).reset_index()
    M = ACS_TAB
    lines = [r"\begin{tabular}{llr" + "rrr" * len(M) + "}", r"\toprule",
             r" & & Oracle & " + " & ".join(r"\multicolumn{3}{c}{" + SAMP_NAME[m] + "}" for m in M) + r" \\",
             "".join(r"\cmidrule(lr){%d-%d}" % (4 + 3 * i, 6 + 3 * i) for i in range(len(M))),
             r"Protocol & $n$ & Size" + " & Cov. & Size & Viol." * len(M) + r" \\", r"\midrule"]
    protos = [(p, lab) for p, lab in ACS_PROTO if not df[df.protocol == p].empty]
    for k, (p, lab) in enumerate(protos):
        ns = sorted(df[df.protocol == p].n.unique())
        for j, n in enumerate(ns):
            sub = g[(g.protocol == p) & (g.n == n)].set_index("method")
            orc = float(sub.loc["oracle", "size"])
            free = [float(sub.loc[m, "size"]) for m in M
                    if m != "lab_ucb" and m in sub.index and float(sub.loc[m, "cov"]) >= TARGET]
            best = min(free) if free else None
            cells = []
            for m in M:
                if m not in sub.index:
                    cells += ["--", "--", "--"]
                    continue
                c, s_ = float(sub.loc[m, "cov"]), float(sub.loc[m, "size"])
                cs = f"{c:.3f}"
                if c < TARGET:
                    cs = r"\textcolor{red}{" + cs + "}"
                ss = f"{s_:.2f}"
                if m != "lab_ucb" and c >= TARGET and s_ == best:
                    ss = r"\textbf{" + ss + "}"
                cells += [cs, ss, str(sub.loc[m, "viol"])]
            pn = (r"\multirow{%d}{*}{" % len(ns) + lab + "}") if j == 0 else ""
            lines.append(pn + f" & {n} & {orc:.2f} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if k < len(protos) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    open(path, "w").write("\n".join(lines) + "\n")


def tab_ablation(df, path):
    df = df[df.n == 8]
    g = df.groupby(["dataset", "regime", "method"]).agg(
        cov=("coverage", "mean"), size=("size", "mean"), viol=("coverage", _viol_pct)).reset_index()
    M = ABL_TAB
    lines = [r"\begin{tabular}{ll" + "rrr" * len(M) + "}", r"\toprule",
             r" & & " + " & ".join(r"\multicolumn{3}{c}{" + SAMP_NAME[m] + "}" for m in M) + r" \\",
             "".join(r"\cmidrule(lr){%d-%d}" % (3 + 3 * i, 5 + 3 * i) for i in range(len(M))),
             r"Data & Bags" + " & Cov. & Size & Viol." * len(M) + r" \\", r"\midrule"]
    datasets = _ds_order(df)
    for d in datasets:
        regs = [r for r in ["random", "group"] if not df[(df.dataset == d) & (df.regime == r)].empty]
        for k, r in enumerate(regs):
            cells = []
            for m in M:
                row = g[(g.dataset == d) & (g.regime == r) & (g.method == m)]
                if row.empty:
                    cells += ["--", "--", "--"]
                    continue
                c = float(row["cov"].iloc[0])
                cs = f"{c:.3f}"
                if c < TARGET:
                    cs = r"\textcolor{red}{" + cs + "}"
                cells += [cs, f"{float(row['size'].iloc[0]):.2f}", row["viol"].iloc[0]]
            dn = (r"\multirow{%d}{*}{" % len(regs) + DSN[d] + "}") if k == 0 else ""
            lines.append(dn + " & " + REG[r] + " & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if d != datasets[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    open(path, "w").write("\n".join(lines) + "\n")


def tab_slack(df, path):
    g = df.groupby("dataset").agg(acc=("acc", "mean"), unit_size=("unit_size", "mean"),
                                  slack=("slack_per_n", "mean"), bound=("bound_per_n", "mean"),
                                  corr=("corr_mean", "mean")).reset_index()
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Data & Model acc. & Mean unit size & Slack ($n=8$) & Bound ($n=8$) & Mean corr. \\", r"\midrule"]
    for d in _ds_order(g):
        h = g[g.dataset == d].iloc[0]
        lines.append(DSN[d] + f" & {h.acc:.3f} & {h.unit_size:.1f} & {7 * h.slack:.3f} & {7 * h.bound:.3f} & "
                     f"{h['corr']:.2f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(lines) + "\n")


def print_summary(df, name):
    df = df[df.n == 8]
    order = [m for m in SAMP_NAME if m in set(df.method)]
    rows = sorted({(d, r) for d, r in zip(df.dataset, df.regime)},
                  key=lambda t: (_ds_order(df).index(t[0]), SAMP_REGS.index(t[1])))
    runs = df.groupby(["dataset", "regime", "method"]).size().unstack("method")[order]
    cov = df.pivot_table(index=["dataset", "regime"], columns="method", values="coverage", aggfunc="mean")
    size = df.pivot_table(index=["dataset", "regime"], columns="method", values="size", aggfunc="mean")
    idx = pd.MultiIndex.from_tuples(rows)
    print(f"\n== {name}: mean coverage (rows: dataset, regime; columns: method)")
    print(cov.reindex(idx)[order].rename(columns=SAMP_NAME).to_string(float_format="{:.3f}".format))
    print(f"\n== {name}: mean set size")
    print(size.reindex(idx)[order].rename(columns=SAMP_NAME).to_string(float_format="{:.2f}".format))
    print(f"\n== {name}: runs per cell")
    print(runs.reindex(idx).to_string())


def sampling_main(argv=None):
    ap = argparse.ArgumentParser(prog="paper_figures.py sampling",
                                 description="Tables and figures for the sampling experiments.")
    ap.add_argument("--main", default=os.path.join(RES, "E8_sampling_main.csv"), help="E8 main CSV")
    ap.add_argument("--msweep", default=os.path.join(RES, "E10_sampling_msweep.csv"), help="E10 m-sweep CSV")
    ap.add_argument("--nsweep", default=os.path.join(RES, "E9_sampling_nsweep.csv"), help="E9 n-sweep CSV")
    ap.add_argument("--units", default=os.path.join(RES, "E11_units.csv"), help="E11 unit-sampling CSV")
    ap.add_argument("--ablation", default=os.path.join(RES, "E12_ablation.csv"), help="E12 ablation CSV")
    ap.add_argument("--slack", default=os.path.join(RES, "E13_slack.csv"), help="E13 slack CSV")
    ap.add_argument("--acs", default=os.path.join(RES, "E14_acs.csv"), help="E14 ACSIncome CSV")
    ap.add_argument("--outdir", default=None,
                    help="write tab_*.tex and fig_*.pdf here instead of paper/tables and paper/figures")
    args = ap.parse_args(argv)
    tab_dir = args.outdir or TAB
    fig_dir = args.outdir or FIG
    os.makedirs(tab_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    e8 = _read_partial(args.main)
    if e8 is not None:
        sampling_table(e8, os.path.join(tab_dir, "tab_sampling.tex"))
        violation_table(e8, os.path.join(tab_dir, "tab_sampling_viol.tex"))
        violation_ds_table(e8, os.path.join(tab_dir, "tab_sampling_viol_ds.tex"))
        print_summary(e8, "E8 main")
        print("\n== violation rate (percent of runs with coverage < 0.9, pooled over datasets and reps)")
        viol = e8[e8.n == 8].assign(v=lambda x: (x.coverage < TARGET - 1e-9).astype(float))
        pv = viol.pivot_table(index="regime", columns="method", values="v", aggfunc="mean")
        pv = pv.reindex(index=SAMP_REGS, columns=VIOL_METHODS).dropna(how="all", axis=1)
        print((100 * pv).round(0).astype("Int64").rename(columns=SAMP_NAME).to_string())
    e10 = _read_partial(args.msweep)
    if e10 is not None:
        fig_msweep(e10, os.path.join(fig_dir, "fig_msweep.pdf"))
    e9 = _read_partial(args.nsweep)
    if e9 is not None:
        fig_sampling_nsweep(e9, os.path.join(fig_dir, "fig_sampling_nsweep.pdf"))
    e11 = _read_partial(args.units)
    if e11 is not None:
        fig_units(e11, os.path.join(fig_dir, "fig_units.pdf"))
        tab_units(e11, os.path.join(tab_dir, "tab_units.tex"))
    e12 = _read_partial(args.ablation)
    if e12 is not None:
        tab_ablation(e12, os.path.join(tab_dir, "tab_ablation.tex"))
    if os.path.exists(args.slack):
        tab_slack(pd.read_csv(args.slack), os.path.join(tab_dir, "tab_slack.tex"))
    e14 = _read_partial(args.acs)
    if e14 is not None:
        tab_acs(e14, os.path.join(tab_dir, "tab_acs.tex"))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "sampling":
        sampling_main(sys.argv[2:])
    else:
        main()
        extra_main()
