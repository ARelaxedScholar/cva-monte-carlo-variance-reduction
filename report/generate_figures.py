#!/usr/bin/env python3
"""
Generate publication-grade vector PDF figures for the CSI 4103 Final Report
directly from report/results.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Publication palette
INK = "#122B36"
MUTED = "#5A6E78"
GRID = "#DCE4E8"
TEAL = "#00766E"
BLUE = "#2A4C8F"
ORANGE = "#B3472C"
ORANGE_BG = "#FCECE8"
TEAL_BG = "#E6F3F2"


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.8,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "legend.fontsize": 7.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": GRID,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.6, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def make_fig1_worked_cv(data: dict, out_dir: Path) -> None:
    wb = data["worked_batch"]
    truth = data["exact_ground_truth"]
    rows = wb["all_rows_pilot"]
    xs = np.array([r["X"] for r in rows])
    ys = np.array([r["Y"] for r in rows])
    y_cv = np.array([r["Y_cv"] for r in rows])
    c_hat = wb["c_hat_pilot"]
    mean_x = wb["mean_X"]
    mean_y = wb["mean_Y"]
    mean_y_cv = wb["mean_Y_cv_pilot"]
    true_ey = truth["E_Y"]

    # Highlight scenario #30 (largest positive exposure, clearest vertical drop)
    hl = next(r for r in rows if r["id"] == 30)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, constrained_layout=True)

    # Panel A: Raw scenarios + pilot slope line + highlighted vertical adjustment
    style_axes(ax1)
    ax1.scatter(xs, ys, s=18, color=BLUE, alpha=0.65, edgecolors="white", linewidths=0.4, zorder=3, label="Raw scenarios $(X_i, Y_i)$")

    x_line = np.linspace(xs.min() - 2, xs.max() + 2, 100)
    y_line = mean_y + c_hat * (x_line - mean_x)
    ax1.plot(x_line, y_line, color=TEAL, linewidth=1.4, linestyle="-", zorder=4, label=rf"Pilot slope $\hat{{c}}={c_hat:.4f}$")

    ax1.axvline(100.0, color=MUTED, linewidth=0.9, linestyle="--", zorder=2)
    ax1.axhline(true_ey, color=INK, linewidth=1.1, linestyle="--", zorder=2, label=rf"Exact $\mathbb{{E}}[Y] = \${true_ey:.2f}$")
    ax1.scatter([100.0], [mean_y_cv], s=34, color=TEAL, marker="o", edgecolors="white", linewidths=0.6, zorder=7)
    ax1.text(101.2, -4.5, r"$\mathbb{E}[X]=\$100$", fontsize=7.3, color=MUTED, va="bottom")

    # Vertical arrow on highlighted scenario #30
    ax1.scatter([hl["X"]], [hl["Y"]], s=36, color=ORANGE, zorder=6)
    ax1.scatter([hl["X"]], [hl["Y_cv"]], s=36, color=TEAL, marker="D", zorder=6)
    ax1.annotate(
        "",
        xy=(hl["X"], hl["Y_cv"] + 1.2),
        xytext=(hl["X"], hl["Y"] - 1.2),
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.4),
        zorder=5,
    )
    ax1.annotate(
        f"Scen. #30\n\\${hl['Y']:.2f} $\\rightarrow$ \\${hl['Y_cv']:.2f}",
        xy=(hl["X"] - 1.2, hl["Y"] - 0.5),
        xytext=(106.0, 53.0),
        fontsize=7.2,
        color=ORANGE,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.9, connectionstyle="arc3,rad=-0.08"),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=ORANGE, lw=0.6, alpha=0.96),
        zorder=8,
    )

    # Batch mean marker
    ax1.scatter([mean_x], [mean_y], s=48, color=INK, marker="s", zorder=7)
    ax1.annotate(
        f"Raw mean\n(\\${mean_x:.2f}, \\${mean_y:.2f})",
        xy=(mean_x, mean_y),
        xytext=(68.0, 32.0),
        fontsize=7.2,
        color=INK,
        arrowprops=dict(arrowstyle="->", color=INK, lw=0.9, connectionstyle="arc3,rad=-0.15"),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=INK, lw=0.6),
        zorder=8,
    )

    ax1.set_title(rf"(a) Raw Batch ($N=64$, SD = \${wb['sd_Y']:.2f})")
    ax1.set_xlabel(r"Discounted Stock Control $X_i$ (USD)")
    ax1.set_ylabel("Exposure / Adjusted Value (USD)")
    ax1.set_ylim(-6.0, 63.0)
    ax1.legend(loc="upper left", framealpha=0.94)

    # Panel B: Adjusted scenarios tightly clustered around true mean
    style_axes(ax2)
    ax2.scatter(xs, y_cv, s=18, color=TEAL, alpha=0.72, edgecolors="white", linewidths=0.4, zorder=3, label=r"Adjusted $Y_i^{\mathrm{CV}} = Y_i - \hat{c}(X_i - 100)$")
    ax2.axhline(mean_y, color=ORANGE, linewidth=1.1, linestyle=":", zorder=4, label=f"Raw mean = \\${mean_y:.2f}")
    ax2.axhline(true_ey, color=INK, linewidth=1.1, linestyle="--", zorder=4, label=rf"Exact $\mathbb{{E}}[Y^{{\mathrm{{CV}}}}] = \${true_ey:.2f}$ (unchanged)")
    ax2.axhline(mean_y_cv, color=TEAL, linewidth=1.4, linestyle="-", zorder=5, label=f"CV mean = \\${mean_y_cv:.2f}")
    ax2.axvline(100.0, color=MUTED, linewidth=0.9, linestyle="--", zorder=2)

    ax2.text(
        156.0,
        38.0,
        f"Error cut:\n+\\${mean_y - true_ey:.2f} $\\rightarrow$ -\\${abs(mean_y_cv - true_ey):.2f}\nSD: \\${wb['sd_Y']:.2f} $\\rightarrow$ \\${wb['sd_Y_cv_pilot']:.2f}",
        fontsize=7.3,
        color=INK,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=TEAL_BG, edgecolor=TEAL, lw=0.7),
    )

    ax2.set_title(rf"(b) Control-Adjusted Batch (SD = \${wb['sd_Y_cv_pilot']:.2f})")
    ax2.set_xlabel(r"Discounted Stock Control $X_i$ (USD)")
    ax2.legend(loc="upper left", framealpha=0.94)

    fig.savefig(out_dir / "fig1_worked_cv.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2_convergence_efficiency(data: dict, out_dir: Path) -> None:
    exp1 = data["experiment_1_single_date"]
    exp2 = data["experiment_2_multi_date_cva"]
    budgets = [64, 128, 256, 512, 1024, 2048]
    n_arr = np.array(budgets, dtype=float)

    def get_rmse(method: str) -> np.ndarray:
        return np.array([exp1["by_budget"][str(n)]["methods"][method]["rmse"] for n in budgets])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.05), constrained_layout=True)

    # Panel A: Log-log RMSE vs N
    style_axes(ax1)
    ax1.loglog(n_arr, get_rmse("plain"), color=INK, marker="o", ms=4.5, lw=1.5, label="Plain MC")
    ax1.loglog(n_arr, get_rmse("av"), color=BLUE, marker="s", ms=4.3, lw=1.4, label="Antithetic (AV)")
    ax1.loglog(n_arr, get_rmse("av_cv_pilot"), color=ORANGE, marker="^", ms=4.5, lw=1.3, ls="--", label="AV + CV (Pilot)")
    ax1.loglog(n_arr, get_rmse("cv_pilot"), color=TEAL, marker="D", ms=4.2, lw=1.6, label="CV (Pilot-Split)")
    ax1.loglog(n_arr, get_rmse("cv_oracle"), color=TEAL, lw=1.1, ls=":", label=r"CV (Oracle $c^\star$)")

    # Reference N^{-1/2} slope line
    ref_y = 1.18 * get_rmse("plain")[0] * (n_arr / n_arr[0]) ** (-0.5)
    ax1.loglog(n_arr, ref_y, color=MUTED, lw=0.9, ls="-.", label=r"$O(N^{-1/2})$ slope")

    ax1.set_xticks(budgets)
    ax1.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax1.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax1.set_yticks([0.15, 0.2, 0.3, 0.5, 1.0, 2.0])
    ax1.set_yticklabels(["0.15", "0.20", "0.30", "0.50", "1.00", "2.00"])
    ax1.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax1.set_title("(a) Single-Date RMSE vs. Total Budget $N$")
    ax1.set_xlabel("Total Payoff Evaluations $N$ (log scale)")
    ax1.set_ylabel("Empirical RMSE in USD (log scale)")
    ax1.legend(loc="lower left", ncol=2, fontsize=6.8, columnspacing=0.8, handlelength=1.8)

    # Panel B: Work-Normalized Efficiency at N=512 (M=1 vs M=20)
    style_axes(ax2)
    labels = ["Plain MC", "Antithetic\n(AV)", "AV + CV\n(Pilot)", "CV\n(Pilot)"]
    keys = ["plain", "av", "av_cv_pilot", "cv_pilot"]
    wne_m1 = [exp1["runtime_efficiency"]["512"][k]["work_norm_eff"] for k in keys]
    wne_m20 = [exp2["by_budget"]["512"]["methods"][k]["work_norm_eff"] for k in keys]

    x = np.arange(len(labels))
    w = 0.39
    b1 = ax2.bar(x - w / 2, wne_m1, width=w, color=BLUE, edgecolor="white", lw=0.5, label="Single-Date ($M=1$)", zorder=3)
    b2 = ax2.bar(x + w / 2, wne_m20, width=w, color=TEAL, edgecolor="white", lw=0.5, label="Multi-Date CVA ($M=20$)", zorder=3)

    for bars, dx in ((b1, -0.025), (b2, 0.025)):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2 + dx,
                h + 0.18,
                f"{h:.2f}x",
                ha="center",
                va="bottom",
                fontsize=6.2,
                color=INK,
                fontweight="bold",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, max(wne_m20) * 1.18)
    ax2.set_title("(b) Work-Normalized Efficiency ($N=512$)")
    ax2.set_ylabel("Efficiency vs. Plain MC (higher is better)")
    ax2.legend(loc="upper left")

    fig.savefig(out_dir / "fig2_convergence_efficiency.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3_failure_modes(data: dict, out_dir: Path) -> None:
    truth = data["exact_ground_truth"]
    exp3 = data["experiment_3_failure_modes"]
    exp1_512 = data["experiment_1_single_date"]["by_budget"]["512"]["methods"]
    c_star = truth["c_star"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.05), constrained_layout=True)

    # Panel A: Control overcorrection parabola
    style_axes(ax1)
    c_dense = np.linspace(0.0, 1.62, 200)
    vy, vx, cov = truth["Var_Y"], truth["Var_X"], truth["Cov_XY"]
    exact_curve = 1.0 - 2.0 * c_dense * cov / vy + (c_dense ** 2) * vx / vy

    ax1.axvspan(2.0 * c_star, 1.65, color=ORANGE_BG, alpha=0.85, zorder=1)
    ax1.axhline(1.0, color=MUTED, lw=1.0, ls="--", zorder=2)
    ax1.plot(c_dense, exact_curve, color=TEAL, lw=1.7, zorder=3, label="Exact $V(c)/V(0)$")

    sweep = exp3["overcorrection_sweep"]
    c_pts = [r["c"] for r in sweep if abs(r["c"] * 10 - round(r["c"] * 10)) < 1e-3]
    emp_pts = [r["emp_var_ratio"] for r in sweep if abs(r["c"] * 10 - round(r["c"] * 10)) < 1e-3]
    ax1.scatter(c_pts, emp_pts, s=16, color=INK, zorder=4, label="Empirical ($N=64$)")

    min_ratio = 1.0 - truth["rho_XY_sq"]
    ax1.scatter([c_star], [min_ratio], s=38, color=TEAL, edgecolor="white", lw=0.7, zorder=5)
    ax1.annotate(
        rf"Optimum $c^\star={c_star:.3f}$" + f"\n(ratio {min_ratio:.2f})",
        xy=(c_star, min_ratio),
        xytext=(0.32, 0.72),
        fontsize=7.1,
        color=TEAL,
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=TEAL, lw=0.6),
    )

    ax1.scatter([2.0 * c_star], [1.0], s=34, color=ORANGE, edgecolor="white", lw=0.7, zorder=5)
    ax1.annotate(
        rf"Break-even $2c^\star={2*c_star:.2f}$",
        xy=(2.0 * c_star, 1.0),
        xytext=(0.68, 1.48),
        fontsize=7.1,
        color=ORANGE,
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=ORANGE, lw=0.6),
    )
    ax1.text(1.45, 0.25, "Worse than\nPlain MC", fontsize=7.0, color=ORANGE, ha="center", fontweight="bold")

    ax1.set_xlim(0.0, 1.63)
    ax1.set_ylim(0.0, 2.25)
    ax1.set_title("(a) Control Multiplier Overcorrection")
    ax1.set_xlabel("Control Multiplier $c$")
    ax1.set_ylabel("Variance Ratio $V(c) / V(0)$")
    ax1.legend(loc="upper left", fontsize=7.1)

    # Panel B: Variance ratio across regimes (N=512)
    style_axes(ax2)
    otm150 = next(r for r in exp3["strike_sweep"] if abs(r["K"] - 150.0) < 1e-6)
    sym = exp3["non_monotone_symmetric"]

    regimes = ["Forward\n($K=100$)", "Deep OTM\n($K=150$)", "Bilateral\n$|S_T - K|$"]
    av_ratios = [
        1.0 / exp1_512["av"]["vrf_vs_plain"],
        otm150["emp_av_var_ratio"],
        sym["emp_av_var_ratio"],
    ]
    cv_ratios = [
        1.0 / exp1_512["cv_pilot"]["vrf_vs_plain"],
        otm150["emp_cv_pilot_var_ratio"],
        sym["emp_cv_pilot_var_ratio"],
    ]
    avcv_ratios = [
        1.0 / exp1_512["av_cv_pilot"]["vrf_vs_plain"],
        otm150["emp_av_cv_pilot_var_ratio"],
        sym["emp_av_cv_pilot_var_ratio"],
    ]

    ax2.axhspan(1.0, 2.20, color=ORANGE_BG, alpha=0.75, zorder=1)
    ax2.axhline(1.0, color=ORANGE, lw=1.0, ls="--", zorder=2)
    ax2.text(-0.42, 1.05, "Plain MC = 1.0\n(above hurts)", fontsize=6.8, color=ORANGE, ha="left", va="bottom", fontweight="bold")

    x = np.arange(len(regimes))
    w = 0.25
    b_av = ax2.bar(x - w, av_ratios, width=w, color=BLUE, edgecolor="white", lw=0.5, label="Antithetic (AV)", zorder=3)
    b_cv = ax2.bar(x, cv_ratios, width=w, color=TEAL, edgecolor="white", lw=0.5, label="CV (Pilot-Split)", zorder=3)
    b_ac = ax2.bar(x + w, avcv_ratios, width=w, color=ORANGE, edgecolor="white", lw=0.5, label="AV + CV (Pilot)", zorder=3)

    for bars in (b_av, b_cv, b_ac):
        for bar in bars:
            h = bar.get_height()
            if np.isnan(h):
                continue
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.04,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.7,
                color=INK,
                fontweight="bold",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(regimes)
    ax2.set_ylim(0.0, 2.20)
    ax2.set_title("(b) Variance Ratio Across Regimes ($N=512$)")
    ax2.set_ylabel("Variance Ratio vs. Plain MC (<1 helps)")
    ax2.legend(loc="upper left", fontsize=7.0)

    fig.savefig(out_dir / "fig3_failure_modes.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    report_dir = Path(__file__).resolve().parent
    data = json.loads((report_dir / "results.json").read_text(encoding="utf-8"))
    configure_style()
    make_fig1_worked_cv(data, report_dir)
    make_fig2_convergence_efficiency(data, report_dir)
    make_fig3_failure_modes(data, report_dir)
    print("Generated fig1_worked_cv.pdf, fig2_convergence_efficiency.pdf, fig3_failure_modes.pdf")


if __name__ == "__main__":
    main()
