"""Figures for h1a_feasibility.py (plain matplotlib)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FixedLocator, NullFormatter
import h1a_feasibility as h

FOCAL_EPS = 0.1
TITLES = {"density": "a  Denser input", "gain": "b  Stronger input",
          "lognormal": "c  Graded input", "background": "d  Added background"}
BG_TICKS = [1, 2, 4]
FMT = FuncFormatter(lambda v, _: f"{v:g}")


def style():
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
                         "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "axes.titlelocation": "left",
                         "savefig.dpi": 400, "savefig.bbox": "tight",
                         "pdf.fonttype": 42})


def eps_colors(eps):
    cm = plt.get_cmap("viridis")
    return {e: cm(v) for e, v in zip(eps, np.linspace(0.0, 0.85, len(eps)))}


def _eps_label(e):
    return f"{e:g}" + ("  (recommended)" if np.isclose(e, FOCAL_EPS) else "")


def fig_size_and_empty(df, eps=h.EPS_REL):
    cur = h.curves(df)
    cols = eps_colors(eps)
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.8), sharex="col", sharey="row")
    for j, shape in enumerate(h.SHAPES):
        for e in eps:
            c = cur[(cur["shape"] == shape) & np.isclose(cur.eps_rel, e)].sort_values("rel_drive")
            lw = 2.2 if np.isclose(e, FOCAL_EPS) else 1.0
            axes[0, j].plot(c.rel_drive, c["size"], color=cols[e], lw=lw, label=_eps_label(e))
            axes[1, j].plot(c.rel_drive, c.frac_empty, color=cols[e], lw=lw)
        axes[0, j].axhline(h.K, color="k", ls="--", lw=1, label="k-WTA (k = 41)")
        for ax in axes[:, j]:
            ax.axvline(1.0, color="0.65", ls=":", lw=0.8)
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(FMT)
            ax.xaxis.set_minor_formatter(NullFormatter())
        axes[0, j].set_title(TITLES[shape])
    axes[1, 3].xaxis.set_major_locator(FixedLocator(BG_TICKS))
    axes[0, 0].set_yscale("symlog", linthresh=1)
    axes[0, 0].yaxis.set_major_locator(FixedLocator([0, 1, 10, 100, 1000]))
    axes[0, 0].yaxis.set_major_formatter(FMT)
    axes[0, 0].set_ylim(-0.1, 3000)
    axes[0, 0].set_ylabel("Assembly size\n(active of 2048)")
    axes[1, 0].set_ylabel("Fraction of inputs\nwith empty assembly")
    axes[1, 0].set_ylim(-0.03, 1.03)
    fig.supxlabel("Mean drive relative to the reference input", fontsize=9, y=0.06)
    hd, lb = axes[0, 0].get_legend_handles_labels()
    fig.legend(hd, lb, title="ε / reference drive", loc="upper center", ncol=7,
               bbox_to_anchor=(0.5, 0.02), columnspacing=1.0, handlelength=1.6)
    fig.subplots_adjust(wspace=0.08, hspace=0.14, bottom=0.14)
    return fig


def fig_eps_window(fine, window=(0.05, 0.15)):
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    ax.axvspan(*window, color="0.9", lw=0)
    ax.axhline(0, color="k", lw=0.8)
    styles = {0.1: ":", 0.25: "-", 0.5: "--"}
    colors = {"gain": "#0072B2", "background": "#D55E00"}
    names = {"gain": "stronger input (gain)", "background": "added uniform background"}
    for shape in ("gain", "background"):
        for pc, ls in styles.items():
            c = fine[(fine["shape"] == shape) & np.isclose(fine.p_conn, pc) & (fine.eps_rel > 0)].sort_values("eps_rel")
            ax.plot(c.eps_rel, c.slope_loglog_at_ref, color=colors[shape], ls=ls, lw=1.4,
                    label=f"{names[shape]}, p = {pc:g}")
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(FMT)
    ax.set_xlabel("ε / reference drive")
    ax.set_ylabel("Size–drive slope at reference\n(log–log, 0.5× to 2×)")
    ax.set_title("Only small ε keeps both normalisation signatures")
    ax.text(np.sqrt(window[0] * window[1]), 13, "recommended\nwindow", ha="center", va="top", fontsize=7, color="0.3")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), title="manipulation, connection prob.")
    return fig


def fig_theta(df, eps=FOCAL_EPS):
    d = df[np.isclose(df.eps_rel, eps)]
    mults = sorted(d.theta_mult.unique())
    greys = {m: plt.get_cmap("Greys")(v) for m, v in zip(mults, np.linspace(0.35, 1.0, len(mults)))}
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.6), sharey=True)
    for ax, shape in zip(axes, h.SHAPES):
        for m in mults:
            c = h.curves(d, theta_mult=m)
            c = c[c["shape"] == shape].sort_values("rel_drive")
            ax.plot(c.rel_drive, c["size"], color=greys[m], lw=2.0 if m == 1.0 else 1.0, label=f"θ × {m:g}")
        ax.axhline(h.K, color="k", ls="--", lw=1)
        ax.axvline(1.0, color="0.65", ls=":", lw=0.8)
        ax.set_xscale("log"); ax.xaxis.set_major_formatter(FMT)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(TITLES[shape])
    axes[3].xaxis.set_major_locator(FixedLocator(BG_TICKS))
    axes[0].set_yscale("symlog", linthresh=1)
    axes[0].yaxis.set_major_locator(FixedLocator([0, 1, 10, 100, 1000]))
    axes[0].yaxis.set_major_formatter(FMT); axes[0].set_ylim(-0.1, 3000)
    axes[0].set_ylabel("Assembly size\n(active of 2048)")
    fig.supxlabel("Mean drive relative to the reference input", fontsize=9, y=0.12)
    hd, lb = axes[0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.06),
               title=f"Threshold relative to calibrated θ (ε = {eps:g} × reference drive)")
    fig.subplots_adjust(wspace=0.08, bottom=0.27)
    return fig


def save_all(df, out, fine=None):
    style(); out = Path(out)
    figs = {"fig1_size_and_empty_vs_drive.png": fig_size_and_empty(df),
            "fig3_theta_sensitivity.png": fig_theta(df)}
    if fine is not None:
        figs["fig2_eps_window.png"] = fig_eps_window(fine)
    for name, f in figs.items():
        f.savefig(out / name); plt.close(f)
