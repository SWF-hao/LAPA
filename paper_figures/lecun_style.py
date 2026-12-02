"""House style of the main-text figures, after the figures of recent JEPA / world-model papers
(LeWM, HWM, H-JEPA):
  - DejaVu Sans everywhere (text and mathtext), as in their matplotlib figures;
  - thin full-box axes in dark gray, faint solid horizontal grid behind the data;
  - lines with small round markers and capped error bars;
  - gray for baselines, saturated tab10 hues for the method: blue = high level / landing model / LAPA,
    orange = low level / dynamics (the same two hues as hlc / llc in the TikZ overview);
  - bars as pastel fills with a darker edge of the same hue (LeWM, HWM), values set in ink, never in the series colour;
  - frameless legends, centred panel titles.
Palette check (dataviz validate_palette.js, light mode): BLUE/ORANGE categorical pass (orange < 3:1 contrast, relieved
by legends and direct labels); BLUE_L -> BLUE ordinal ramp passes (light end 2.13:1).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, MUTED = "#1a1a1a", "#4a4a4a", "#8c8c8c"
SPINE, GRID = "#3c3c3c", "#e4e4e4"
BLUE, BLUE_D, BLUE_L, BLUE_P = "#1f77b4", "#165a8a", "#7fb5e0", "#d2e5f4"   # method; edge; one round; pale wash
ORANGE, ORANGE_D, ORANGE_P = "#ff7f0e", "#c25e05", "#fde2c8"
GRAY, GRAY_L, GRAY_P = "#7f7f7f", "#c7c7c7", "#ececec"                     # baseline edge / fill / wash
REACHED = "#d6d6d6"
METHOD = "LAPA"   # method name in labels and legends; keep in sync with \lapa in main.tex


def setup(base=7.0):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "font.size": base, "axes.titlesize": base + 0.4, "axes.labelsize": base,
        "xtick.labelsize": base - 0.6, "ytick.labelsize": base - 0.6, "legend.fontsize": base - 0.6,
        "axes.linewidth": 0.6, "axes.edgecolor": SPINE, "axes.labelcolor": INK, "text.color": INK,
        "axes.titlepad": 4.0, "axes.labelpad": 2.5,
        "xtick.color": SPINE, "ytick.color": SPINE, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
        "xtick.minor.size": 0, "ytick.minor.size": 0,
        "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "legend.frameon": False, "legend.handletextpad": 0.4, "legend.columnspacing": 1.0,
        "legend.borderaxespad": 0.2, "legend.handlelength": 1.2,
        "lines.linewidth": 1.3, "lines.markersize": 3.2, "errorbar.capsize": 1.6,
        "hatch.linewidth": 0.5, "hatch.color": GRAY,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    })


def hgrid(ax):
    """Faint solid horizontal grid behind the data (H-JEPA)."""
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)


def vgrid(ax):
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)


def bar_style(kind):
    """Fill / edge / hatch of the bar kinds shared by the figures."""
    return {
        "offline": dict(facecolor=GRAY_L, edgecolor=GRAY, linewidth=0.6),
        "demo": dict(facecolor="white", edgecolor=GRAY, linewidth=0.6, hatch="//////"),
        "agent": dict(facecolor=BLUE_L, edgecolor=BLUE, linewidth=0.6),
        "method": dict(facecolor=BLUE, edgecolor=BLUE_D, linewidth=0.6),
        "base_h": dict(facecolor=GRAY_P, edgecolor=GRAY, linewidth=0.6),
        "method_h": dict(facecolor=BLUE_P, edgecolor=BLUE, linewidth=0.8),
    }[kind]


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=220)
