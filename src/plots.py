"""Style graphique commun (palette validée, marques fines, grille discrète)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelcolor": C.COLORS["text2"], "axes.edgecolor": C.COLORS["grid"],
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": C.COLORS["grid"], "grid.linewidth": 0.7,
        "xtick.color": C.COLORS["text2"], "ytick.color": C.COLORS["text2"],
        "lines.linewidth": 2, "legend.frameon": False,
        "axes.prop_cycle": matplotlib.cycler(color=C.SERIES),
    })


def save(fig, name):
    path = C.FIG_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return path
