"""Shared figure style for n2_brake (serif fonts, PDF + PNG), matching the other formulation folders."""
import matplotlib

matplotlib.use("Agg")


def setup():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "serif", "mathtext.fontset": "dejavuserif", "figure.dpi": 150,
                         "savefig.bbox": "tight", "pdf.fonttype": 42})
    return plt


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", dpi=200 if ext == "png" else None)
    import matplotlib.pyplot as plt
    plt.close(fig)
