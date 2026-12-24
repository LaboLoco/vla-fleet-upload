"""Chart styles. STYLE picks one of three quiet looks; every figure of both reports follows it."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
STYLE = os.environ.get("FIGSTYLE", "A")
SERIF, SANS = ["Times New Roman", "Times", "DejaVu Serif"], ["Arial", "Helvetica", "DejaVu Sans"]
S = {
    # light tints with thin dark outlines, boxed axes, serif text as in the paper body
    "A": dict(font=SERIF, box=True, fs=8, drop=("#C9DAEA", "#33506B", ""), uses=("#F4DDCF", "#8A5136", "////"), base=("#E3E3E3", "#555555", ""),
              lines=dict(ours="#1F4E79", dual="#5B8DB8", comp="#6B8E5A", base="#7A7A7A", loss="#A65A3A")),
    # muted solid colors, no outlines, open axes, light grid
    "B": dict(font=SANS, box=False, fs=7.3, drop=("#6E93B5", "none", ""), uses=("#DDB39C", "none", ""), base=("#B5B9BE", "none", ""),
              lines=dict(ours="#2F5F8A", dual="#86AACB", comp="#8CA87C", base="#9A9FA5", loss="#C08B6E")),
    # grayscale with one blue
    "C": dict(font=SERIF, box=True, fs=8, drop=("#4A6F94", "#22384D", ""), uses=("#FFFFFF", "#333333", ""), base=("#BDBDBD", "#333333", ""),
              lines=dict(ours="#2B5580", dual="#2B5580", comp="#222222", base="#8A8A8A", loss="#8A8A8A")),
}[STYLE]
plt.rcParams.update({
    "font.family": "serif" if S["font"] is SERIF else "sans-serif", "font.serif": SERIF, "font.sans-serif": SANS, "mathtext.fontset": "stix",
    "font.size": S["fs"], "axes.titlesize": S["fs"] + 0.5, "axes.labelsize": S["fs"], "xtick.labelsize": S["fs"] - 0.5, "ytick.labelsize": S["fs"] - 0.5,
    "legend.fontsize": S["fs"] - 0.5, "legend.frameon": False, "axes.linewidth": 0.6, "axes.spines.top": S["box"], "axes.spines.right": S["box"],
    "xtick.direction": "in" if S["box"] else "out", "ytick.direction": "in" if S["box"] else "out", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.axisbelow": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.5,
    "axes.grid": not S["box"], "axes.grid.axis": "y", "hatch.linewidth": 0.35, "pdf.fonttype": 42})


def kw(which):
    f, e, h = S[which]
    return dict(facecolor=f, edgecolor=e, hatch=h, linewidth=0.6 if e != "none" else 0)


KEYS = [Patch(**kw("drop"), label="Trainer drops failures"), Patch(**kw("uses"), label="Trainer uses everything")]


def paired_bars(ax, xs, vals, w=0.38, horizontal=False):
    """vals: list of (value if the trainer drops failures, value if it uses everything)."""
    f = ax.barh if horizontal else ax.bar
    for i, which in enumerate(("drop", "uses")):
        o = (i - 0.5) * w * (-1 if horizontal else 1)
        f([x + o for x in xs], [v[i] for v in vals], w, **kw(which), zorder=2)
