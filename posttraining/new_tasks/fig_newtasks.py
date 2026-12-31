"""New-task figure of the paper: what each method uploads and how the model changes. Writes ../../figures/newtasks.pdf."""
import json, statistics as st, sys
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "report"))
from figstyle import *
INK, BAR, mean = "#222222", "#7FA6C9", st.mean
plt.rcParams.update({"ytick.major.size": 0, "axes.grid": False, "axes.linewidth": 0.6, "axes.edgecolor": "#555555"})
num = lambda v: f"{v + (1e-6 if v > 0 else -1e-6):+.1f}".replace("-", "\u2212")
runs = json.load(open(H / "results" / "summary.json"))["runs"]
tk = {}
for b in range(1, 7):
    for k, v in json.load(open(H / "deliver" / f"b{b}.json"))["table"].items(): tk.setdefault(k, []).append(v["corr_new"])
ROWS = [("Random order,\nfailures not labeled", "random_all", "random"), ("Random order", "random_drop", "random"), ("Uncertainty", "uncertainty", "uncertainty"),
        ("Outcome-based selection", "outcome", "outcome"), ("Outcome-and-channel\nupload (ours)", "ours", "ours")]
fig = plt.figure(figsize=(3.45, 1.95)); t = fig.add_axes((0.0, 0.22, 0.4, 0.66))
pa = fig.add_axes((0.42, 0.22, 0.285, 0.66), sharey=t); pb = fig.add_axes((0.715, 0.22, 0.285, 0.66), sharey=t)
t.text(0.97, -0.85, "Takeovers", ha="right", va="center", fontsize=7.4, color=INK, transform=t.get_yaxis_transform())
for y, (lab, arm, strat) in enumerate(ROWS):
    t.text(0.0, y, lab, va="center", ha="left", fontsize=7.6, color=INK, transform=t.get_yaxis_transform())
    t.text(0.97, y, f"{mean(tk[strat]):.1f}", va="center", ha="right", fontsize=7.6, color=INK, transform=t.get_yaxis_transform())
    for ax, g, xt in ((pa, "new", 27.5), (pb, "old", 9.6)):
        d = [runs[f"b{b}_{arm}"][g] - runs[f"b{b}_none"][g] for b in range(1, 7)]; v = mean(d)
        ax.barh(y, v, 0.6, color=BAR, lw=0, zorder=2); ax.errorbar(v, y, xerr=[[v - min(d)], [max(d) - v]], color=INK, lw=0.7, capsize=1.6, capthick=0.7, zorder=4)
        print(f"{lab:36s} {g} {v:+.1f} [{min(d):+.1f}, {max(d):+.1f}]")
[t.spines[k].set_visible(False) for k in t.spines]; t.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
for ax, title, lim, ticks in ((pa, "(a) New tasks", (-4, 23), [0, 10, 20]), (pb, "(b) Old tasks", (-18, 9), [-10, 0])):
    ax.axvline(0, color=INK, lw=0.7, zorder=3); ax.set_xlim(*lim); ax.set_xticks(ticks); ax.tick_params(labelleft=False, labelsize=7.4); ax.set_title(title, fontsize=8, pad=4)
pa.set_ylim(len(ROWS) - 0.5, -0.6); fig.supxlabel("Change in success rate (points)", fontsize=8, y=0.02)
fig.savefig(H.parent.parent / "figures" / "newtasks.pdf", bbox_inches="tight", pad_inches=0.02)
