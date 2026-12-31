"""Fig. 2 of the article (post-training SmolVLA on LIBERO): data reduction, trajectory type and new tasks. Reads the results in
posttraining/, writes figures/training.pdf and prints every number."""
import json, re, statistics as st, sys
from scipy.stats import t as tdist
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
from figstyle import *
P, O, mean = H / "posttraining", H / "figures", st.mean; C = P / "data_reduction" / "results"; O.mkdir(exist_ok=True)
INK, GRAY, BLUE, ORANGE = "#222222", "#6B6B6B", "#2B6CA3", "#D9742B"
plt.rcParams.update({"ytick.major.size": 0, "axes.grid": False, "axes.linewidth": 0.6, "axes.edgecolor": "#555555"})
num = lambda v: f"{v + (1e-6 if v > 0 else -1e-6):+.1f}".replace("-", "\u2212")


def strip(axs, y, text):
    """Heading of a group: the name in bold, with a thin line above it across all panels."""
    if y > 0:
        for a in axs: a.axhline(y - 0.5, color="#B8B8B8", lw=0.6, zorder=1)
    axs[0].text(0.01, y, text, va="center", ha="left", fontweight="bold", fontsize=8.8, color=INK, transform=axs[0].get_yaxis_transform(), clip_on=False, zorder=10)
    axs[0].set_zorder(5); axs[0].patch.set_visible(False)


b1 = json.load(open(P / "trajectory_type" / "b1_replicate.json")); c0 = mean(b1["C0"]["all"]); acc = {}
for f in C.glob("*_n6_s*.json"):
    m = re.match(r"(\w+?)_n6_s(\d)", f.name); x = [v for q in json.load(open(f))["per_task"] for v in q["metrics"]["successes"]]
    assert len(x) == 400; acc[m[1], int(m[2])] = 100 * mean(x)
A = [(lab, [x - c0 for x in b1[k]["all"]], c) for lab, k, c in (("Takeovers", "G15", BLUE), ("Successes", "S15", BLUE), ("Demonstrations", "D15", BLUE), ("Random mix", "MIX15", ORANGE), ("Failures", "F15", ORANGE))]
B = [(lab, [acc[k, i] - acc["ref", i] for i in range(5)], "#8A8A8A") for lab, k in (("Lossy compression (4\u00d7)", "q4"), ("Lossy compression (16\u00d7)", "q16"), ("Frame downsampling", "drop6"), ("Resolution downsampling", "h4"), ("Resolution downsampling,\ntested at the same resolution", "h4match"), ("Change-based selection", "change"))]
S12 = P / "new_tasks" / "results" / "summary12.json"; NB = 12 if S12.exists() else 6      # 12 blocks and the event arm, once all runs are in
nt = json.load(open(S12 if NB == 12 else P / "new_tasks" / "results" / "summary.json"))["runs"]
dn = lambda arm, g: [nt[f"b{b}_{arm}"][g] - nt[f"b{b}_none"][g] for b in range(1, NB + 1)]
N = [(lab, dn(k, "new"), mean(dn(k, "old"))) for lab, k in (("Random order,\nfailures not labeled", "random_all"), ("Random order", "random_drop"), ("Uncertainty", "uncertainty"),
                                                          *((("Event: takeover", "event_takeover"),) if NB == 12 else ()),
                                                          ("Outcome-based selection", "outcome"), ("Outcome-and-channel\nupload (ours)", "ours"))]
fig = plt.figure(figsize=(3.45, 4.33)); t = fig.add_axes((0.0, 0.1, 0.415, 0.89)); a = fig.add_axes((0.415, 0.1, 0.58, 0.89), sharey=t); y = 0; XV, XO = 31.5, 41.5
base_a = mean([acc["ref", i] for i in range(5)]); base_n = {g: mean([nt[f"b{b}_none"][g] for b in range(1, NB + 1)]) for g in ("new", "old")}
p1 = lambda x: f"{x + 1e-9:.1f}%"      # round half up, so 65.55 reads 65.6 as in the text
BASE = {"Dat": f"Original video: {p1(base_a)}", "Tra": f"No added data: {p1(c0)}", "New": f"No upload: {p1(base_n['new'])}, {p1(base_n['old'])}"}   # in the order of the New and Old columns on the same row   # the success rate that each change is measured from
for title, rows in (("Data reduction", B), ("Trajectory type", A), ("New tasks", N)):
    strip((t, a), y, title); a.text(-38.3, y, BASE[title[:3]], va="center", ha="left", fontsize=7.4, color=GRAY, style="italic", zorder=6, bbox=dict(fc="white", ec="none", pad=0.6))
    if title.startswith("New"):
        for x, h in ((XV, "New"), (XO, "Old")): a.text(x, y, h, va="center", ha="right", fontsize=7.4, color=GRAY, style="italic")
    y += 1
    for row in rows:
        lab, d = row[0], row[1]; v = mean(d); two = "\n" in lab; y += 0.22 * two      # a label on two lines gets a taller row
        t.text(0.07, y, lab, va="center", ha="left", fontsize=8, linespacing=1.12, color=INK, transform=t.get_yaxis_transform())
        a.barh(y, v, 0.62, color="#7FA6C9", lw=0, zorder=2); h = tdist.ppf(0.975, len(d) - 1) * st.stdev(d) / len(d) ** 0.5; a.errorbar(v, y, xerr=[[h], [h]], color=INK, lw=0.7, capsize=1.8, capthick=0.7, zorder=4)   # 95% t interval of the average
        a.text(XV, y, num(v), va="center", ha="right", fontsize=7.8, color=INK)
        if isinstance(row[2], float): a.text(XO, y, num(row[2]), va="center", ha="right", fontsize=7.8, color=GRAY)
        print(f"{lab!r:40s} {v:+.2f} [{min(d):+.1f}, {max(d):+.1f}] CI [{v - h:+.1f}, {v + h:+.1f}]"); y += 1 + 0.22 * two
[t.spines[k].set_visible(False) for k in t.spines]; t.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False); a.axvline(0, color=INK, lw=0.7, zorder=3); a.set_ylim(y - 0.45, -0.5); a.tick_params(labelleft=False); a.set_xlim(-39, 42.5); a.set_xticks([-30, -20, -10, 0, 10, 20])
a.set_xlabel("Change in success rate (points)"); fig.savefig(O / "training.pdf", bbox_inches="tight", pad_inches=0.02)
