"""Fig. 3 of the paper (fleet simulation). Writes figures/fleet.pdf and prints every number."""
import json, statistics as st, sys
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
from figstyle import *
R, O, mean = H / "results", H / "figures", st.mean
INK, GRAY, BLUE, ORANGE = "#222222", "#6B6B6B", "#2B6CA3", "#D9742B"
plt.rcParams.update({"ytick.major.size": 0, "axes.grid": False, "axes.linewidth": 0.6, "axes.edgecolor": "#555555"})
num = lambda v: f"{v + (1e-6 if v > 0 else -1e-6):+.1f}".replace("-", "\u2212")
cal, tig = {}, {}
for r in json.load(open(R / "calib.json")): cal.setdefault((r["method"], r["cap"], r["train_on_failures"]), []).append(r)
for r in json.load(open(R / "tight.json")): tig.setdefault((r["method"], r["train_on_failures"]), []).append(r)
for r in json.load(open(R / "taxonomy.json")) + json.load(open(R / "same_sched.json")) + json.load(open(R / "outcome_robot.json")) + json.load(open(R / "nolabel.json")) + [x for x in json.load(open(R / "rule.json")) if x["test"] == "parts"]:
    if r["setting"] == "calib": cal.setdefault((r["method"], r["cap"], r["train_on_failures"]), []).append(r)
    if r["setting"] == "tight": tig.setdefault((r["method"], r["train_on_failures"]), []).append(r)
gain = lambda x: mean(100 * (r["experienced"] - r["init"]) for r in x)


def strip(axs, y, text):
    """Heading of a group: the name in bold, with a thin line above it across all panels."""
    if y > 0:
        for a in axs: a.axhline(y - 0.5, color="#B8B8B8", lw=0.6, zorder=1)
    axs[0].text(0.01, y, text, va="center", ha="left", fontweight="bold", fontsize=8.8, color=INK, transform=axs[0].get_yaxis_transform(), clip_on=False, zorder=10)
    axs[0].set_zorder(5); axs[0].patch.set_visible(False)


# ---------------------------------------------------------------- fleet simulation
ROWS = [("Data reduction", [("compress_pf", "Lossy compression (4\u00d7)")]),
        ("Data selection", [("similar_1", "Similarity"), ("dual_pf", "Uncertainty"), ("info_pf", "Information gain"), ("balance_own", "Distribution"), ("coverage_pf", "Coverage"),
                            ("utility_pf", "Training loss"), ("takeover_low", "Event: takeover"), ("trigger_pf", "Event: takeover or failure")]),
        ("Uplink scheduling", [("coordinated", "Coordinated reporting"), ("offshift", "Periodic"), ("aoi", "Deadline"), ("all_pf", "Proportional fair"),
                               ("maxweight", "Channel and buffer"), ("tccn_clip", "Learning-aware: uncertainty"), ("tccn_ep", "Learning-aware: training loss")])]
ROWS.append(("Uploading by outcome and channel", [("outcome_robot", "Outcome-based selection"), ("outcome_channel", "Outcome-and-channel upload (ours)"), ("outcome_channel_comp", "\u2003with compression (ours)"), ("outcome_channel_nolabel", "\u2003without success check (ours)")]))
# (a) larger uplink and (b) tight uplink: change in the fleet success rate; (c) tight uplink: takeovers uploaded
fig = plt.figure(figsize=(7.1, 4.0)); LW = 0.27; t = fig.add_axes((0.0, 0.115, LW, 0.785))
la = fig.add_axes((LW, 0.115, 0.25, 0.785), sharey=t); lb = fig.add_axes((LW + 0.275, 0.115, 0.25, 0.785), sharey=t); r = fig.add_axes((0.825, 0.115, 0.17, 0.785), sharey=t); y = 0; G = {}
for h, rows in ROWS:
    strip((t, la, lb, r), y, h); y += 1
    for k, lab in rows:
        assert len(cal[k, 300, False]) == len(cal[k, 300, True]) == len(tig[k, False]) == len(tig[k, True]) == 3, k
        G[k] = (y, (gain(cal[k, 300, False]), gain(cal[k, 300, True])), (gain(tig[k, False]), gain(tig[k, True])), 100 * mean(x["tk_share"] for x in tig[k, False]))
        t.text(0.05, y, lab, va="center", ha="left", fontsize=8.7, color=INK, transform=t.get_yaxis_transform())
        print(f"{h:18s} {lab:34s} larger {G[k][1][0]:+.2f} {G[k][1][1]:+.2f}  tight {G[k][2][0]:+.2f} {G[k][2][1]:+.2f}  takeovers {G[k][3]:.1f}"); y += 1
XL, XN1, XN2 = (-5.5, 8.0), 6.05, 7.85
for ax, col, title in ((la, 1, "(a) Larger uplink"), (lb, 2, "(b) Tight uplink")):
    best = (max(v[col][0] for v in G.values()), max(v[col][1] for v in G.values()))
    for k, v in G.items():
        y0, (d, u) = v[0], v[col]
        ax.plot([u, d], [y0, y0], color="#BDBDBD", lw=1.6, zorder=2, solid_capstyle="round")
        same = abs(d - u) < .15      # draw equal values as a square inside a larger circle
        ax.plot(d, y0, "o", ms=8.2 if same else 5.8, mfc=BLUE, mec="white", mew=0.5, zorder=3); ax.plot(u, y0, "s", ms=3.9 if same else 5.2, mfc=ORANGE, mec="white", mew=0.5, zorder=4)
        for x, val, b in ((XN1, d, best[0]), (XN2, u, best[1])):
            ax.text(x, y0, num(val), va="center", ha="right", fontsize=8.1, color="#B3261E" if val < 0 else INK, fontweight="bold" if val == b or val < 0 else "normal")
    ax.axvspan(XL[0], 0, color="#FCF3F1", lw=0, zorder=-1); ax.axvline(0, color=INK, lw=0.7, zorder=1)
    ax.set_xlim(*XL); ax.set_xticks([-4, -2, 0, 2, 4]); ax.set_xlabel("Change in fleet success rate (points)", fontsize=8.6); ax.set_title(title, pad=19, fontsize=9.4); ax.tick_params(labelsize=8.4)
    for x, m, c in ((XN1 - 0.5, "o", BLUE), (XN2 - 0.5, "s", ORANGE)): ax.plot(x, 0, m, ms=5, mfc=c, mec="white", mew=0.5, zorder=5)
la.text(-5.25, 5, "worse than\nno update", fontsize=8.2, style="italic", color="#B3261E", va="center", ha="left")
fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=5.6, mfc=BLUE, mec="white", label="Failures labeled (edge drops them)"), Line2D([], [], ls="", marker="s", ms=5, mfc=ORANGE, mec="white", label="Failures not labeled (edge trains on all)")],
           loc="lower center", bbox_to_anchor=(LW + 0.2625, 0.905), ncol=2, fontsize=8.6, handletextpad=0.1, columnspacing=1.6, borderaxespad=0.2, frameon=False)
bs = max(v[3] for v in G.values())
for k, (y0, _, _, sh) in G.items():
    r.barh(y0, sh, 0.62, color=BLUE if sh > 10 else "#9DB8D0", lw=0, zorder=2)
    r.text(sh + 2.5, y0, f"{sh:.0f}%", va="center", fontsize=8.1, color=INK, fontweight="bold" if sh == bs else "normal", zorder=3)
for a in (la, lb, r): a.set_ylim(y - 0.45, -0.5); a.tick_params(labelleft=False)
[t.spines[k].set_visible(False) for k in t.spines]; t.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
[r.axvline(v, color="#E9E9E9", lw=0.5, zorder=0) for v in (25, 50, 75)]; r.set_xlim(0, 132); r.set_xticks([0, 50, 100]); r.set_xlabel("Takeovers uploaded (%)", fontsize=8.6); r.set_title("(c) Tight uplink", pad=19, fontsize=9.4); r.tick_params(labelsize=8.4)
O.mkdir(exist_ok=True); fig.savefig(O / "fleet.pdf", bbox_inches="tight", pad_inches=0.02); plt.close(fig)
