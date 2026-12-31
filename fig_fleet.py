"""Figs. 3 and 4 of the article (fleet simulation with the larger and the tight uplink). Writes figures/fleet_larger.pdf and
figures/fleet_tight.pdf and prints every number. The article shows representative existing methods; --all draws every method."""
import json, statistics as st, sys
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
from figstyle import *
R, O, mean = H / "results", H / "figures", st.mean; O.mkdir(exist_ok=True)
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
FULL = [("Data reduction", [("compress_pf", "Lossy compression (4\u00d7)")]),
        ("Data selection", [("similar_1", "Similarity"), ("dual_pf", "Uncertainty"), ("info_pf", "Information gain"), ("balance_own", "Distribution"), ("coverage_pf", "Coverage"),
                            ("utility_pf", "Training loss"), ("takeover_low", "Event: takeover"), ("trigger_pf", "Event: takeover or failure")]),
        ("Uplink scheduling", [("coordinated", "Coordinated reporting"), ("offshift", "Periodic"), ("aoi", "Deadline"), ("all_pf", "Proportional fair"),
                               ("maxweight", "Channel and buffer"), ("tccn_clip", "Learning-aware: uncertainty"), ("tccn_ep", "Learning-aware: training loss")])]
# the article shows one existing method for each category of its Table I; --all draws every simulated method
PAPER = [("Data reduction", [("compress_pf", "Lossy compression (4\u00d7)")]),
         ("Data selection", [("coverage_pf", "Diversity"), ("dual_pf", "Uncertainty"), ("utility_pf", "Training loss"), ("takeover_low", "Event: takeover")]),
         ("Uplink scheduling", [("offshift", "Periodic"), ("all_pf", "Proportional fair"), ("maxweight", "Channel and buffer"), ("tccn_ep", "Learning-aware: training loss")])]
ALL = "--all" in sys.argv; ROWS = list(FULL if ALL else PAPER)
ROWS.append(("By outcome and channel", [("outcome_robot", "Outcome-based selection"), ("outcome_channel", "Outcome-and-channel upload (ours)"), ("outcome_channel_comp", "\u2003with compression (ours)")] + ([("outcome_channel_nolabel", "\u2003without success check (ours)")] if ALL else [])))
UNITS = sum(1 + len(r) for _, r in ROWS); FH = 0.95 + 0.128 * UNITS; FB, FA = 0.46 / FH, 1 - 0.86 / FH      # figure height and the axes box, in fractions
# One chart per uplink: change in the fleet success rate with failures labeled and not labeled,
# and, for the tight uplink, the share of takeovers uploaded as a third column of numbers.
G = {}
for h, rows in ROWS:
    for k, lab in rows:
        assert len(cal[k, 300, False]) == len(cal[k, 300, True]) == len(tig[k, False]) == len(tig[k, True]) == 3, k
        G[k] = ((gain(cal[k, 300, False]), gain(cal[k, 300, True])), (gain(tig[k, False]), gain(tig[k, True])), 100 * mean(x["tk_share"] for x in tig[k, False]))
        print(f"{h:18s} {lab:34s} larger {G[k][0][0]:+.2f} {G[k][0][1]:+.2f}  tight {G[k][1][0]:+.2f} {G[k][1][1]:+.2f}  takeovers {G[k][2]:.1f}")


def fleet_chart(col, name, takeovers):
    FH = 0.76 + 0.136 * UNITS; FB, FA = 0.52 / FH, 1 - 0.78 / FH; LW, AW = 0.485, 0.275 if takeovers else 0.345
    fig = plt.figure(figsize=(3.5, FH)); t = fig.add_axes((0.0, FB, LW, FA)); a = fig.add_axes((LW, FB, AW, FA), sharey=t); y = 0
    X = (-2.3, 4.9); span = X[1] - X[0]; cols = [1.0 + c / AW for c in ((0.085, 0.165, 0.245) if takeovers else (0.085, 0.165))]      # number columns, in axes fractions
    best = (max(v[col][0] for v in G.values()), max(v[col][1] for v in G.values())); bs = max(v[2] for v in G.values())
    tr = a.get_yaxis_transform()
    for h, rows in ROWS:
        strip((t, a), y, h)
        if y == 0:
            for cx, m, c in ((cols[0], "o", BLUE), (cols[1], "s", ORANGE)): a.plot(cx - 0.035 / AW, y, m, ms=4.6, mfc=c, mec="white", mew=0.5, transform=tr, clip_on=False, zorder=5)
            if takeovers: a.text(cols[2], y, "%", va="center", ha="right", fontsize=7.8, color=GRAY, transform=tr, clip_on=False)
        y += 1
        for k, lab in rows:
            d, u = G[k][col]
            t.text(0.04, y, lab, va="center", ha="left", fontsize=7.7, color=INK, transform=t.get_yaxis_transform())
            a.plot([u, d], [y, y], color="#BDBDBD", lw=1.5, zorder=2, solid_capstyle="round")
            same = abs(d - u) < .15      # draw equal values as a square inside a larger circle
            a.plot(d, y, "o", ms=7.6 if same else 5.4, mfc=BLUE, mec="white", mew=0.5, zorder=3); a.plot(u, y, "s", ms=3.6 if same else 4.8, mfc=ORANGE, mec="white", mew=0.5, zorder=4)
            for cx, val, bb in ((cols[0], d, best[0]), (cols[1], u, best[1])):
                a.text(cx, y, num(val), va="center", ha="right", fontsize=7.6, color="#B3261E" if val < 0 else INK, fontweight="bold" if val == bb or val < 0 else "normal", transform=tr, clip_on=False)
            if takeovers: a.text(cols[2], y, f"{G[k][2]:.0f}", va="center", ha="right", fontsize=7.6, color=INK, fontweight="bold" if G[k][2] == bs else "normal", transform=tr, clip_on=False)
            y += 1
    a.axvspan(X[0], 0, color="#FCF3F1", lw=0, zorder=-1); a.axvline(0, color=INK, lw=0.7, zorder=1)
    a.set_xlim(*X); a.set_xticks([-2, 0, 2, 4]); a.tick_params(labelsize=7.8, labelleft=False); a.set_ylim(y - 0.45, -0.5)
    a.set_xlabel("Change in fleet\nsuccess rate (points)", fontsize=8.0, labelpad=2)
    [t.spines[k].set_visible(False) for k in t.spines]; t.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=5.2, mfc=BLUE, mec="white", label="Failures labeled"), Line2D([], [], ls="", marker="s", ms=4.6, mfc=ORANGE, mec="white", label="Failures not labeled")] +
               ([Line2D([], [], ls="", marker="", label="%: takeovers uploaded")] if takeovers else []),
               loc="lower left", bbox_to_anchor=(0.0, 1 - 0.27 / FH), ncol=3, fontsize=7.6, handletextpad=0.1, columnspacing=0.9, borderaxespad=0.0, frameon=False)
    fig.savefig(O / name, bbox_inches="tight", pad_inches=0.02); plt.close(fig)


fleet_chart(0, "fleet_larger.pdf", False); fleet_chart(1, "fleet_tight.pdf", True)
