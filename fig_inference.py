"""Fig. 5: inference rate per robot with the tight uplink when failures are labeled (results/inference_rate.json). Writes
figures/inference.pdf and prints every value, including the capacity sweep (results/robust.json) that the text quotes."""
import json, statistics as st, collections, sys
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
from figstyle import *
from matplotlib.lines import Line2D
INK, BLUE, GRAY, LIGHT, PURPLE, TEAL = "#222222", "#2B6CA3", "#6B6B6B", "#8FB3D3", "#9A6B9E", "#3E8E7E"
plt.rcParams.update({"axes.grid": False, "axes.linewidth": 0.6, "axes.edgecolor": "#555555"})
M = (("all_pf", "Proportional fair", GRAY, "s"), ("tccn_ep", "Learning-aware: training loss", PURPLE, "^"), ("takeover_low", "Event: takeover", TEAL, "v"),
     ("outcome_robot", "Outcome-based selection", LIGHT, "D"), ("outcome_channel", "Outcome-and-channel upload (ours)", BLUE, "o"))
cap, inf = collections.defaultdict(list), collections.defaultdict(list)
for r in json.load(open(H / "results" / "robust.json")):
    if r["test"] == "sweep" and r["net"] == "tight": cap[r["cap"], r["train_on_failures"], r["method"]].append(r)
for r in json.load(open(H / "results" / "inference_rate.json")): inf[r["net"], r["r_inf"], r["train_on_failures"], r["method"]].append(r)
gain = lambda x: 100 * (x["experienced"] - x["init"]); tk = lambda x: 100 * x["tk_share"]
CAPS, RL, RT = (100, 150, 200, 300, 450, 600, 900), (1, 2, 4, 6.5, 12), (1, 2, 4, 6.5)
CAPS, RT = (100, 150, 200, 300, 450, 600, 900), (1, 2, 4, 6.5)
# values quoted in the text but not drawn: the capacity sweep and the inference rate with the larger uplink
for title, get, xs in (("capacity (tight traffic)", lambda k, x: cap[x, False, k], CAPS), ("inference rate, larger uplink", lambda k, x: inf["larger", x, False, k], (1, 2, 4, 6.5))):
    for k, lab, c, mk in M: print(f"{title:32s} {lab:34s}", " ".join(f"{x}:{st.mean(gain(r) for r in get(k, x)):+.2f}" for x in xs))
fig, ax = plt.subplots(figsize=(3.5, 2.3)); fig.subplots_adjust(left=0.15, right=0.985, bottom=0.18, top=0.72)
ax.axvline(4, color="#C8C8C8", lw=0.6, ls=":", zorder=0)
for k, lab, c, mk in M:
    get = lambda x: inf["tight", x, False, k]
    assert all(len(get(x)) == 3 for x in RT), k
    ys = [st.mean(gain(r) for r in get(x)) for x in RT]; miss = [st.mean(r["inf_miss"] for r in get(x)) for x in RT]; share = [st.mean(tk(r) for r in get(x)) for x in RT]
    ok = [(x, y) for x, y, m_ in zip(RT, ys, miss) if m_ <= .5]   # leave out settings where the cell cannot carry the inference traffic
    ax.plot([x for x, _ in ok], [y for _, y in ok], color=c, lw=1.3, marker=mk, ms=4.6, mfc=c, mec=c, zorder=2)
    print(f"{'inference rate, tight uplink':32s} {lab:34s}", " ".join(f"{x}:{y:+.2f}{'*' if m_ > .5 else ''}({sh:.0f}%)" for x, y, m_, sh in zip(RT, ys, miss, share)))
ax.set_xlim(0.4, 7.2); ax.set_xticks([1, 2, 4, 6.5]); ax.set_xticklabels(["1", "2", "4", "6.5"]); ax.set_ylim(0, 5); ax.set_yticks([0, 1, 2, 3, 4, 5]); ax.tick_params(labelsize=8.2)
ax.set_xlabel("Inference rate per robot (Mbps)", fontsize=8.6, labelpad=1); ax.set_ylabel("Change in fleet\nsuccess rate (points)", fontsize=8.6, labelpad=2)
ax.text(7.1, 3.9, "At 6.5 Mbps, the cell\ncannot carry\nall inference", color=GRAY, fontsize=7.6, style="italic", ha="right", va="center")
fig.legend(handles=[Line2D([], [], color=c, lw=1.3, marker=mk, ms=4.6, mfc=c, mec=c, label=lab) for _, lab, c, mk in M], loc="upper center", ncol=2,
           fontsize=7.6, frameon=False, bbox_to_anchor=(0.55, 1.0), handlelength=1.8, columnspacing=1.0, labelspacing=0.25)
(H / "figures").mkdir(exist_ok=True); fig.savefig(H / "figures" / "inference.pdf", bbox_inches="tight", pad_inches=0.02)
