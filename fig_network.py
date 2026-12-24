"""Fig. 3: network resources. (a, b) uplink capacity of the cell with the traffic of the tight uplink (results/robust.json);
(c, d) inference rate per robot (results/inference_rate.json). Writes figures/network.pdf and prints every value."""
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
P = [("(a) Capacity, failures labeled", lambda k, x: cap[x, False, k], CAPS, gain, 150),
     ("(b) Capacity, failures not labeled", lambda k, x: cap[x, True, k], CAPS, gain, 150),
     ("(c) Inference rate, larger uplink", lambda k, x: inf["larger", x, False, k], RL, gain, 4),
     ("(d) Inference rate, tight uplink", lambda k, x: inf["tight", x, False, k], RT, gain, 4)]
fig, axs = plt.subplots(1, 4, figsize=(7.16, 2.0)); fig.subplots_adjust(left=0.065, right=0.995, bottom=0.25, top=0.74, wspace=0.42)
for ax, (title, get, xs, val, ref) in zip(axs, P):
    ax.axvline(ref, color="#C8C8C8", lw=0.6, ls=":", zorder=0)
    if val is gain: ax.axhline(0, color=INK, lw=0.5, zorder=1)
    for k, lab, c, mk in M:
        assert all(len(get(k, x)) == 3 for x in xs), (title, k)
        ys = [st.mean(val(r) for r in get(k, x)) for x in xs]; miss = [st.mean(r["inf_miss"] for r in get(k, x)) for x in xs]
        ok = [(x, y) for x, y, m_ in zip(xs, ys, miss) if m_ <= .5]   # leave out settings where the cell cannot carry the inference traffic
        ax.plot([x for x, _ in ok], [y for _, y in ok], color=c, lw=1.0, zorder=2)
        for x, y in ok: ax.plot(x, y, mk, ms=3.4, mfc=c, mec=c, mew=0.8, zorder=3)
        print(f"{title:36s} {lab:34s}", " ".join(f"{x}:{y:+.2f}{'*' if m_ > .5 else ''}" for x, y, m_ in zip(xs, ys, miss)))
    ax.set_title(title, fontsize=7.6, pad=3); ax.tick_params(labelsize=7)
for ax in axs[:2]: ax.set_xlim(110, 940); ax.set_xticks([150, 300, 600, 900]); ax.set_xlabel("Uplink capacity (Mbps)", fontsize=7.4, labelpad=1); ax.set_ylim(-4.5, 6); ax.set_yticks([-4, -2, 0, 2, 4, 6])
axs[1].tick_params(labelleft=False)
for ax in axs[2:]: ax.set_xlim(0, 7.2); ax.set_xticks([1, 2, 4, 6.5]); ax.set_xticklabels(["1", "2", "4", "6.5"]); ax.set_xlabel("Inference rate per robot (Mbps)", fontsize=7.4, labelpad=1)
for ax in axs[2:]: ax.set_ylim(0, 5); ax.set_yticks([0, 1, 2, 3, 4, 5])
axs[3].tick_params(labelleft=False)
axs[0].set_ylabel("Change in fleet\nsuccess rate (points)", fontsize=7.4, labelpad=2); axs[2].set_ylabel("Change (points)", fontsize=7.4, labelpad=2)
axs[3].text(5.6, 3.9, "Cell cannot\ncarry all\ninference", color=GRAY, fontsize=6.4, style="italic", ha="center", va="center")
fig.legend(handles=[Line2D([], [], color=c, lw=1.0, marker=mk, ms=3.6, mfc=c, mec=c, label=lab) for _, lab, c, mk in M], loc="upper center", ncol=5,
           fontsize=6.9, frameon=False, bbox_to_anchor=(0.53, 1.0), handlelength=1.8, columnspacing=1.2)
(H / "figures").mkdir(exist_ok=True); fig.savefig(H / "figures" / "network.pdf", bbox_inches="tight", pad_inches=0.02)
