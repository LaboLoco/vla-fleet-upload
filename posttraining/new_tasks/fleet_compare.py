"""Pre-registered comparison (DESIGN.md, 21 Dec 2026): does Eq. 1 of the fleet model rank the arms like real training?"""
import json
from pathlib import Path
import numpy as np
from scipy import stats
H = Path(__file__).parent; ARMS = ["none", "demos", "random_all", "random_drop", "uncertainty", "outcome", "ours"]
C, ETA, AL, W_S, TR, HARM, PC = 0.95, 30, 0.5, 0.15, 0.01, 0.28, 2
S = {"random_all": "random", "random_drop": "random", "uncertainty": "uncertainty", "outcome": "outcome", "ours": "ours"}
pred = {a: [] for a in ARMS}
for b in range(1, 7):
    e = json.load(open(H / "deliver" / f"b{b}.json")); ep = {x["id"]: x for x in e["episodes"]}
    new = sorted({x["task"] for x in e["episodes"] if x["new"]})
    base = {t: np.mean([x["none"]["ok"] for x in e["episodes"] if x["task"] == t and x["start"] < 20]) for t in new}
    for a in ARMS:
        if a == "none": used = []
        elif a == "demos": used = [(t, "demo") for t in new for _ in range(5)]
        else:
            used = [(ep[i["id"]]["task"], ep[i["id"]]["kind"]) for i in e["strategies"][S[a]]["items"]]
            if a != "random_all": used = [u for u in used if u[1] != "failure"]
        tot = len(used); s = []
        for t in new:
            k = [u[1] for u in used if u[0] == t]
            n = sum(1 for x in k if x in ("correction", "demo")) + W_S * k.count("success") + TR * tot
            v = C - (C - base[t]) * (1 + n / ETA) ** -AL
            f, g = k.count("failure"), len(k) - k.count("failure")
            if f: v *= 1 - HARM * f / (f + g + PC)
            s.append(100 * v)
        pred[a].append(np.mean(s))
meas = json.load(open(H / "results" / "summary.json"))
P = {a: np.mean(pred[a]) for a in ARMS}; M = {a: meas["arms"][a]["new"] for a in ARMS}
for a in ARMS: print(f"{a:12s} predicted {P[a]:5.1f}   measured {M[a]:5.1f}")
r = stats.spearmanr([P[a] for a in ARMS], [M[a] for a in ARMS])
print(f"Spearman rho over 7 arms = {r.statistic:.2f} (p = {r.pvalue:.3f})")
for x, y in [("outcome", "none"), ("outcome", "random_drop"), ("outcome", "uncertainty")]:
    dp, dm = P[x] - P[y], M[x] - M[y]
    print(f"{x}-{y}: predicted {dp:+.1f}, measured {dm:+.1f}, signs {'agree' if np.sign(dp) == np.sign(dm) else 'DISAGREE'}")
json.dump(dict(pred=P, meas=M, rho=r.statistic, p=r.pvalue), open(H / "results" / "fleet_compare.json", "w"), indent=1)
