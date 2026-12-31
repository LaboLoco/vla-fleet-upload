"""Analysis fixed in DESIGN.md: paired differences within blocks, 95% t intervals, Holm over the three main comparisons."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats
R = Path(__file__).parent / "results"; ARMS = ["none", "demos", "random_all", "random_drop", "uncertainty", "outcome", "ours"]
# added after the paper review (24 Dec 2026): blocks 7-12 and two arms; analyzed separately, written to summary12.json
NB = 12 if "--blocks12" in sys.argv else 6; BL = range(1, NB + 1)
EXTRA = ["ours_whole", "event_takeover"] if NB == 12 else []
MAIN = [("outcome", "none"), ("outcome", "random_drop"), ("outcome", "uncertainty")]
OTHER = [("ours", "outcome"), ("ours", "none"), ("random_all", "random_drop"), ("demos", "none")]
if NB == 12: OTHER += [("event_takeover", "outcome"), ("event_takeover", "none"), ("ours_whole", "ours"), ("ours_whole", "outcome"), ("ours", "event_takeover")]


def rate(b, a):
    """Success (%) on new tasks, old tasks and all 20 (each task counts the same)."""
    g = {}
    for k, n in (("new", 30), ("old", 15)):
        t = [np.mean(x["metrics"]["successes"]) for s in ("libero_object", "libero_spatial") for x in json.load(open(R / f"b{b}_{a}" / f"{k}_{s}.json"))["per_task"]
             if len(x["metrics"]["successes"]) == n or sys.exit(f"wrong count b{b} {a}")]
        assert len(t) == 10; g[k] = 100 * np.mean(t)
    return g | {"all": (g["new"] + g["old"]) / 2}


have = {(b, a): rate(b, a) for b in BL for a in ARMS + EXTRA if all((R / f"b{b}_{a}" / f"{k}_{s}.json").exists() for k in ("new", "old") for s in ("libero_object", "libero_spatial"))}
missing = [f"b{b}_{a}" for b in BL for a in ARMS + EXTRA if (b, a) not in have]
print(f"{len(have)} of {NB * len(ARMS + EXTRA)} runs", "missing: " + " ".join(missing) if missing else "")
if missing and "--partial" not in sys.argv: sys.exit("not analyzed: the design analyzes all runs together")
out = {"runs": {f"b{b}_{a}": v for (b, a), v in have.items()}, "arms": {}, "diff": {}}
for a in ARMS + EXTRA:
    if not any((b, a) in have for b in BL): continue
    out["arms"][a] = {g: float(np.mean([have[b, a][g] for b in BL if (b, a) in have])) for g in ("new", "old", "all")}
    print(f"{a:12s}", {g: round(v, 1) for g, v in out["arms"][a].items()})
for x, y in MAIN + OTHER:
    for g in ("new", "old", "all"):
        d = np.array([have[b, x][g] - have[b, y][g] for b in BL if (b, x) in have and (b, y) in have]); n = len(d)
        if n < 2: continue
        h = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / n ** .5
        out["diff"][f"{x}-{y}:{g}"] = dict(mean=d.mean(), lo=d.mean() - h, hi=d.mean() + h, sd=d.std(ddof=1), p=float(stats.ttest_1samp(d, 0).pvalue), blocks=d.tolist())
ps = sorted((out["diff"][f"{x}-{y}:new"]["p"], f"{x}-{y}:new") for x, y in MAIN if f"{x}-{y}:new" in out["diff"]); m = 0
for i, (p, k) in enumerate(ps): m = max(m, min(1, (3 - i) * p)); out["diff"][k]["holm"] = m
for k, v in out["diff"].items(): print(f"{k:32s} {v['mean']:+6.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}] sd {v['sd']:.1f}" + (f"  Holm p={v['holm']:.4f}" if "holm" in v else ""), [round(z, 1) for z in v["blocks"]])
if not missing: json.dump(out, open(R / ("summary12.json" if NB == 12 else "summary.json"), "w"), indent=1)
