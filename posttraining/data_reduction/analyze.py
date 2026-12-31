"""Analysis fixed in DESIGN.md. Reads results/<version>_n<demos per task>_s<seed>.json."""
import json, glob, os, re
import numpy as np
# two-sided 95% t quantiles by degrees of freedom
T = dict(enumerate([12.706,4.303,3.182,2.776,2.571,2.447,2.365,2.306,2.262,2.228,2.201,2.179,2.160,2.145], 1))
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
R = {}
for f in glob.glob(D + "/*.json"):
    m = re.match(r"(\w+?)_n(\d+)_s(\d+)\.json$", os.path.basename(f))
    if not m: continue
    d = json.load(open(f)); x = [s for t in d["per_task"] for s in t["metrics"]["successes"]]
    assert len(x) == 400, f
    R[(m[1], int(m[2]), int(m[3]))] = 100 * np.mean(x)
def ci(d):
    d = np.asarray(d, float); h = T[len(d) - 1] * d.std(ddof=1) / len(d) ** .5
    return f"{d.mean():+.2f} [{d.mean()-h:+.2f}, {d.mean()+h:+.2f}] n={len(d)}"
def pair(a, b, na=6, nb=6):
    s = [s for s in range(5) if (a, na, s) in R and (b, nb, s) in R]
    return [R[a, na, s] - R[b, nb, s] for s in s]
print("means"); 
for v, n in sorted({k[:2] for k in R}):
    x = [R[v, n, s] for s in range(5) if (v, n, s) in R]
    print(f"  {v:6s} n={n:2d} demos={20*n:3d} mean {np.mean(x):.2f}  {np.round(x,2)}")
print("1. version minus ref, 120 demos")
for v in ("q4", "q16", "h4", "drop6", "change"):
    d = pair(v, "ref")
    if len(d) > 1: print(" ", v, ci(d), np.round(d, 2))
print("   same-size comparisons")
for a, b in (("q4", "h4"), ("drop6", "q4"), ("drop6", "h4"), ("change", "drop6"), ("change", "q4")):
    d = pair(a, b)
    if len(d) > 1: print(" ", a, "-", b, ci(d))
print("2-3. does success rise with demos?")
seeds = [s for s in range(3) if all(("ref", n, s) in R for n in (3, 6, 12, 24))]
for n in (6, 12, 24):
    d = pair("ref", "ref", n, 3)
    if len(d) > 1: print(f"   ref {20*n} - 60 demos", ci(d), np.round(d, 2))
lx = np.log2([3, 6, 12, 24])
sl = [np.polyfit(lx, [R["ref", n, s] for n in (3, 6, 12, 24)], 1)[0] for s in seeds]
if len(sl) > 1: print("   slope per doubling, complete seeds", seeds, ci(sl))
P = [(np.log2(k[1]), v) for k, v in R.items() if k[0] == "ref"]
x, y = map(np.array, zip(*P)); b, a = np.polyfit(x, y, 1)
h = T[len(P) - 2] * (((y - a - b * x) ** 2).sum() / (len(P) - 2) / ((x - x.mean()) ** 2).sum()) ** .5
print(f"   pooled slope per doubling {b:+.2f} [{b-h:+.2f}, {b+h:+.2f}] runs={len(P)}")
